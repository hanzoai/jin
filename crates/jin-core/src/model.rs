use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::{
    Action, Bundle, Classification, DataClassification, Error, FeatureSpace, LatentState,
    LoadPolicy, Matrix, PredictRequest, ProjectRequest, RankRequest, RankedCandidate, Ranking,
    Result, Scope, StateKind, BUNDLE_SCHEMA, MAX_BUNDLE_BYTES, MAX_CANDIDATES, MAX_DIM,
    RANKING_SCHEMA, STATE_SCHEMA,
};

const SCORE_SEMANTICS: &str = "latent_rmse_uncalibrated";
const MAX_MATRIX_VALUES: usize = 4 * 1024 * 1024;

pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(crate) fn label(value: &str, field: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 256
        || value.trim() != value
        || value.chars().any(char::is_control)
    {
        return Err(Error::new("invalid_label", format!("invalid {field}")));
    }
    Ok(())
}

fn digest(value: &str, field: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || value.bytes().all(|b| b == b'0')
    {
        return Err(Error::new(
            "invalid_digest",
            format!("{field} must be a nonzero lowercase SHA-256"),
        ));
    }
    Ok(())
}

fn dimension(value: usize, field: &str) -> Result<()> {
    if value == 0 || value > MAX_DIM {
        return Err(Error::new(
            "invalid_dimension",
            format!("{field} must be 1..={MAX_DIM}"),
        ));
    }
    Ok(())
}

fn vector(values: &[f32], size: usize, field: &str) -> Result<()> {
    if values.len() != size {
        return Err(Error::new(
            "dimension_mismatch",
            format!("invalid {field} length"),
        ));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(Error::new(
            "non_finite",
            format!("{field} contains non-finite values"),
        ));
    }
    Ok(())
}

fn feature_space(space: &FeatureSpace) -> Result<()> {
    digest(&space.encoder_sha256, "encoder_sha256")?;
    digest(&space.preprocessing_sha256, "preprocessing_sha256")?;
    label(&space.feature_schema, "feature_schema")?;
    dimension(space.dimension, "feature dimension")
}

fn matrix(weight: &Matrix, rows: usize, cols: usize) -> Result<()> {
    let count = rows
        .checked_mul(cols)
        .filter(|count| *count <= MAX_MATRIX_VALUES)
        .ok_or_else(|| Error::new("resource_limit", "matrix exceeds value limit"))?;
    if weight.rows != rows || weight.cols != cols {
        return Err(Error::new(
            "dimension_mismatch",
            "matrix shape does not match manifest",
        ));
    }
    vector(&weight.data, count, "matrix")
}

fn matvec(weight: &Matrix, input: &[f32]) -> Vec<f64> {
    weight
        .data
        .chunks_exact(weight.cols)
        .map(|row| {
            row.iter()
                .zip(input)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum()
        })
        .collect()
}

fn finite_output(values: impl Iterator<Item = f64>) -> Result<Vec<f32>> {
    let result: Vec<f32> = values.map(|v| v as f32).collect();
    if !result.iter().all(|v| v.is_finite()) {
        return Err(Error::new("non_finite", "model computation overflowed"));
    }
    Ok(result)
}

fn check_scope(actual: &Scope, authenticated: &Scope) -> Result<()> {
    label(&authenticated.org_id, "authenticated org")?;
    label(&authenticated.project_id, "authenticated project")?;
    if actual != authenticated {
        return Err(Error::new(
            "scope_mismatch",
            "request scope differs from host-authorized scope",
        ));
    }
    Ok(())
}

/// Immutable model loaded from exact, externally pinned artifact bytes.
#[derive(Debug)]
pub struct Jin {
    bundle: Bundle,
    bundle_sha256: String,
}

impl Jin {
    /// Validate before admitting an artifact. The host supplies the expected
    /// artifact digest and independently approved qualification-receipt digest.
    /// Comparing these pins is not a replacement for the host's evaluator.
    pub fn from_bytes(bytes: &[u8], expected_sha256: &str, policy: &LoadPolicy) -> Result<Self> {
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err(Error::new("resource_limit", "bundle exceeds byte limit"));
        }
        digest(expected_sha256, "expected bundle digest")?;
        let actual = sha256(bytes);
        if actual != expected_sha256 {
            return Err(Error::new(
                "artifact_mismatch",
                "bundle bytes do not match expected SHA-256",
            ));
        }
        let bundle: Bundle = serde_json::from_slice(bytes)
            .map_err(|e| Error::new("invalid_bundle", e.to_string()))?;
        validate_bundle(&bundle)?;
        match bundle.classification {
            Classification::Development if !policy.allow_development => {
                return Err(Error::new(
                    "unqualified_artifact",
                    "development bundle requires explicit opt-in",
                ));
            }
            Classification::Qualified => {
                let supplied = policy
                    .approved_qualification_receipt_sha256
                    .as_deref()
                    .ok_or_else(|| {
                        Error::new(
                            "unqualified_artifact",
                            "no independently approved qualification receipt",
                        )
                    })?;
                digest(supplied, "approved qualification receipt")?;
                if bundle
                    .qualification
                    .as_ref()
                    .map(|q| q.receipt_sha256.as_str())
                    != Some(supplied)
                {
                    return Err(Error::new(
                        "qualification_mismatch",
                        "qualification receipt differs from operator approval",
                    ));
                }
            }
            Classification::Development => {}
        }
        Ok(Self {
            bundle,
            bundle_sha256: actual,
        })
    }

    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    pub fn bundle_sha256(&self) -> &str {
        &self.bundle_sha256
    }

    pub fn feature_spaces(&self) -> BTreeMap<&str, &FeatureSpace> {
        self.bundle
            .projections
            .iter()
            .map(|(name, p)| (name.as_str(), &p.feature_space))
            .collect()
    }

    fn validate_scope(&self, actual: &Scope, authenticated: &Scope) -> Result<()> {
        check_scope(actual, authenticated)?;
        if let Some(private_scope) = &self.bundle.data_policy.scope {
            if private_scope != authenticated {
                return Err(Error::new(
                    "artifact_scope_mismatch",
                    "private artifact belongs to a different authorized project",
                ));
            }
        }
        Ok(())
    }

    /// Project a frozen encoder's features. Scope and exact feature fingerprint
    /// are checked before arithmetic. Jin does not verify the encoder ran.
    pub fn project(&self, request: &ProjectRequest, authenticated: &Scope) -> Result<LatentState> {
        self.validate_scope(&request.scope, authenticated)?;
        label(&request.observation_id, "observation_id")?;
        let projection = self
            .bundle
            .projections
            .get(&request.modality)
            .ok_or_else(|| Error::new("unknown_modality", "modality is absent from bundle"))?;
        if request.feature_space != projection.feature_space {
            return Err(Error::new(
                "feature_space_mismatch",
                "encoder, preprocessing or feature schema differs",
            ));
        }
        vector(
            &request.features,
            projection.feature_space.dimension,
            "features",
        )?;
        let products = matvec(&projection.weight, &request.features);
        let values = finite_output(
            products
                .into_iter()
                .zip(&projection.bias)
                .map(|(v, &b)| v + f64::from(b)),
        )?;
        Ok(LatentState {
            schema: STATE_SCHEMA.into(),
            scope: authenticated.clone(),
            model_id: self.bundle.model_id.clone(),
            bundle_sha256: self.bundle_sha256.clone(),
            classification: self.bundle.classification,
            source_id: request.observation_id.clone(),
            kind: StateKind::Observed,
            values,
        })
    }

    pub fn validate_state(&self, state: &LatentState, authenticated: &Scope) -> Result<()> {
        self.validate_scope(&state.scope, authenticated)?;
        if state.schema != STATE_SCHEMA
            || state.model_id != self.bundle.model_id
            || state.bundle_sha256 != self.bundle_sha256
            || state.classification != self.bundle.classification
        {
            return Err(Error::new(
                "state_mismatch",
                "latent state belongs to a different artifact or contract",
            ));
        }
        label(&state.source_id, "source_id")?;
        vector(&state.values, self.bundle.latent_dim, "latent state")
    }

    fn validate_action(&self, action: &Action) -> Result<()> {
        label(&action.id, "action id")?;
        if action.schema != self.bundle.action_schema {
            return Err(Error::new(
                "action_schema_mismatch",
                "action coordinates differ from bundle",
            ));
        }
        vector(&action.features, self.bundle.action_dim, "action features")
    }

    /// One residual latent step: z' = z + W_state z + W_action a + b.
    /// Predictions are never reported as observations or success probabilities.
    pub fn predict(&self, request: &PredictRequest, authenticated: &Scope) -> Result<LatentState> {
        self.validate_state(&request.state, authenticated)?;
        self.validate_action(&request.action)?;
        let d = &self.bundle.dynamics;
        let state_term = matvec(&d.state_weight, &request.state.values);
        let action_term = matvec(&d.action_weight, &request.action.features);
        let values = finite_output((0..self.bundle.latent_dim).map(|i| {
            f64::from(request.state.values[i])
                + state_term[i]
                + action_term[i]
                + f64::from(d.bias[i])
        }))?;
        Ok(LatentState {
            source_id: request.action.id.clone(),
            kind: StateKind::Predicted,
            values,
            ..request.state.clone()
        })
    }

    /// Rank a bounded, explicitly host-allowed set. The host obtains the allowed
    /// IDs independently of model-generated candidates. Ranking grants no action
    /// permission; the caller must still verify feasibility and execution policy.
    pub fn rank_candidates(
        &self,
        request: &RankRequest,
        authenticated: &Scope,
        allowed_candidates: &BTreeSet<String>,
    ) -> Result<Ranking> {
        self.validate_state(&request.state, authenticated)?;
        self.validate_state(&request.goal, authenticated)?;
        if request.candidates.is_empty() || request.candidates.len() > MAX_CANDIDATES {
            return Err(Error::new(
                "resource_limit",
                format!("candidate count must be 1..={MAX_CANDIDATES}"),
            ));
        }
        let mut ids = BTreeSet::new();
        for action in &request.candidates {
            if !ids.insert(&action.id) {
                return Err(Error::new(
                    "duplicate_candidate",
                    "candidate ids must be unique",
                ));
            }
            if !allowed_candidates.contains(&action.id) {
                return Err(Error::new(
                    "candidate_not_allowed",
                    "candidate is not in host-allowed set",
                ));
            }
            self.validate_action(action)?;
        }
        let mut candidates = Vec::with_capacity(request.candidates.len());
        for action in &request.candidates {
            let predicted_state = self.predict(
                &PredictRequest {
                    state: request.state.clone(),
                    action: action.clone(),
                },
                authenticated,
            )?;
            let squared: f64 = predicted_state
                .values
                .iter()
                .zip(&request.goal.values)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum();
            candidates.push(RankedCandidate {
                id: action.id.clone(),
                distance_to_goal: (squared / self.bundle.latent_dim as f64).sqrt(),
                predicted_state,
            });
        }
        candidates.sort_by(|a, b| {
            a.distance_to_goal
                .total_cmp(&b.distance_to_goal)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(Ranking {
            schema: RANKING_SCHEMA.into(),
            scope: authenticated.clone(),
            model_id: self.bundle.model_id.clone(),
            bundle_sha256: self.bundle_sha256.clone(),
            classification: self.bundle.classification,
            score_semantics: SCORE_SEMANTICS.into(),
            horizon: 1,
            candidates,
        })
    }

    pub(crate) fn validate_ranking(&self, ranking: &Ranking, authenticated: &Scope) -> Result<()> {
        self.validate_scope(&ranking.scope, authenticated)?;
        if ranking.schema != RANKING_SCHEMA
            || ranking.model_id != self.bundle.model_id
            || ranking.bundle_sha256 != self.bundle_sha256
            || ranking.classification != self.bundle.classification
            || ranking.score_semantics != SCORE_SEMANTICS
            || ranking.horizon != 1
        {
            return Err(Error::new(
                "ranking_mismatch",
                "ranking contract or artifact differs",
            ));
        }
        if ranking.candidates.is_empty() || ranking.candidates.len() > MAX_CANDIDATES {
            return Err(Error::new(
                "resource_limit",
                "invalid ranking candidate count",
            ));
        }
        let mut ids = BTreeSet::new();
        for candidate in &ranking.candidates {
            label(&candidate.id, "candidate id")?;
            if !ids.insert(&candidate.id) {
                return Err(Error::new(
                    "duplicate_candidate",
                    "ranking has duplicate candidates",
                ));
            }
            if !candidate.distance_to_goal.is_finite() || candidate.distance_to_goal < 0.0 {
                return Err(Error::new(
                    "invalid_score",
                    "latent distance must be finite and nonnegative",
                ));
            }
            self.validate_state(&candidate.predicted_state, authenticated)?;
            if candidate.predicted_state.kind != StateKind::Predicted {
                return Err(Error::new(
                    "invalid_prediction",
                    "ranking states must be marked predicted",
                ));
            }
        }
        Ok(())
    }
}

fn validate_bundle(bundle: &Bundle) -> Result<()> {
    if bundle.schema != BUNDLE_SCHEMA {
        return Err(Error::new(
            "schema_mismatch",
            "unsupported Jin bundle schema",
        ));
    }
    label(&bundle.model_id, "model_id")?;
    label(&bundle.action_schema, "action_schema")?;
    match (
        &bundle.data_policy.classification,
        &bundle.data_policy.scope,
    ) {
        (DataClassification::Private, Some(scope)) => {
            label(&scope.org_id, "private artifact org")?;
            label(&scope.project_id, "private artifact project")?;
        }
        (DataClassification::Private, None) => {
            return Err(Error::new(
                "invalid_data_policy",
                "private artifacts require a scope",
            ));
        }
        (DataClassification::Public | DataClassification::Synthetic, Some(_)) => {
            return Err(Error::new(
                "invalid_data_policy",
                "public and synthetic artifacts must not carry a private scope",
            ));
        }
        (DataClassification::Public | DataClassification::Synthetic, None) => {}
    }
    dimension(bundle.latent_dim, "latent_dim")?;
    dimension(bundle.action_dim, "action_dim")?;
    if bundle.projections.is_empty() || bundle.projections.len() > 16 {
        return Err(Error::new(
            "resource_limit",
            "bundle requires 1..=16 projections",
        ));
    }
    for (name, projection) in &bundle.projections {
        label(name, "modality")?;
        feature_space(&projection.feature_space)?;
        matrix(
            &projection.weight,
            bundle.latent_dim,
            projection.feature_space.dimension,
        )?;
        vector(&projection.bias, bundle.latent_dim, "projection bias")?;
    }
    matrix(
        &bundle.dynamics.state_weight,
        bundle.latent_dim,
        bundle.latent_dim,
    )?;
    matrix(
        &bundle.dynamics.action_weight,
        bundle.latent_dim,
        bundle.action_dim,
    )?;
    vector(&bundle.dynamics.bias, bundle.latent_dim, "dynamics bias")?;
    digest(&bundle.provenance.dataset_sha256, "dataset_sha256")?;
    digest(&bundle.provenance.split_sha256, "split_sha256")?;
    digest(
        &bundle.provenance.training_receipt_sha256,
        "training_receipt_sha256",
    )?;
    match (&bundle.classification, &bundle.qualification) {
        (Classification::Qualified, Some(q)) => digest(&q.receipt_sha256, "qualification receipt")?,
        (Classification::Qualified, None) => {
            return Err(Error::new(
                "unqualified_artifact",
                "qualified bundle has no receipt",
            ))
        }
        (Classification::Development, Some(_)) => {
            return Err(Error::new(
                "invalid_bundle",
                "development bundle cannot claim qualification",
            ))
        }
        (Classification::Development, None) => {}
    }
    Ok(())
}
