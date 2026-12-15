//! Public Hanzo Jin wire contract example in Rust.
//! Runs offline contract validation by default; pass `--live` with HANZO_API_KEY
//! to POST the Kai decision request to https://api.hanzo.ai/v1/decisions.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const STATE_SCHEMA: &str = "hanzo.jin.state.v1";
const RANKING_SCHEMA: &str = "hanzo.jin.ranking.v1";
const ENSO_ADVICE_SCHEMA: &str = "hanzo.jin.enso_advice.v1";
const ZEN_EVIDENCE_SCHEMA: &str = "hanzo.jin.zen_evidence.v1";
const LATENT_FEATURE_SCHEMA: &str = "hanzo.jin.latent.v1";
const SCORE_SEMANTICS: &str = "latent_rmse_uncalibrated";
const ABSTAIN_LABEL: &str = "__jin_abstain__";
const DEFAULT_BASE_URL: &str = "https://api.hanzo.ai";
const MAX_EVIDENCE_BYTES: usize = 16 * 1024;
const KAI_INSTRUCTIONS: &str = "Evaluate the candidate descriptions and task evidence. Jin distances are uncalibrated predictions, not probabilities or proof of reachability. Choose abstention if evidence is insufficient. This decision does not authorize execution.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scope {
    org_id: String,
    project_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Classification {
    Development,
    Qualified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DataClassification {
    Synthetic,
    Public,
    Private,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DataPolicy {
    classification: DataClassification,
    scope: Option<Scope>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StateKind {
    Observed,
    Predicted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LatentState {
    schema: String,
    scope: Scope,
    model_id: String,
    bundle_sha256: String,
    classification: Classification,
    source_id: String,
    kind: StateKind,
    values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RankedCandidate {
    id: String,
    distance_to_goal: f64,
    predicted_state: LatentState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ranking {
    schema: String,
    scope: Scope,
    model_id: String,
    bundle_sha256: String,
    classification: Classification,
    score_semantics: String,
    horizon: usize,
    candidates: Vec<RankedCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnsoAdvice {
    schema: String,
    scope: Scope,
    model_id: String,
    bundle_sha256: String,
    classification: Classification,
    data_policy: DataPolicy,
    feature_schema: String,
    features: Vec<f64>,
    calibration_status: String,
    route_override: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ZenCandidate {
    candidate_id: String,
    predicted_latent_distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ZenEvidence {
    schema: String,
    scope: Scope,
    bundle_sha256: String,
    classification: Classification,
    data_policy: DataPolicy,
    evidence_kind: String,
    score_semantics: String,
    execution_verified: bool,
    candidates: Vec<ZenCandidate>,
}

fn validate_sha256(digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("bundle_sha256 must be 64 lowercase hex characters".into());
    }
    Ok(())
}

fn validate_policy(policy: &DataPolicy, authenticated: &Scope) -> Result<(), String> {
    if policy.classification == DataClassification::Private
        && policy.scope.as_ref() != Some(authenticated)
    {
        return Err("private data_policy scope must match authenticated scope".into());
    }
    Ok(())
}

fn build_enso_advice(
    state: &LatentState,
    policy: &DataPolicy,
    authenticated: &Scope,
) -> Result<EnsoAdvice, String> {
    if state.schema != STATE_SCHEMA {
        return Err("invalid state schema".into());
    }
    validate_sha256(&state.bundle_sha256)?;
    if &state.scope != authenticated {
        return Err("state scope does not match authenticated scope".into());
    }
    validate_policy(policy, authenticated)?;
    if state.values.is_empty() || !state.values.iter().all(|v| v.is_finite()) {
        return Err("state values must be non-empty finite numbers".into());
    }
    Ok(EnsoAdvice {
        schema: ENSO_ADVICE_SCHEMA.into(),
        scope: authenticated.clone(),
        model_id: state.model_id.clone(),
        bundle_sha256: state.bundle_sha256.clone(),
        classification: state.classification,
        data_policy: policy.clone(),
        feature_schema: LATENT_FEATURE_SCHEMA.into(),
        features: state.values.clone(),
        calibration_status: "uncalibrated".into(),
        route_override: false,
    })
}

fn build_kai_request(
    ranking: &Ranking,
    descriptions: &BTreeMap<String, String>,
    context: &str,
    policy: &DataPolicy,
    authenticated: &Scope,
    model: &str,
) -> Result<Value, String> {
    if ranking.schema != RANKING_SCHEMA
        || ranking.score_semantics != SCORE_SEMANTICS
        || ranking.horizon != 1
    {
        return Err("invalid ranking header".into());
    }
    validate_sha256(&ranking.bundle_sha256)?;
    if &ranking.scope != authenticated {
        return Err("ranking scope does not match authenticated scope".into());
    }
    validate_policy(policy, authenticated)?;
    if context.trim().is_empty() || context.len() > 8192 {
        return Err("context must be 1..=8192 bytes".into());
    }
    if descriptions.len() != ranking.candidates.len() {
        return Err("descriptions must match ranked candidates".into());
    }

    let mut criteria = serde_json::Map::new();
    let mut predictions = Vec::with_capacity(ranking.candidates.len());
    for c in &ranking.candidates {
        if c.id == ABSTAIN_LABEL {
            return Err("candidate cannot use reserved abstain label".into());
        }
        if !c.distance_to_goal.is_finite() || c.distance_to_goal < 0.0 {
            return Err("candidate distance_to_goal must be finite and >= 0".into());
        }
        let desc = descriptions
            .get(&c.id)
            .ok_or_else(|| format!("missing description for {}", c.id))?;
        criteria.insert(c.id.clone(), json!(desc));
        predictions.push(json!({
            "candidate_id": c.id,
            "predicted_latent_distance": c.distance_to_goal,
            "evidence_kind": "prediction",
        }));
    }
    criteria.insert(
        ABSTAIN_LABEL.into(),
        json!("Insufficient verified evidence to prefer a candidate"),
    );

    let payload = json!({
        "model": model,
        "state": {
            "context": context,
            "scope": authenticated,
            "jin": {
                "bundle_sha256": ranking.bundle_sha256,
                "classification": ranking.classification,
                "data_policy": policy,
                "score_semantics": ranking.score_semantics,
                "candidate_predictions": predictions,
                "execution_verified": false,
            }
        },
        "questions": {
            "candidate": {
                "type": "choice",
                "instructions": KAI_INSTRUCTIONS,
                "criteria": criteria,
            }
        }
    });

    let serialized = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
    if serialized.len() > MAX_EVIDENCE_BYTES {
        return Err("kai request exceeds 16 KiB evidence budget".into());
    }
    Ok(payload)
}

fn build_zen_evidence(
    ranking: &Ranking,
    policy: &DataPolicy,
    authenticated: &Scope,
) -> Result<ZenEvidence, String> {
    if &ranking.scope != authenticated {
        return Err("ranking scope does not match authenticated scope".into());
    }
    validate_policy(policy, authenticated)?;
    let evidence = ZenEvidence {
        schema: ZEN_EVIDENCE_SCHEMA.into(),
        scope: authenticated.clone(),
        bundle_sha256: ranking.bundle_sha256.clone(),
        classification: ranking.classification,
        data_policy: policy.clone(),
        evidence_kind: "unverified_prediction".into(),
        score_semantics: ranking.score_semantics.clone(),
        execution_verified: false,
        candidates: ranking
            .candidates
            .iter()
            .map(|c| ZenCandidate {
                candidate_id: c.id.clone(),
                predicted_latent_distance: c.distance_to_goal,
            })
            .collect(),
    };
    let serialized = serde_json::to_string(&evidence).map_err(|e| e.to_string())?;
    if serialized.len() > MAX_EVIDENCE_BYTES {
        return Err("zen evidence exceeds 16 KiB budget".into());
    }
    Ok(evidence)
}

fn sample_bundle(model: &str) -> Result<(Value, Value), String> {
    let digest = "a".repeat(64);
    let scope = Scope {
        org_id: "hanzo-demo".into(),
        project_id: "routing-eval".into(),
    };
    let policy = DataPolicy {
        classification: DataClassification::Public,
        scope: None,
    };
    let observed = LatentState {
        schema: STATE_SCHEMA.into(),
        scope: scope.clone(),
        model_id: "jin-latent-v1".into(),
        bundle_sha256: digest.clone(),
        classification: Classification::Qualified,
        source_id: "obs-001".into(),
        kind: StateKind::Observed,
        values: vec![0.12, -0.34, 0.56, 0.78],
    };
    let ranking = Ranking {
        schema: RANKING_SCHEMA.into(),
        scope: scope.clone(),
        model_id: "jin-latent-v1".into(),
        bundle_sha256: digest.clone(),
        classification: Classification::Qualified,
        score_semantics: SCORE_SEMANTICS.into(),
        horizon: 1,
        candidates: vec![
            RankedCandidate {
                id: "retry_with_backoff".into(),
                distance_to_goal: 0.18,
                predicted_state: LatentState {
                    schema: STATE_SCHEMA.into(),
                    scope: scope.clone(),
                    model_id: "jin-latent-v1".into(),
                    bundle_sha256: digest.clone(),
                    classification: Classification::Qualified,
                    source_id: "pred-retry_with_backoff".into(),
                    kind: StateKind::Predicted,
                    values: vec![0.14, -0.31, 0.55, 0.79],
                },
            },
            RankedCandidate {
                id: "failover_region".into(),
                distance_to_goal: 0.41,
                predicted_state: LatentState {
                    schema: STATE_SCHEMA.into(),
                    scope: scope.clone(),
                    model_id: "jin-latent-v1".into(),
                    bundle_sha256: digest,
                    classification: Classification::Qualified,
                    source_id: "pred-failover_region".into(),
                    kind: StateKind::Predicted,
                    values: vec![0.22, -0.19, 0.42, 0.65],
                },
            },
        ],
    };
    let mut descriptions = BTreeMap::new();
    descriptions.insert(
        "retry_with_backoff".into(),
        "Retry idempotent request with exponential backoff".into(),
    );
    descriptions.insert(
        "failover_region".into(),
        "Route traffic to secondary region after health verification".into(),
    );
    let context = "Primary inference pool p99 latency reached 1800ms after a burst in traffic; health checks remain green.";

    let enso_advice = build_enso_advice(&observed, &policy, &scope)?;
    let kai_request = build_kai_request(&ranking, &descriptions, context, &policy, &scope, model)?;
    let zen_evidence = build_zen_evidence(&ranking, &policy, &scope)?;

    let summary = json!({
        "state": observed,
        "ranking": ranking,
        "enso_advice": enso_advice,
        "kai_request": kai_request,
        "zen_evidence": zen_evidence,
    });
    Ok((summary, kai_request))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let live = std::env::args().any(|arg| arg == "--live");
    let model = std::env::var("KAI_MODEL").unwrap_or_else(|_| "kai".into());
    let (summary, kai_request) = sample_bundle(&model)?;

    if !live {
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let api_key = std::env::var("HANZO_API_KEY")
        .map_err(|_| "HANZO_API_KEY environment variable is required for --live")?;
    let base_url =
        std::env::var("HANZO_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.into());
    let url = format!("{}/v1/decisions", base_url.trim_end_matches('/'));

    let client = reqwest::blocking::Client::new();
    let resp = client
        .post(&url)
        .bearer_auth(api_key)
        .json(&kai_request)
        .send()?;
    let status = resp.status();
    let body = resp.text()?;
    if !status.is_success() {
        return Err(format!("HTTP {}: {}", status, body).into());
    }
    let parsed: Value = serde_json::from_str(&body)?;
    println!("{}", serde_json::to_string_pretty(&parsed)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_bundle_enforces_invariants() {
        let (summary, kai_req) = sample_bundle("kai").expect("valid sample bundle");
        assert_eq!(summary["enso_advice"]["route_override"], false);
        assert_eq!(summary["enso_advice"]["calibration_status"], "uncalibrated");
        assert_eq!(kai_req["state"]["jin"]["execution_verified"], false);
        assert!(kai_req["questions"]["candidate"]["criteria"][ABSTAIN_LABEL].is_string());
        assert_eq!(summary["zen_evidence"]["evidence_kind"], "unverified_prediction");
    }

    #[test]
    fn rejects_cross_tenant_private_policy() {
        let scope = Scope {
            org_id: "hanzo-demo".into(),
            project_id: "routing-eval".into(),
        };
        let other = Scope {
            org_id: "other-org".into(),
            project_id: "other-proj".into(),
        };
        let state = LatentState {
            schema: STATE_SCHEMA.into(),
            scope: scope.clone(),
            model_id: "jin-latent-v1".into(),
            bundle_sha256: "a".repeat(64),
            classification: Classification::Qualified,
            source_id: "obs-001".into(),
            kind: StateKind::Observed,
            values: vec![0.1, 0.2],
        };
        let policy = DataPolicy {
            classification: DataClassification::Private,
            scope: Some(other),
        };
        assert!(build_enso_advice(&state, &policy, &scope).is_err());
    }
}
