//! Offline adapter payloads. These helpers do not dispatch requests.
//!
//! Enso must wire and calibrate a matching feature provider; Kai's real typed
//! questions API consumes interpretable candidate descriptions; Zen receives
//! bounded untrusted evidence. Existing permissions and execution checks remain
//! outside these predictions. None of these payloads are a success receipt.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{json, Value};

use crate::{
    Classification, DataPolicy, Error, Jin, LatentState, Ranking, Result, Scope, MAX_EVIDENCE_BYTES,
};

#[derive(Debug, Serialize)]
pub struct EnsoAdvice {
    pub schema: &'static str,
    pub scope: Scope,
    pub model_id: String,
    pub bundle_sha256: String,
    pub classification: Classification,
    pub data_policy: DataPolicy,
    pub feature_schema: &'static str,
    pub features: Vec<f32>,
    pub calibration_status: &'static str,
    pub route_override: bool,
}

impl Jin {
    /// Features for a separately fitted Enso consumer. This is not an accepted
    /// `/route` request: its current hash-feature implementation needs wiring.
    pub fn enso_advice(&self, state: &LatentState, authenticated: &Scope) -> Result<EnsoAdvice> {
        self.validate_state(state, authenticated)?;
        Ok(EnsoAdvice {
            schema: "hanzo.jin.enso_advice.v1",
            scope: authenticated.clone(),
            model_id: self.bundle().model_id.clone(),
            bundle_sha256: self.bundle_sha256().into(),
            classification: self.bundle().classification,
            data_policy: self.bundle().data_policy.clone(),
            feature_schema: "hanzo.jin.latent.v1",
            features: state.values.clone(),
            calibration_status: "uncalibrated",
            route_override: false,
        })
    }

    /// Build a real `/v1/decisions` body without assuming Kai accepts latent
    /// vectors. The host supplies descriptions and any verified task context.
    /// The returned choice is advice and cannot authorize an action.
    pub fn kai_request(
        &self,
        ranking: &Ranking,
        descriptions: &BTreeMap<String, String>,
        context: &str,
        authenticated: &Scope,
    ) -> Result<Value> {
        self.validate_ranking(ranking, authenticated)?;
        if context.len() > 8192 || context.trim().is_empty() {
            return Err(Error::new(
                "invalid_context",
                "Kai context must be 1..=8192 bytes",
            ));
        }
        if descriptions.len() != ranking.candidates.len() {
            return Err(Error::new(
                "candidate_mismatch",
                "descriptions must match ranked candidates exactly",
            ));
        }
        let mut criteria = serde_json::Map::new();
        let mut evidence = Vec::with_capacity(ranking.candidates.len());
        for candidate in &ranking.candidates {
            if candidate.id == "__jin_abstain__" {
                return Err(Error::new(
                    "reserved_candidate",
                    "candidate uses reserved abstention label",
                ));
            }
            let description = descriptions.get(&candidate.id).ok_or_else(|| {
                Error::new("candidate_mismatch", "candidate description is missing")
            })?;
            if description.trim().is_empty() || description.len() > 1024 {
                return Err(Error::new(
                    "invalid_description",
                    "candidate description must be 1..=1024 bytes",
                ));
            }
            criteria.insert(candidate.id.clone(), json!(description));
            evidence.push(json!({
                "candidate_id": candidate.id,
                "predicted_latent_distance": candidate.distance_to_goal,
                "evidence_kind": "prediction",
            }));
        }
        criteria.insert(
            "__jin_abstain__".into(),
            json!("Insufficient verified evidence to prefer a candidate"),
        );
        let request = json!({
            "model": "kai",
            "state": {
                "context": context,
                "scope": authenticated,
                "jin": {
                    "bundle_sha256": self.bundle_sha256(),
                    "classification": self.bundle().classification,
                    "data_policy": self.bundle().data_policy,
                    "score_semantics": ranking.score_semantics,
                    "candidate_predictions": evidence,
                    "execution_verified": false,
                },
            },
            "questions": {
                "candidate": {
                    "type": "choice",
                    "instructions": "Evaluate the candidate descriptions and task evidence. Jin distances are uncalibrated predictions, not probabilities or proof of reachability. Choose abstention if evidence is insufficient. This decision does not authorize execution.",
                    "criteria": criteria,
                },
            },
        });
        bounded_json(&request, MAX_EVIDENCE_BYTES)?;
        Ok(request)
    }

    /// Produce JSON to attach as untrusted reference data in an existing
    /// verified tool-result or retrieval envelope. It is never a system prompt.
    pub fn zen_evidence(
        &self,
        ranking: &Ranking,
        authenticated: &Scope,
        max_bytes: usize,
    ) -> Result<String> {
        self.validate_ranking(ranking, authenticated)?;
        if max_bytes == 0 || max_bytes > MAX_EVIDENCE_BYTES {
            return Err(Error::new("resource_limit", "invalid evidence byte limit"));
        }
        let candidates: Vec<Value> = ranking
            .candidates
            .iter()
            .map(|c| {
                json!({
                    "candidate_id": c.id,
                    "predicted_latent_distance": c.distance_to_goal,
                })
            })
            .collect();
        let evidence = json!({
            "schema": "hanzo.jin.zen_evidence.v1",
            "scope": authenticated,
            "bundle_sha256": self.bundle_sha256(),
            "classification": self.bundle().classification,
            "data_policy": self.bundle().data_policy,
            "evidence_kind": "unverified_prediction",
            "score_semantics": ranking.score_semantics,
            "execution_verified": false,
            "candidates": candidates,
        });
        bounded_json(&evidence, max_bytes)
    }
}

fn bounded_json(value: &Value, max_bytes: usize) -> Result<String> {
    let encoded = serde_json::to_string(value)
        .map_err(|e| Error::new("serialization_error", e.to_string()))?;
    if encoded.len() > max_bytes {
        return Err(Error::new(
            "resource_limit",
            "serialized evidence exceeds byte budget",
        ));
    }
    Ok(encoded)
}
