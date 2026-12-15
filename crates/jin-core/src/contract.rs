//! Wire types. Vectors carry their coordinate-system and scope identities.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const BUNDLE_SCHEMA: &str = "hanzo.jin.bundle.v1";
pub const STATE_SCHEMA: &str = "hanzo.jin.state.v1";
pub const RANKING_SCHEMA: &str = "hanzo.jin.ranking.v1";
pub const MAX_DIM: usize = 4096;
pub const MAX_CANDIDATES: usize = 64;
pub const MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_EVIDENCE_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Classification {
    Development,
    Qualified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataClassification {
    Synthetic,
    Public,
    Private,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    pub org_id: String,
    pub project_id: String,
}

/// Artifact-bound training-data scope. The trusted publisher derives this from
/// authorized provenance, rather than letting an inference request choose it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataPolicy {
    pub classification: DataClassification,
    pub scope: Option<Scope>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureSpace {
    pub encoder_sha256: String,
    pub preprocessing_sha256: String,
    pub feature_schema: String,
    pub dimension: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Row-major: one output feature per row, one input feature per column.
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    pub feature_space: FeatureSpace,
    pub weight: Matrix,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dynamics {
    pub state_weight: Matrix,
    pub action_weight: Matrix,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub dataset_sha256: String,
    pub split_sha256: String,
    pub training_receipt_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qualification {
    pub receipt_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub schema: String,
    pub model_id: String,
    pub classification: Classification,
    pub data_policy: DataPolicy,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub action_schema: String,
    pub projections: BTreeMap<String, Projection>,
    pub dynamics: Dynamics,
    pub provenance: Provenance,
    pub qualification: Option<Qualification>,
}

/// Supplied by the embedding host, separately from an inference request.
/// This is not authentication: the host authenticates the caller and obtains
/// independently approved evaluation receipts before constructing this policy.
#[derive(Debug, Clone, Default)]
pub struct LoadPolicy {
    pub allow_development: bool,
    pub approved_qualification_receipt_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectRequest {
    pub scope: Scope,
    pub observation_id: String,
    pub modality: String,
    pub feature_space: FeatureSpace,
    pub features: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    Observed,
    Predicted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatentState {
    pub schema: String,
    pub scope: Scope,
    pub model_id: String,
    pub bundle_sha256: String,
    pub classification: Classification,
    pub source_id: String,
    pub kind: StateKind,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Action {
    pub id: String,
    pub schema: String,
    pub features: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictRequest {
    pub state: LatentState,
    pub action: Action,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankRequest {
    pub state: LatentState,
    pub goal: LatentState,
    pub candidates: Vec<Action>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankedCandidate {
    pub id: String,
    /// Diagnostic RMSE in latent space. Not probability, reachability or value.
    pub distance_to_goal: f64,
    pub predicted_state: LatentState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ranking {
    pub schema: String,
    pub scope: Scope,
    pub model_id: String,
    pub bundle_sha256: String,
    pub classification: Classification,
    pub score_semantics: String,
    pub horizon: usize,
    pub candidates: Vec<RankedCandidate>,
}
