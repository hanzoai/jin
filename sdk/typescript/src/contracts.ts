/** Public wire types, validation, and builders for Hanzo Jin contracts. */

export const STATE_SCHEMA = "hanzo.jin.state.v1" as const;
export const RANKING_SCHEMA = "hanzo.jin.ranking.v1" as const;
export const ENSO_ADVICE_SCHEMA = "hanzo.jin.enso_advice.v1" as const;
export const ZEN_EVIDENCE_SCHEMA = "hanzo.jin.zen_evidence.v1" as const;
export const LATENT_FEATURE_SCHEMA = "hanzo.jin.latent.v1" as const;
export const SCORE_SEMANTICS = "latent_rmse_uncalibrated" as const;
export const ABSTAIN_LABEL = "__jin_abstain__" as const;
export const DEFAULT_BASE_URL = "https://api.hanzo.ai";

export const MAX_DIM = 4096;
export const MAX_CANDIDATES = 64;
export const MAX_EVIDENCE_BYTES = 16 * 1024;
export const MAX_CONTEXT_BYTES = 8192;
export const MAX_DESCRIPTION_BYTES = 1024;

export const KAI_INSTRUCTIONS =
  "Evaluate the candidate descriptions and task evidence. Jin distances are " +
  "uncalibrated predictions, not probabilities or proof of reachability. " +
  "Choose abstention if evidence is insufficient. This decision does not " +
  "authorize execution.";

export type Classification = "development" | "qualified";
export type DataClassification = "synthetic" | "public" | "private";
export type StateKind = "observed" | "predicted";

export interface Scope {
  org_id: string;
  project_id: string;
}

export interface DataPolicy {
  classification: DataClassification;
  scope: Scope | null;
}

export interface LatentState {
  schema: typeof STATE_SCHEMA;
  scope: Scope;
  model_id: string;
  bundle_sha256: string;
  classification: Classification;
  source_id: string;
  kind: StateKind;
  values: number[];
}

export interface RankedCandidate {
  id: string;
  distance_to_goal: number;
  predicted_state: LatentState & { kind: "predicted" };
}

export interface Ranking {
  schema: typeof RANKING_SCHEMA;
  scope: Scope;
  model_id: string;
  bundle_sha256: string;
  classification: Classification;
  score_semantics: typeof SCORE_SEMANTICS;
  horizon: 1;
  candidates: RankedCandidate[];
}

export interface EnsoAdvice {
  schema: typeof ENSO_ADVICE_SCHEMA;
  scope: Scope;
  model_id: string;
  bundle_sha256: string;
  classification: Classification;
  data_policy: DataPolicy;
  feature_schema: typeof LATENT_FEATURE_SCHEMA;
  features: number[];
  calibration_status: "uncalibrated";
  route_override: false;
}

export interface KaiCandidatePrediction {
  candidate_id: string;
  predicted_latent_distance: number;
  evidence_kind: "prediction";
}

export interface KaiDecisionRequest {
  model: string;
  state: {
    context: string;
    scope: Scope;
    jin: {
      bundle_sha256: string;
      classification: Classification;
      data_policy: DataPolicy;
      score_semantics: typeof SCORE_SEMANTICS;
      candidate_predictions: KaiCandidatePrediction[];
      execution_verified: false;
    };
  };
  questions: {
    candidate: {
      type: "choice";
      instructions: string;
      criteria: Record<string, string>;
    };
  };
}

export interface ZenEvidence {
  schema: typeof ZEN_EVIDENCE_SCHEMA;
  scope: Scope;
  bundle_sha256: string;
  classification: Classification;
  data_policy: DataPolicy;
  evidence_kind: "unverified_prediction";
  score_semantics: typeof SCORE_SEMANTICS;
  execution_verified: false;
  candidates: Array<{
    candidate_id: string;
    predicted_latent_distance: number;
  }>;
}

export class JinContractError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "JinContractError";
  }
}

const SHA256_RE = /^[0-9a-f]{64}$/;
const encoder = new TextEncoder();

function byteLength(text: string): number {
  return encoder.encode(text).length;
}

function requireNonEmpty(value: string, field: string, maxBytes = 256): void {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new JinContractError(`${field} must be a non-empty string`);
  }
  if (byteLength(value) > maxBytes) {
    throw new JinContractError(`${field} exceeds ${maxBytes} bytes`);
  }
}

function requireSha256(value: string, field = "bundle_sha256"): void {
  if (!SHA256_RE.test(value)) {
    throw new JinContractError(`${field} must be a 64-character lowercase hex digest`);
  }
}

function scopesEqual(a: Scope, b: Scope): boolean {
  return a.org_id === b.org_id && a.project_id === b.project_id;
}

function requireScope(scope: Scope, field = "scope"): void {
  requireNonEmpty(scope.org_id, `${field}.org_id`);
  requireNonEmpty(scope.project_id, `${field}.project_id`);
}

function validateDataPolicy(policy: DataPolicy, authenticated: Scope): void {
  if (policy.classification === "private") {
    if (!policy.scope) {
      throw new JinContractError("private data_policy requires a non-null scope");
    }
    requireScope(policy.scope, "data_policy.scope");
    if (!scopesEqual(policy.scope, authenticated)) {
      throw new JinContractError("authenticated scope does not match private data_policy scope");
    }
  } else if (policy.scope !== null) {
    requireScope(policy.scope, "data_policy.scope");
  }
}

function requireFiniteVector(values: readonly number[], field: string): void {
  if (!Array.isArray(values) || values.length < 1 || values.length > MAX_DIM) {
    throw new JinContractError(`${field} length must be in 1..=${MAX_DIM}`);
  }
  for (const v of values) {
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new JinContractError(`${field} must contain only finite numbers`);
    }
  }
}

export function serializeBoundedJson(value: unknown, maxBytes = MAX_EVIDENCE_BYTES): string {
  if (!Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > MAX_EVIDENCE_BYTES) {
    throw new JinContractError(`maxBytes must be an integer in 1..=${MAX_EVIDENCE_BYTES}`);
  }
  const encoded = JSON.stringify(value);
  const size = byteLength(encoded);
  if (size > maxBytes) {
    throw new JinContractError(
      `serialized payload (${size} bytes) exceeds budget (${maxBytes} bytes)`,
    );
  }
  return encoded;
}

export function validateLatentState(state: LatentState): void {
  if (state.schema !== STATE_SCHEMA) {
    throw new JinContractError(`state.schema must be ${STATE_SCHEMA}`);
  }
  requireScope(state.scope, "state.scope");
  requireNonEmpty(state.model_id, "state.model_id");
  requireSha256(state.bundle_sha256, "state.bundle_sha256");
  requireNonEmpty(state.source_id, "state.source_id");
  requireFiniteVector(state.values, "state.values");
}

export function validateRanking(ranking: Ranking): void {
  if (ranking.schema !== RANKING_SCHEMA) {
    throw new JinContractError(`ranking.schema must be ${RANKING_SCHEMA}`);
  }
  requireScope(ranking.scope, "ranking.scope");
  requireNonEmpty(ranking.model_id, "ranking.model_id");
  requireSha256(ranking.bundle_sha256, "ranking.bundle_sha256");
  if (ranking.score_semantics !== SCORE_SEMANTICS) {
    throw new JinContractError(`ranking.score_semantics must be ${SCORE_SEMANTICS}`);
  }
  if (ranking.horizon !== 1) {
    throw new JinContractError("ranking.horizon must be 1");
  }
  if (ranking.candidates.length < 1 || ranking.candidates.length > MAX_CANDIDATES) {
    throw new JinContractError(`ranking.candidates length must be in 1..=${MAX_CANDIDATES}`);
  }
  const seen = new Set<string>();
  for (const candidate of ranking.candidates) {
    requireNonEmpty(candidate.id, "candidate.id");
    if (candidate.id === ABSTAIN_LABEL) {
      throw new JinContractError(`candidate.id cannot use reserved label ${ABSTAIN_LABEL}`);
    }
    if (seen.has(candidate.id)) {
      throw new JinContractError(`duplicate candidate id: ${candidate.id}`);
    }
    seen.add(candidate.id);
    if (!Number.isFinite(candidate.distance_to_goal) || candidate.distance_to_goal < 0) {
      throw new JinContractError("candidate.distance_to_goal must be a finite number >= 0");
    }
    validateLatentState(candidate.predicted_state);
    if (candidate.predicted_state.kind !== "predicted") {
      throw new JinContractError("candidate.predicted_state.kind must be 'predicted'");
    }
    if (
      !scopesEqual(candidate.predicted_state.scope, ranking.scope) ||
      candidate.predicted_state.model_id !== ranking.model_id ||
      candidate.predicted_state.bundle_sha256 !== ranking.bundle_sha256 ||
      candidate.predicted_state.classification !== ranking.classification
    ) {
      throw new JinContractError(`candidate ${candidate.id} predicted_state metadata mismatches ranking`);
    }
  }
}

export function buildEnsoAdvice(
  state: LatentState,
  dataPolicy: DataPolicy,
  authenticatedScope: Scope,
): EnsoAdvice {
  validateLatentState(state);
  requireScope(authenticatedScope, "authenticatedScope");
  if (!scopesEqual(state.scope, authenticatedScope)) {
    throw new JinContractError("state.scope does not match authenticatedScope");
  }
  validateDataPolicy(dataPolicy, authenticatedScope);
  return {
    schema: ENSO_ADVICE_SCHEMA,
    scope: { ...authenticatedScope },
    model_id: state.model_id,
    bundle_sha256: state.bundle_sha256,
    classification: state.classification,
    data_policy: dataPolicy,
    feature_schema: LATENT_FEATURE_SCHEMA,
    features: [...state.values],
    calibration_status: "uncalibrated",
    route_override: false,
  };
}

export function buildKaiDecisionRequest(
  ranking: Ranking,
  descriptions: Record<string, string>,
  context: string,
  dataPolicy: DataPolicy,
  authenticatedScope: Scope,
  model = "kai",
): KaiDecisionRequest {
  validateRanking(ranking);
  requireScope(authenticatedScope, "authenticatedScope");
  if (!scopesEqual(ranking.scope, authenticatedScope)) {
    throw new JinContractError("ranking.scope does not match authenticatedScope");
  }
  validateDataPolicy(dataPolicy, authenticatedScope);
  requireNonEmpty(model, "model", 128);
  requireNonEmpty(context, "context", MAX_CONTEXT_BYTES);

  const descKeys = Object.keys(descriptions);
  if (descKeys.length !== ranking.candidates.length) {
    throw new JinContractError("descriptions must match ranked candidates exactly");
  }

  const criteria: Record<string, string> = {};
  const predictions: KaiCandidatePrediction[] = [];
  for (const candidate of ranking.candidates) {
    const desc = descriptions[candidate.id];
    if (desc === undefined) {
      throw new JinContractError(`missing description for candidate ${candidate.id}`);
    }
    requireNonEmpty(desc, `descriptions[${candidate.id}]`, MAX_DESCRIPTION_BYTES);
    criteria[candidate.id] = desc;
    predictions.push({
      candidate_id: candidate.id,
      predicted_latent_distance: candidate.distance_to_goal,
      evidence_kind: "prediction",
    });
  }
  criteria[ABSTAIN_LABEL] = "Insufficient verified evidence to prefer a candidate";

  const request: KaiDecisionRequest = {
    model,
    state: {
      context,
      scope: { ...authenticatedScope },
      jin: {
        bundle_sha256: ranking.bundle_sha256,
        classification: ranking.classification,
        data_policy: dataPolicy,
        score_semantics: SCORE_SEMANTICS,
        candidate_predictions: predictions,
        execution_verified: false,
      },
    },
    questions: {
      candidate: {
        type: "choice",
        instructions: KAI_INSTRUCTIONS,
        criteria,
      },
    },
  };
  serializeBoundedJson(request, MAX_EVIDENCE_BYTES);
  return request;
}

export function buildZenEvidence(
  ranking: Ranking,
  dataPolicy: DataPolicy,
  authenticatedScope: Scope,
  maxBytes = MAX_EVIDENCE_BYTES,
): ZenEvidence {
  validateRanking(ranking);
  requireScope(authenticatedScope, "authenticatedScope");
  if (!scopesEqual(ranking.scope, authenticatedScope)) {
    throw new JinContractError("ranking.scope does not match authenticatedScope");
  }
  validateDataPolicy(dataPolicy, authenticatedScope);

  const evidence: ZenEvidence = {
    schema: ZEN_EVIDENCE_SCHEMA,
    scope: { ...authenticatedScope },
    bundle_sha256: ranking.bundle_sha256,
    classification: ranking.classification,
    data_policy: dataPolicy,
    evidence_kind: "unverified_prediction",
    score_semantics: SCORE_SEMANTICS,
    execution_verified: false,
    candidates: ranking.candidates.map((c) => ({
      candidate_id: c.id,
      predicted_latent_distance: c.distance_to_goal,
    })),
  };
  serializeBoundedJson(evidence, maxBytes);
  return evidence;
}
