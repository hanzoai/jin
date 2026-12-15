/**
 * End-to-end Hanzo Jin public contract workflow (offline by default, optional --live).
 *
 * Run offline:
 *   node examples/typescript/jin_workflow.ts
 * Run live against api.hanzo.ai:
 *   HANZO_API_KEY=... node examples/typescript/jin_workflow.ts --live
 */

import {
  HanzoJinClient,
  RANKING_SCHEMA,
  SCORE_SEMANTICS,
  STATE_SCHEMA,
  buildEnsoAdvice,
  buildKaiDecisionRequest,
  buildZenEvidence,
  type DataPolicy,
  type LatentState,
  type Ranking,
  type Scope,
} from "../../sdk/typescript/src/index.ts";

const SAMPLE_DIGEST = "a".repeat(64);

const scope: Scope = { org_id: "hanzo-demo", project_id: "routing-eval" };
const policy: DataPolicy = { classification: "public", scope: null };

const observedState: LatentState = {
  schema: STATE_SCHEMA,
  scope,
  model_id: "jin-latent-v1",
  bundle_sha256: SAMPLE_DIGEST,
  classification: "qualified",
  source_id: "obs-001",
  kind: "observed",
  values: [0.12, -0.34, 0.56, 0.78],
};

const ranking: Ranking = {
  schema: RANKING_SCHEMA,
  scope,
  model_id: "jin-latent-v1",
  bundle_sha256: SAMPLE_DIGEST,
  classification: "qualified",
  score_semantics: SCORE_SEMANTICS,
  horizon: 1,
  candidates: [
    {
      id: "retry_with_backoff",
      distance_to_goal: 0.18,
      predicted_state: {
        schema: STATE_SCHEMA,
        scope,
        model_id: "jin-latent-v1",
        bundle_sha256: SAMPLE_DIGEST,
        classification: "qualified",
        source_id: "pred-retry_with_backoff",
        kind: "predicted",
        values: [0.14, -0.31, 0.55, 0.79],
      },
    },
    {
      id: "failover_region",
      distance_to_goal: 0.41,
      predicted_state: {
        schema: STATE_SCHEMA,
        scope,
        model_id: "jin-latent-v1",
        bundle_sha256: SAMPLE_DIGEST,
        classification: "qualified",
        source_id: "pred-failover_region",
        kind: "predicted",
        values: [0.22, -0.19, 0.42, 0.65],
      },
    },
  ],
};

const descriptions: Record<string, string> = {
  retry_with_backoff: "Retry idempotent request with exponential backoff",
  failover_region: "Route traffic to secondary region after health verification",
};

const context =
  "Primary inference pool p99 latency reached 1800ms after a burst in traffic; health checks remain green.";

const env = (globalThis as { process?: { env?: Record<string, string | undefined>; argv?: string[] } }).process;
const isLive = env?.argv?.includes("--live") ?? false;
const kaiModel = env?.env?.KAI_MODEL ?? "kai";
const zenModel = env?.env?.ZEN_MODEL ?? "zen";

const ensoAdvice = buildEnsoAdvice(observedState, policy, scope);
const kaiRequest = buildKaiDecisionRequest(ranking, descriptions, context, policy, scope, kaiModel);
const zenEvidence = buildZenEvidence(ranking, policy, scope);

if (!isLive) {
  console.log(
    JSON.stringify(
      {
        state: observedState,
        ranking,
        enso_advice: ensoAdvice,
        kai_request: kaiRequest,
        zen_evidence: zenEvidence,
      },
      null,
      2,
    ),
  );
} else {
  const client = new HanzoJinClient();
  const kaiResponse = await client.decideWithKai(kaiRequest);
  const zenResponse = await client.chatWithZen(
    zenEvidence,
    "Summarize the operational trade-offs between the candidate actions without assuming any prediction is verified.",
    { model: zenModel },
  );
  console.log(JSON.stringify({ kai_response: kaiResponse, zen_response: zenResponse }, null, 2));
}
