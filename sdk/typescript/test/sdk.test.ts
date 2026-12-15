import test from "node:test";
import assert from "node:assert/strict";

import {
  ABSTAIN_LABEL,
  ENSO_ADVICE_SCHEMA,
  HanzoJinClient,
  JinContractError,
  RANKING_SCHEMA,
  SCORE_SEMANTICS,
  STATE_SCHEMA,
  ZEN_EVIDENCE_SCHEMA,
  buildEnsoAdvice,
  buildKaiDecisionRequest,
  buildZenEvidence,
  serializeBoundedJson,
  type DataPolicy,
  type LatentState,
  type Ranking,
  type Scope,
} from "../src/index.ts";

const DIGEST = "a".repeat(64);

function sampleFixture(): {
  scope: Scope;
  policy: DataPolicy;
  observed: LatentState;
  ranking: Ranking;
  descriptions: Record<string, string>;
} {
  const scope: Scope = { org_id: "hanzo-demo", project_id: "routing-eval" };
  const policy: DataPolicy = { classification: "public", scope: null };
  const observed: LatentState = {
    schema: STATE_SCHEMA,
    scope,
    model_id: "jin-latent-v1",
    bundle_sha256: DIGEST,
    classification: "qualified",
    source_id: "obs-001",
    kind: "observed",
    values: [0.12, -0.34, 0.56, 0.78],
  };
  const ranking: Ranking = {
    schema: RANKING_SCHEMA,
    scope,
    model_id: "jin-latent-v1",
    bundle_sha256: DIGEST,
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
          bundle_sha256: DIGEST,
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
          bundle_sha256: DIGEST,
          classification: "qualified",
          source_id: "pred-failover_region",
          kind: "predicted",
          values: [0.22, -0.19, 0.42, 0.65],
        },
      },
    ],
  };
  const descriptions = {
    retry_with_backoff: "Retry idempotent request with exponential backoff",
    failover_region: "Route traffic to secondary region after health verification",
  };
  return { scope, policy, observed, ranking, descriptions };
}

test("Enso advice preserves uncalibrated and route_override=false invariants", () => {
  const { scope, policy, observed } = sampleFixture();
  const advice = buildEnsoAdvice(observed, policy, scope);
  assert.equal(advice.schema, ENSO_ADVICE_SCHEMA);
  assert.equal(advice.calibration_status, "uncalibrated");
  assert.equal(advice.route_override, false);
});

test("Kai decision request includes __jin_abstain__ and execution_verified=false", () => {
  const { scope, policy, ranking, descriptions } = sampleFixture();
  const req = buildKaiDecisionRequest(
    ranking,
    descriptions,
    "Upstream latency spiked to p99=1800ms on primary pool.",
    policy,
    scope,
  );
  assert.equal(req.model, "kai");
  assert.equal(req.state.jin.execution_verified, false);
  assert.equal(req.state.jin.score_semantics, SCORE_SEMANTICS);
  assert.ok(ABSTAIN_LABEL in req.questions.candidate.criteria);
});

test("Zen evidence is untrusted and bounded", () => {
  const { scope, policy, ranking } = sampleFixture();
  const ev = buildZenEvidence(ranking, policy, scope);
  assert.equal(ev.schema, ZEN_EVIDENCE_SCHEMA);
  assert.equal(ev.evidence_kind, "unverified_prediction");
  assert.equal(ev.execution_verified, false);
  assert.ok(serializeBoundedJson(ev).length > 0);
});

test("Rejects cross-tenant private policy and tight byte budget", () => {
  const { scope, observed, ranking, policy } = sampleFixture();
  const badPrivate: DataPolicy = {
    classification: "private",
    scope: { org_id: "other-org", project_id: "other-proj" },
  };
  assert.throws(() => buildEnsoAdvice(observed, badPrivate, scope), JinContractError);
  assert.throws(() => buildZenEvidence(ranking, policy, scope, 32), JinContractError);
});

test("Client refuses live calls without HANZO_API_KEY", async () => {
  const { scope, policy, ranking, descriptions } = sampleFixture();
  const req = buildKaiDecisionRequest(ranking, descriptions, "Latency alert", policy, scope);
  const client = new HanzoJinClient({ apiKey: "" });
  await assert.rejects(() => client.decideWithKai(req), /HANZO_API_KEY/);
});
