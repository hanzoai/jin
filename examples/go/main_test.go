package main

import (
	"strings"
	"testing"
)

func TestSampleBundleContracts(t *testing.T) {
	summary, kaiReq, err := sampleBundle("kai")
	if err != nil {
		t.Fatalf("sampleBundle failed: %v", err)
	}
	if kaiReq.State.Jin.ExecutionVerified {
		t.Fatal("expected execution_verified=false")
	}
	if _, ok := kaiReq.Questions.Candidate.Criteria[AbstainLabel]; !ok {
		t.Fatalf("expected %s in criteria", AbstainLabel)
	}
	advice, ok := summary["enso_advice"].(EnsoAdvice)
	if !ok {
		t.Fatal("expected EnsoAdvice in summary")
	}
	if advice.RouteOverride {
		t.Fatal("expected route_override=false")
	}
	if advice.CalibrationStatus != "uncalibrated" {
		t.Fatalf("expected calibration_status=uncalibrated, got %q", advice.CalibrationStatus)
	}
}

func TestRejectsCrossTenantPrivatePolicy(t *testing.T) {
	scope := Scope{OrgID: "hanzo-demo", ProjectID: "routing-eval"}
	other := Scope{OrgID: "other-org", ProjectID: "other-proj"}
	state := LatentState{
		Schema:         StateSchema,
		Scope:          scope,
		ModelID:        "jin-latent-v1",
		BundleSHA256:   strings.Repeat("a", 64),
		Classification: "qualified",
		SourceID:       "obs-001",
		Kind:           "observed",
		Values:         []float64{0.1, 0.2},
	}
	policy := DataPolicy{Classification: "private", Scope: &other}
	if _, err := buildEnsoAdvice(state, policy, scope); err == nil {
		t.Fatal("expected cross-tenant private policy error")
	}
}
