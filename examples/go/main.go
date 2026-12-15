// Public Hanzo Jin wire contract example in Go (stdlib only).
// Runs offline contract validation by default; pass --live with HANZO_API_KEY
// to send the Kai decision request to https://api.hanzo.ai/v1/decisions.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"
)

const (
	StateSchema       = "hanzo.jin.state.v1"
	RankingSchema     = "hanzo.jin.ranking.v1"
	EnsoAdviceSchema  = "hanzo.jin.enso_advice.v1"
	ZenEvidenceSchema = "hanzo.jin.zen_evidence.v1"
	LatentFeature     = "hanzo.jin.latent.v1"
	ScoreSemantics    = "latent_rmse_uncalibrated"
	AbstainLabel      = "__jin_abstain__"
	MaxDim            = 4096
	MaxCandidates     = 64
	MaxEvidenceBytes  = 16 * 1024
	DefaultBaseURL    = "https://api.hanzo.ai"
	KaiInstructions   = "Evaluate the candidate descriptions and task evidence. Jin distances are uncalibrated predictions, not probabilities or proof of reachability. Choose abstention if evidence is insufficient. This decision does not authorize execution."
)

var sha256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

type Scope struct {
	OrgID     string `json:"org_id"`
	ProjectID string `json:"project_id"`
}

type DataPolicy struct {
	Classification string `json:"classification"`
	Scope          *Scope `json:"scope"`
}

type LatentState struct {
	Schema         string    `json:"schema"`
	Scope          Scope     `json:"scope"`
	ModelID        string    `json:"model_id"`
	BundleSHA256   string    `json:"bundle_sha256"`
	Classification string    `json:"classification"`
	SourceID       string    `json:"source_id"`
	Kind           string    `json:"kind"`
	Values         []float64 `json:"values"`
}

type RankedCandidate struct {
	ID             string      `json:"id"`
	DistanceToGoal float64     `json:"distance_to_goal"`
	PredictedState LatentState `json:"predicted_state"`
}

type Ranking struct {
	Schema         string            `json:"schema"`
	Scope          Scope             `json:"scope"`
	ModelID        string            `json:"model_id"`
	BundleSHA256   string            `json:"bundle_sha256"`
	Classification string            `json:"classification"`
	ScoreSemantics string            `json:"score_semantics"`
	Horizon        int               `json:"horizon"`
	Candidates     []RankedCandidate `json:"candidates"`
}

type EnsoAdvice struct {
	Schema            string     `json:"schema"`
	Scope             Scope      `json:"scope"`
	ModelID           string     `json:"model_id"`
	BundleSHA256      string     `json:"bundle_sha256"`
	Classification    string     `json:"classification"`
	DataPolicy        DataPolicy `json:"data_policy"`
	FeatureSchema     string     `json:"feature_schema"`
	Features          []float64  `json:"features"`
	CalibrationStatus string     `json:"calibration_status"`
	RouteOverride     bool       `json:"route_override"`
}

type KaiCandidatePrediction struct {
	CandidateID             string  `json:"candidate_id"`
	PredictedLatentDistance float64 `json:"predicted_latent_distance"`
	EvidenceKind            string  `json:"evidence_kind"`
}

type KaiJinState struct {
	BundleSHA256         string                   `json:"bundle_sha256"`
	Classification       string                   `json:"classification"`
	DataPolicy           DataPolicy               `json:"data_policy"`
	ScoreSemantics       string                   `json:"score_semantics"`
	CandidatePredictions []KaiCandidatePrediction `json:"candidate_predictions"`
	ExecutionVerified    bool                     `json:"execution_verified"`
}

type KaiState struct {
	Context string      `json:"context"`
	Scope   Scope       `json:"scope"`
	Jin     KaiJinState `json:"jin"`
}

type KaiChoiceQuestion struct {
	Type         string            `json:"type"`
	Instructions string            `json:"instructions"`
	Criteria     map[string]string `json:"criteria"`
}

type KaiQuestions struct {
	Candidate KaiChoiceQuestion `json:"candidate"`
}

type KaiDecisionRequest struct {
	Model     string       `json:"model"`
	State     KaiState     `json:"state"`
	Questions KaiQuestions `json:"questions"`
}

type ZenCandidate struct {
	CandidateID             string  `json:"candidate_id"`
	PredictedLatentDistance float64 `json:"predicted_latent_distance"`
}

type ZenEvidence struct {
	Schema            string         `json:"schema"`
	Scope             Scope          `json:"scope"`
	BundleSHA256      string         `json:"bundle_sha256"`
	Classification    string         `json:"classification"`
	DataPolicy        DataPolicy     `json:"data_policy"`
	EvidenceKind      string         `json:"evidence_kind"`
	ScoreSemantics    string         `json:"score_semantics"`
	ExecutionVerified bool           `json:"execution_verified"`
	Candidates        []ZenCandidate `json:"candidates"`
}

func validatePolicy(policy DataPolicy, authenticated Scope) error {
	switch policy.Classification {
	case "synthetic", "public":
		return nil
	case "private":
		if policy.Scope == nil || *policy.Scope != authenticated {
			return errors.New("private data_policy scope must match authenticated scope")
		}
		return nil
	default:
		return fmt.Errorf("invalid data_policy classification %q", policy.Classification)
	}
}

func validateState(state LatentState) error {
	if state.Schema != StateSchema {
		return fmt.Errorf("invalid state schema %q", state.Schema)
	}
	if strings.TrimSpace(state.Scope.OrgID) == "" || strings.TrimSpace(state.Scope.ProjectID) == "" {
		return errors.New("scope org_id and project_id are required")
	}
	if !sha256Pattern.MatchString(state.BundleSHA256) {
		return errors.New("bundle_sha256 must be 64 lowercase hex chars")
	}
	if state.Kind != "observed" && state.Kind != "predicted" {
		return fmt.Errorf("invalid state kind %q", state.Kind)
	}
	if len(state.Values) == 0 || len(state.Values) > MaxDim {
		return fmt.Errorf("state values length must be in 1..=%d", MaxDim)
	}
	for _, v := range state.Values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errors.New("state values must be finite")
		}
	}
	return nil
}

func buildEnsoAdvice(state LatentState, policy DataPolicy, authenticated Scope) (EnsoAdvice, error) {
	if err := validateState(state); err != nil {
		return EnsoAdvice{}, err
	}
	if state.Scope != authenticated {
		return EnsoAdvice{}, errors.New("state scope does not match authenticated scope")
	}
	if err := validatePolicy(policy, authenticated); err != nil {
		return EnsoAdvice{}, err
	}
	return EnsoAdvice{
		Schema:            EnsoAdviceSchema,
		Scope:             authenticated,
		ModelID:           state.ModelID,
		BundleSHA256:      state.BundleSHA256,
		Classification:    state.Classification,
		DataPolicy:        policy,
		FeatureSchema:     LatentFeature,
		Features:          append([]float64(nil), state.Values...),
		CalibrationStatus: "uncalibrated",
		RouteOverride:     false,
	}, nil
}

func buildKaiRequest(
	ranking Ranking,
	descriptions map[string]string,
	context string,
	policy DataPolicy,
	authenticated Scope,
	model string,
) (KaiDecisionRequest, error) {
	if ranking.Schema != RankingSchema || ranking.ScoreSemantics != ScoreSemantics || ranking.Horizon != 1 {
		return KaiDecisionRequest{}, errors.New("invalid ranking header")
	}
	if ranking.Scope != authenticated {
		return KaiDecisionRequest{}, errors.New("ranking scope does not match authenticated scope")
	}
	if err := validatePolicy(policy, authenticated); err != nil {
		return KaiDecisionRequest{}, err
	}
	if strings.TrimSpace(context) == "" || len(context) > 8192 {
		return KaiDecisionRequest{}, errors.New("context must be 1..=8192 bytes")
	}
	if len(ranking.Candidates) == 0 || len(ranking.Candidates) > MaxCandidates {
		return KaiDecisionRequest{}, errors.New("ranking candidates out of bounds")
	}
	if len(descriptions) != len(ranking.Candidates) {
		return KaiDecisionRequest{}, errors.New("descriptions must match ranked candidates")
	}

	criteria := make(map[string]string, len(ranking.Candidates)+1)
	predictions := make([]KaiCandidatePrediction, 0, len(ranking.Candidates))
	for _, c := range ranking.Candidates {
		if c.ID == AbstainLabel {
			return KaiDecisionRequest{}, errors.New("candidate cannot use reserved abstain label")
		}
		if c.DistanceToGoal < 0 || math.IsNaN(c.DistanceToGoal) || math.IsInf(c.DistanceToGoal, 0) {
			return KaiDecisionRequest{}, errors.New("candidate distance must be finite and >= 0")
		}
		desc, ok := descriptions[c.ID]
		if !ok || strings.TrimSpace(desc) == "" {
			return KaiDecisionRequest{}, fmt.Errorf("missing description for %q", c.ID)
		}
		criteria[c.ID] = desc
		predictions = append(predictions, KaiCandidatePrediction{
			CandidateID:             c.ID,
			PredictedLatentDistance: c.DistanceToGoal,
			EvidenceKind:            "prediction",
		})
	}
	criteria[AbstainLabel] = "Insufficient verified evidence to prefer a candidate"

	req := KaiDecisionRequest{
		Model: model,
		State: KaiState{
			Context: context,
			Scope:   authenticated,
			Jin: KaiJinState{
				BundleSHA256:         ranking.BundleSHA256,
				Classification:       ranking.Classification,
				DataPolicy:           policy,
				ScoreSemantics:       ranking.ScoreSemantics,
				CandidatePredictions: predictions,
				ExecutionVerified:    false,
			},
		},
		Questions: KaiQuestions{
			Candidate: KaiChoiceQuestion{
				Type:         "choice",
				Instructions: KaiInstructions,
				Criteria:     criteria,
			},
		},
	}

	encoded, err := json.Marshal(req)
	if err != nil {
		return KaiDecisionRequest{}, err
	}
	if len(encoded) > MaxEvidenceBytes {
		return KaiDecisionRequest{}, errors.New("kai request exceeds 16 KiB evidence budget")
	}
	return req, nil
}

func buildZenEvidence(ranking Ranking, policy DataPolicy, authenticated Scope) (ZenEvidence, error) {
	if ranking.Scope != authenticated {
		return ZenEvidence{}, errors.New("ranking scope does not match authenticated scope")
	}
	if err := validatePolicy(policy, authenticated); err != nil {
		return ZenEvidence{}, err
	}
	candidates := make([]ZenCandidate, 0, len(ranking.Candidates))
	for _, c := range ranking.Candidates {
		candidates = append(candidates, ZenCandidate{
			CandidateID:             c.ID,
			PredictedLatentDistance: c.DistanceToGoal,
		})
	}
	ev := ZenEvidence{
		Schema:            ZenEvidenceSchema,
		Scope:             authenticated,
		BundleSHA256:      ranking.BundleSHA256,
		Classification:    ranking.Classification,
		DataPolicy:        policy,
		EvidenceKind:      "unverified_prediction",
		ScoreSemantics:    ranking.ScoreSemantics,
		ExecutionVerified: false,
		Candidates:        candidates,
	}
	encoded, err := json.Marshal(ev)
	if err != nil {
		return ZenEvidence{}, err
	}
	if len(encoded) > MaxEvidenceBytes {
		return ZenEvidence{}, errors.New("zen evidence exceeds 16 KiB budget")
	}
	return ev, nil
}

func sampleBundle(model string) (map[string]any, KaiDecisionRequest, error) {
	digest := strings.Repeat("a", 64)
	scope := Scope{OrgID: "hanzo-demo", ProjectID: "routing-eval"}
	policy := DataPolicy{Classification: "public", Scope: nil}

	observed := LatentState{
		Schema:         StateSchema,
		Scope:          scope,
		ModelID:        "jin-latent-v1",
		BundleSHA256:   digest,
		Classification: "qualified",
		SourceID:       "obs-001",
		Kind:           "observed",
		Values:         []float64{0.12, -0.34, 0.56, 0.78},
	}
	ranking := Ranking{
		Schema:         RankingSchema,
		Scope:          scope,
		ModelID:        "jin-latent-v1",
		BundleSHA256:   digest,
		Classification: "qualified",
		ScoreSemantics: ScoreSemantics,
		Horizon:        1,
		Candidates: []RankedCandidate{
			{
				ID:             "retry_with_backoff",
				DistanceToGoal: 0.18,
				PredictedState: LatentState{
					Schema:         StateSchema,
					Scope:          scope,
					ModelID:        "jin-latent-v1",
					BundleSHA256:   digest,
					Classification: "qualified",
					SourceID:       "pred-retry_with_backoff",
					Kind:           "predicted",
					Values:         []float64{0.14, -0.31, 0.55, 0.79},
				},
			},
			{
				ID:             "failover_region",
				DistanceToGoal: 0.41,
				PredictedState: LatentState{
					Schema:         StateSchema,
					Scope:          scope,
					ModelID:        "jin-latent-v1",
					BundleSHA256:   digest,
					Classification: "qualified",
					SourceID:       "pred-failover_region",
					Kind:           "predicted",
					Values:         []float64{0.22, -0.19, 0.42, 0.65},
				},
			},
		},
	}
	descriptions := map[string]string{
		"retry_with_backoff": "Retry idempotent request with exponential backoff",
		"failover_region":    "Route traffic to secondary region after health verification",
	}
	context := "Primary inference pool p99 latency reached 1800ms after a burst in traffic; health checks remain green."

	advice, err := buildEnsoAdvice(observed, policy, scope)
	if err != nil {
		return nil, KaiDecisionRequest{}, err
	}
	kaiReq, err := buildKaiRequest(ranking, descriptions, context, policy, scope, model)
	if err != nil {
		return nil, KaiDecisionRequest{}, err
	}
	zenEv, err := buildZenEvidence(ranking, policy, scope)
	if err != nil {
		return nil, KaiDecisionRequest{}, err
	}

	out := map[string]any{
		"state":        observed,
		"ranking":      ranking,
		"enso_advice":  advice,
		"kai_request":  kaiReq,
		"zen_evidence": zenEv,
	}
	return out, kaiReq, nil
}

func postKaiDecision(kaiReq KaiDecisionRequest) ([]byte, error) {
	apiKey := os.Getenv("HANZO_API_KEY")
	if apiKey == "" {
		return nil, errors.New("HANZO_API_KEY environment variable is required for --live")
	}
	baseURL := os.Getenv("HANZO_BASE_URL")
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")

	payload, err := json.Marshal(kaiReq)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/decisions", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+apiKey)
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, body)
	}
	return body, nil
}

func main() {
	live := flag.Bool("live", false, "POST the Kai decision request to api.hanzo.ai (requires HANZO_API_KEY)")
	flag.Parse()

	model := os.Getenv("KAI_MODEL")
	if model == "" {
		model = "kai"
	}

	summary, kaiReq, err := sampleBundle(model)
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}

	if !*live {
		encoded, err := json.MarshalIndent(summary, "", "  ")
		if err != nil {
			fmt.Fprintln(os.Stderr, "Error:", err)
			os.Exit(1)
		}
		fmt.Println(string(encoded))
		return
	}

	resp, err := postKaiDecision(kaiReq)
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
	fmt.Println(string(resp))
}
