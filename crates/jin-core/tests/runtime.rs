use std::collections::BTreeSet;

use hanzo_jin_core::*;
use serde_json::{json, Value};

fn scope() -> Scope {
    Scope {
        org_id: "fixture-org".into(),
        project_id: "fixture-project".into(),
    }
}

fn fixture() -> Bundle {
    serde_json::from_value(json!({
        "schema": BUNDLE_SCHEMA,
        "model_id": "jin-numerical-fixture",
        "classification": "development",
        "data_policy": {"classification":"synthetic", "scope":null},
        "latent_dim": 2,
        "action_dim": 2,
        "action_schema": "hanzo.jin.fixture.action.v1",
        "projections": {
            "text": {
                "feature_space": {
                    "encoder_sha256": sha256(b"fixture encoder"),
                    "preprocessing_sha256": sha256(b"fixture preprocessing"),
                    "feature_schema": "fixture.features.v1",
                    "dimension": 3
                },
                "weight": {"rows":2,"cols":3,"data":[1.0,2.0,-1.0,0.5,0.0,1.0]},
                "bias": [0.25,-0.5]
            }
        },
        "dynamics": {
            "state_weight": {"rows":2,"cols":2,"data":[0.1,0.0,0.0,-0.2]},
            "action_weight": {"rows":2,"cols":2,"data":[1.0,0.0,0.0,1.0]},
            "bias":[0.05,-0.1]
        },
        "provenance": {
            "dataset_sha256":sha256(b"fixture data"),
            "split_sha256":sha256(b"fixture split"),
            "training_receipt_sha256":sha256(b"untrained numerical fixture")
        },
        "qualification": null
    }))
    .unwrap()
}

fn load(bundle: &Bundle, policy: &LoadPolicy) -> Result<Jin> {
    let bytes = serde_json::to_vec(bundle).unwrap();
    Jin::from_bytes(&bytes, &sha256(&bytes), policy)
}

fn development() -> LoadPolicy {
    LoadPolicy {
        allow_development: true,
        ..LoadPolicy::default()
    }
}

fn runtime() -> Jin {
    load(&fixture(), &development()).unwrap()
}

fn observation(model: &Jin) -> ProjectRequest {
    ProjectRequest {
        scope: scope(),
        observation_id: "observation-1".into(),
        modality: "text".into(),
        feature_space: model.bundle().projections["text"].feature_space.clone(),
        features: vec![1.0, 2.0, 3.0],
    }
}

fn state(model: &Jin) -> LatentState {
    model.project(&observation(model), &scope()).unwrap()
}

fn action(id: &str, features: Vec<f32>) -> Action {
    Action {
        id: id.into(),
        schema: "hanzo.jin.fixture.action.v1".into(),
        features,
    }
}

fn rank_request(model: &Jin) -> RankRequest {
    let current = state(model);
    let go = action("go", vec![0.5, -1.0]);
    let goal = model
        .predict(
            &PredictRequest {
                state: current.clone(),
                action: go.clone(),
            },
            &scope(),
        )
        .unwrap();
    RankRequest {
        state: current,
        goal,
        candidates: vec![action("stay", vec![0.0, 0.0]), go],
    }
}

fn allowed() -> BTreeSet<String> {
    ["go".into(), "stay".into()].into()
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().zip(b).all(|(&x, &y)| (x - y).abs() < 1e-5),
        "{a:?} != {b:?}"
    );
}

#[test]
fn affine_projection_matches_independent_hand_calculation() {
    let model = runtime();
    let result = state(&model);
    close(&result.values, &[2.25, 3.0]);
    assert_eq!(result.kind, StateKind::Observed);
    assert_eq!(result.scope, scope());
    assert_eq!(result.bundle_sha256, model.bundle_sha256());
}

#[test]
fn residual_dynamics_preserves_identity_term_and_marks_prediction() {
    let model = runtime();
    let request = PredictRequest {
        state: state(&model),
        action: action("go", vec![0.5, -1.0]),
    };
    let result = model.predict(&request, &scope()).unwrap();
    close(&result.values, &[3.025, 1.3]);
    assert_eq!(result.kind, StateKind::Predicted);
    assert_eq!(result.source_id, "go");
}

#[test]
fn ranking_uses_real_prediction_but_never_claims_calibrated_probability() {
    let model = runtime();
    let ranking = model
        .rank_candidates(&rank_request(&model), &scope(), &allowed())
        .unwrap();
    assert_eq!(ranking.candidates[0].id, "go");
    assert_eq!(ranking.candidates[0].distance_to_goal, 0.0);
    assert!(ranking.candidates[1].distance_to_goal > 0.0);
    assert_eq!(ranking.score_semantics, "latent_rmse_uncalibrated");
    assert_eq!(ranking.horizon, 1);
}

#[test]
fn default_policy_refuses_development_artifacts() {
    assert_eq!(
        load(&fixture(), &LoadPolicy::default()).unwrap_err().code,
        "unqualified_artifact"
    );
}

#[test]
fn classification_alone_cannot_qualify_a_bundle() {
    let mut bundle = fixture();
    bundle.classification = Classification::Qualified;
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "unqualified_artifact"
    );
    bundle.qualification = Some(Qualification {
        receipt_sha256: sha256(b"test-approved receipt"),
    });
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "unqualified_artifact"
    );
    let wrong = LoadPolicy {
        allow_development: true,
        approved_qualification_receipt_sha256: Some(sha256(b"wrong receipt")),
    };
    assert_eq!(
        load(&bundle, &wrong).unwrap_err().code,
        "qualification_mismatch"
    );
    let approved = LoadPolicy {
        allow_development: false,
        approved_qualification_receipt_sha256: Some(sha256(b"test-approved receipt")),
    };
    assert!(load(&bundle, &approved).is_ok());
}

#[test]
fn development_bundle_cannot_carry_a_qualification_claim() {
    let mut bundle = fixture();
    bundle.qualification = Some(Qualification {
        receipt_sha256: sha256(b"test receipt"),
    });
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "invalid_bundle"
    );
}

#[test]
fn changed_bytes_are_rejected_before_parsing() {
    let bytes = serde_json::to_vec(&fixture()).unwrap();
    let pin = sha256(&bytes);
    let mut changed = bytes;
    changed.push(b' ');
    assert_eq!(
        Jin::from_bytes(&changed, &pin, &development())
            .unwrap_err()
            .code,
        "artifact_mismatch"
    );
}

#[test]
fn invalid_digests_and_unknown_fields_are_rejected() {
    let bytes = serde_json::to_vec(&fixture()).unwrap();
    for pin in [
        "0".repeat(64),
        "a".repeat(63),
        "A".repeat(64),
        format!("sha256:{}", sha256(&bytes)),
    ] {
        assert_eq!(
            Jin::from_bytes(&bytes, &pin, &development())
                .unwrap_err()
                .code,
            "invalid_digest"
        );
    }
    let mut value = serde_json::to_value(fixture()).unwrap();
    value["pretend_trained"] = json!(true);
    let bytes = serde_json::to_vec(&value).unwrap();
    assert_eq!(
        Jin::from_bytes(&bytes, &sha256(&bytes), &development())
            .unwrap_err()
            .code,
        "invalid_bundle"
    );
}

#[test]
fn shape_and_provenance_validation_fail_closed() {
    let mut bundle = fixture();
    bundle.projections.get_mut("text").unwrap().weight.cols = 99;
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "dimension_mismatch"
    );
    let mut bundle = fixture();
    bundle.provenance.split_sha256 = "not-a-hash".into();
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "invalid_digest"
    );
    let mut bundle = fixture();
    bundle.action_dim = 0;
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "invalid_dimension"
    );
}

#[test]
fn scope_is_checked_before_feature_values() {
    let model = runtime();
    let mut request = observation(&model);
    request.scope.project_id = "different-project".into();
    request.features = vec![f32::NAN];
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "scope_mismatch"
    );
}

#[test]
fn state_goal_and_adapter_scope_cannot_cross_projects() {
    let model = runtime();
    let mut request = rank_request(&model);
    request.goal.scope.org_id = "another-org".into();
    assert_eq!(
        model
            .rank_candidates(&request, &scope(), &allowed())
            .unwrap_err()
            .code,
        "scope_mismatch"
    );
    let mut wrong = scope();
    wrong.project_id = "different".into();
    assert_eq!(
        model.enso_advice(&state(&model), &wrong).unwrap_err().code,
        "scope_mismatch"
    );
}

#[test]
fn private_artifact_scope_rejects_relabeling_requests_and_states() {
    let mut bundle = fixture();
    bundle.data_policy = DataPolicy {
        classification: DataClassification::Private,
        scope: Some(scope()),
    };
    let model = load(&bundle, &development()).unwrap();
    let mut other = scope();
    other.project_id = "project-b".into();
    let mut request = observation(&model);
    request.scope = other.clone();
    assert_eq!(
        model.project(&request, &other).unwrap_err().code,
        "artifact_scope_mismatch"
    );

    let mut current = state(&model);
    current.scope = other.clone();
    assert_eq!(
        model
            .predict(
                &PredictRequest {
                    state: current.clone(),
                    action: action("go", vec![0.5, -1.0]),
                },
                &other,
            )
            .unwrap_err()
            .code,
        "artifact_scope_mismatch"
    );
    assert_eq!(
        model.enso_advice(&current, &other).unwrap_err().code,
        "artifact_scope_mismatch"
    );

    let mut request = rank_request(&model);
    request.state.scope = other.clone();
    request.goal.scope = other.clone();
    assert_eq!(
        model
            .rank_candidates(&request, &other, &allowed())
            .unwrap_err()
            .code,
        "artifact_scope_mismatch"
    );
}

#[test]
fn private_artifact_policy_survives_enso_kai_zen_adapters() {
    let mut bundle = fixture();
    bundle.data_policy = DataPolicy {
        classification: DataClassification::Private,
        scope: Some(scope()),
    };
    let model = load(&bundle, &development()).unwrap();
    let enso = model.enso_advice(&state(&model), &scope()).unwrap();
    assert_eq!(enso.data_policy, bundle.data_policy);
    let mut ranking = model
        .rank_candidates(&rank_request(&model), &scope(), &allowed())
        .unwrap();
    let descriptions = [("go".into(), "Go".into()), ("stay".into(), "Stay".into())].into();
    let kai = model
        .kai_request(&ranking, &descriptions, "Task", &scope())
        .unwrap();
    assert_eq!(
        kai["state"]["jin"]["data_policy"]["classification"],
        "private"
    );
    let zen: Value = serde_json::from_str(
        &model
            .zen_evidence(&ranking, &scope(), MAX_EVIDENCE_BYTES)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(zen["data_policy"]["classification"], "private");

    let mut other = scope();
    other.project_id = "project-b".into();
    ranking.scope = other.clone();
    for candidate in &mut ranking.candidates {
        candidate.predicted_state.scope = other.clone();
    }
    assert_eq!(
        model
            .kai_request(&ranking, &descriptions, "Task", &other)
            .unwrap_err()
            .code,
        "artifact_scope_mismatch"
    );
    assert_eq!(
        model
            .zen_evidence(&ranking, &other, MAX_EVIDENCE_BYTES)
            .unwrap_err()
            .code,
        "artifact_scope_mismatch"
    );
}

#[test]
fn data_policy_is_required_and_cannot_omit_private_scope() {
    let mut bundle = fixture();
    bundle.data_policy.classification = DataClassification::Private;
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "invalid_data_policy"
    );
    bundle.data_policy.classification = DataClassification::Public;
    bundle.data_policy.scope = Some(scope());
    assert_eq!(
        load(&bundle, &development()).unwrap_err().code,
        "invalid_data_policy"
    );
    let mut value = serde_json::to_value(fixture()).unwrap();
    value.as_object_mut().unwrap().remove("data_policy");
    let bytes = serde_json::to_vec(&value).unwrap();
    assert_eq!(
        Jin::from_bytes(&bytes, &sha256(&bytes), &development())
            .unwrap_err()
            .code,
        "invalid_bundle"
    );
}

#[test]
fn exact_encoder_and_preprocessing_are_required() {
    let model = runtime();
    let mut request = observation(&model);
    request.feature_space.encoder_sha256 = sha256(b"another encoder");
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "feature_space_mismatch"
    );
    let mut request = observation(&model);
    request.feature_space.preprocessing_sha256 = sha256(b"another preprocessing");
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "feature_space_mismatch"
    );
    let mut request = observation(&model);
    request.modality = "audio".into();
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "unknown_modality"
    );
}

#[test]
fn input_nonfinite_and_wrong_lengths_are_rejected() {
    let model = runtime();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut request = observation(&model);
        request.features[0] = bad;
        assert_eq!(
            model.project(&request, &scope()).unwrap_err().code,
            "non_finite"
        );
    }
    let mut request = observation(&model);
    request.features.pop();
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "dimension_mismatch"
    );
}

#[test]
fn numerical_overflow_is_an_error_not_a_valid_state() {
    let model = runtime();
    let mut request = observation(&model);
    request.features = vec![f32::MAX, f32::MAX, 0.0];
    assert_eq!(
        model.project(&request, &scope()).unwrap_err().code,
        "non_finite"
    );
}

#[test]
fn state_artifact_and_action_coordinate_mismatches_are_rejected() {
    let model = runtime();
    let mut request = PredictRequest {
        state: state(&model),
        action: action("go", vec![0.0, 0.0]),
    };
    request.state.bundle_sha256 = sha256(b"another artifact");
    assert_eq!(
        model.predict(&request, &scope()).unwrap_err().code,
        "state_mismatch"
    );
    request.state = state(&model);
    request.action.schema = "some-other-action-space".into();
    assert_eq!(
        model.predict(&request, &scope()).unwrap_err().code,
        "action_schema_mismatch"
    );
}

#[test]
fn candidate_allowlist_is_a_separate_host_input() {
    let model = runtime();
    let request = rank_request(&model);
    assert_eq!(
        model
            .rank_candidates(&request, &scope(), &["go".into()].into())
            .unwrap_err()
            .code,
        "candidate_not_allowed"
    );
    assert_eq!(
        model
            .rank_candidates(&request, &scope(), &BTreeSet::new())
            .unwrap_err()
            .code,
        "candidate_not_allowed"
    );
}

#[test]
fn candidate_duplicates_and_large_batches_are_rejected() {
    let model = runtime();
    let mut request = rank_request(&model);
    request.candidates.push(request.candidates[0].clone());
    assert_eq!(
        model
            .rank_candidates(&request, &scope(), &allowed())
            .unwrap_err()
            .code,
        "duplicate_candidate"
    );
    request.candidates = vec![action("go", vec![0.0, 0.0]); MAX_CANDIDATES + 1];
    assert_eq!(
        model
            .rank_candidates(&request, &scope(), &allowed())
            .unwrap_err()
            .code,
        "resource_limit"
    );
}

#[test]
fn candidate_permutation_preserves_rank_and_ties_use_ids() {
    let model = runtime();
    let mut request = rank_request(&model);
    request.candidates[0].features = request.candidates[1].features.clone();
    let first = model
        .rank_candidates(&request, &scope(), &allowed())
        .unwrap();
    request.candidates.reverse();
    let second = model
        .rank_candidates(&request, &scope(), &allowed())
        .unwrap();
    assert_eq!(
        serde_json::to_value(first).unwrap(),
        serde_json::to_value(second).unwrap()
    );
}

#[test]
fn offline_enso_kai_zen_flow_uses_typed_honest_evidence() {
    let model = runtime();
    let ranking = model
        .rank_candidates(&rank_request(&model), &scope(), &allowed())
        .unwrap();
    let enso = model.enso_advice(&state(&model), &scope()).unwrap();
    assert!(!enso.route_override);
    assert_eq!(enso.calibration_status, "uncalibrated");
    let descriptions = [
        ("go".into(), "Move to the target fixture state".into()),
        ("stay".into(), "Leave the fixture unchanged".into()),
    ]
    .into();
    let kai = model
        .kai_request(
            &ranking,
            &descriptions,
            "Which approved candidate should be inspected next?",
            &scope(),
        )
        .unwrap();
    assert_eq!(kai["model"], "kai");
    assert_eq!(kai["questions"]["candidate"]["type"], "choice");
    assert_eq!(
        kai["questions"]["candidate"]["criteria"]
            .as_object()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(kai["state"]["jin"]["execution_verified"], false);
    let zen: Value = serde_json::from_str(
        &model
            .zen_evidence(&ranking, &scope(), MAX_EVIDENCE_BYTES)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(zen["evidence_kind"], "unverified_prediction");
    assert_eq!(zen["execution_verified"], false);
    assert!(zen.get("system").is_none());
}

#[test]
fn bounded_evidence_refuses_truncation_and_forged_semantics() {
    let model = runtime();
    let mut ranking = model
        .rank_candidates(&rank_request(&model), &scope(), &allowed())
        .unwrap();
    assert_eq!(
        model.zen_evidence(&ranking, &scope(), 10).unwrap_err().code,
        "resource_limit"
    );
    ranking.score_semantics = "calibrated_success_probability".into();
    assert_eq!(
        model
            .zen_evidence(&ranking, &scope(), MAX_EVIDENCE_BYTES)
            .unwrap_err()
            .code,
        "ranking_mismatch"
    );
}

#[test]
fn malformed_prediction_and_missing_candidate_description_are_rejected() {
    let model = runtime();
    let mut ranking = model
        .rank_candidates(&rank_request(&model), &scope(), &allowed())
        .unwrap();
    let incomplete = [("go".into(), "A candidate".into())].into();
    assert_eq!(
        model
            .kai_request(&ranking, &incomplete, "Task", &scope())
            .unwrap_err()
            .code,
        "candidate_mismatch"
    );
    ranking.candidates[0].predicted_state.kind = StateKind::Observed;
    assert_eq!(
        model
            .zen_evidence(&ranking, &scope(), MAX_EVIDENCE_BYTES)
            .unwrap_err()
            .code,
        "invalid_prediction"
    );
}
