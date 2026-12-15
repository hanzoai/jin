use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use hanzo_jin_core::sha256;
use serde_json::{json, Value};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture {
    directory: PathBuf,
    path: PathBuf,
    hash: String,
    features: Value,
}

impl Fixture {
    fn new() -> Self {
        let directory = std::env::temp_dir().join(format!(
            "jin-cli-fixture-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("bundle.json");
        let features = json!({
            "encoder_sha256":sha256(b"fixture encoder"),
            "preprocessing_sha256":sha256(b"fixture preprocessing"),
            "feature_schema":"test.features.v1",
            "dimension":2
        });
        let matrix = json!({"rows":2,"cols":2,"data":[1.0,0.0,0.0,1.0]});
        let bytes = serde_json::to_vec(&json!({
            "schema":"hanzo.jin.bundle.v1",
            "model_id":"untrained-cli-fixture",
            "classification":"development",
            "data_policy":{"classification":"synthetic","scope":null},
            "latent_dim":2,
            "action_dim":2,
            "action_schema":"test.actions.v1",
            "projections":{"text":{
                "feature_space":features,
                "weight":matrix,
                "bias":[0.0,0.0]
            }},
            "dynamics":{
                "state_weight":{"rows":2,"cols":2,"data":[0.0,0.0,0.0,0.0]},
                "action_weight":matrix,
                "bias":[0.0,0.0]
            },
            "provenance":{
                "dataset_sha256":sha256(b"fixture data"),
                "split_sha256":sha256(b"fixture split"),
                "training_receipt_sha256":sha256(b"untrained numerical fixture")
            },
            "qualification":null
        }))
        .unwrap();
        std::fs::write(&path, &bytes).unwrap();
        Self {
            directory,
            path,
            hash: sha256(&bytes),
            features,
        }
    }

    fn observation(&self) -> Value {
        json!({
            "scope":{"org_id":"org-a","project_id":"project-a"},
            "observation_id":"fixture-observation",
            "modality":"text",
            "feature_space":self.features,
            "features":[1.25,-2.0]
        })
    }

    fn run(&self, command: &str, flags: &[&str], input: &Value) -> (i32, Value) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_jin"))
            .args([
                command,
                "--bundle",
                self.path.to_str().unwrap(),
                "--bundle-sha256",
                &self.hash,
                "--org",
                "org-a",
                "--project",
                "project-a",
            ])
            .args(flags)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A rejected admission can exit without reading stdin. Small test input
        // may then hit a closed pipe; the process exit code is the assertion.
        let _ = child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(input).unwrap());
        let output = child.wait_with_output().unwrap();
        assert!(output.stderr.is_empty());
        (
            output.status.code().unwrap(),
            serde_json::from_slice(&output.stdout).unwrap(),
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.directory).unwrap();
    }
}

#[test]
fn actual_cli_requires_explicit_development_admission() {
    let fixture = Fixture::new();
    let (code, response) = fixture.run("project", &[], &fixture.observation());
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "unqualified_artifact");
    let (code, state) = fixture.run("project", &["--allow-development"], &fixture.observation());
    assert_eq!(code, 0);
    assert_eq!(state["values"], json!([1.25, -2.0]));
    assert_eq!(state["classification"], "development");
}

#[test]
fn actual_cli_does_not_accept_payload_scope_as_authentication() {
    let fixture = Fixture::new();
    let mut input = fixture.observation();
    input["scope"]["project_id"] = json!("project-b");
    let (code, response) = fixture.run("project", &["--allow-development"], &input);
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "scope_mismatch");
}

#[test]
fn actual_cli_enforces_private_artifact_scope() {
    let mut fixture = Fixture::new();
    let mut bundle: Value = serde_json::from_slice(&std::fs::read(&fixture.path).unwrap()).unwrap();
    bundle["data_policy"] = json!({
        "classification":"private",
        "scope":{"org_id":"org-a", "project_id":"project-b"}
    });
    let bytes = serde_json::to_vec(&bundle).unwrap();
    fixture.hash = sha256(&bytes);
    std::fs::write(&fixture.path, bytes).unwrap();
    let (code, response) = fixture.run("project", &["--allow-development"], &fixture.observation());
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "artifact_scope_mismatch");
}

#[test]
fn actual_cli_detects_changed_artifact_bytes() {
    let fixture = Fixture::new();
    let mut bytes = std::fs::read(&fixture.path).unwrap();
    bytes.push(b' ');
    std::fs::write(&fixture.path, &bytes).unwrap();
    let (code, response) = fixture.run("project", &["--allow-development"], &fixture.observation());
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "artifact_mismatch");
}

#[test]
fn actual_cli_predicts_then_ranks_with_separate_candidate_policy() {
    let fixture = Fixture::new();
    let flags = &["--allow-development"];
    let (code, state) = fixture.run("project", flags, &fixture.observation());
    assert_eq!(code, 0);
    let action = json!({"id":"go","schema":"test.actions.v1","features":[0.25,1.0]});
    let (code, goal) = fixture.run("predict", flags, &json!({"state":state,"action":action}));
    assert_eq!(code, 0);
    assert_eq!(goal["values"], json!([1.5, -1.0]));
    let request = json!({"state":state,"goal":goal,"candidates":[action]});
    let (code, response) = fixture.run("rank", flags, &request);
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "invalid_arguments");
    let (code, ranking) = fixture.run(
        "rank",
        &["--allow-development", "--allowed-candidates", "go"],
        &request,
    );
    assert_eq!(code, 0);
    assert_eq!(ranking["candidates"][0]["distance_to_goal"], 0.0);
    assert_eq!(ranking["score_semantics"], "latent_rmse_uncalibrated");
}

#[test]
fn actual_cli_rejects_unknown_payload_fields() {
    let fixture = Fixture::new();
    let mut input = fixture.observation();
    input["allow_development"] = json!(true);
    let (code, response) = fixture.run("project", &["--allow-development"], &input);
    assert_eq!(code, 2);
    assert_eq!(response["error"]["code"], "invalid_request");
}
