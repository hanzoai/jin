//! Offline JSON runner. No HTTP client, provider credentials or action executor.
//! `--org` and `--project` are a trusted operator/host binding, not a login. A
//! service must derive these arguments from verified identity, never from stdin.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};

use hanzo_jin_core::{
    Error, Jin, LatentState, LoadPolicy, PredictRequest, ProjectRequest, RankRequest, Ranking,
    Result, Scope, MAX_BUNDLE_BYTES, MAX_EVIDENCE_BYTES,
};
use serde_json::{json, Value};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct KaiInput {
    ranking: Ranking,
    descriptions: BTreeMap<String, String>,
    context: String,
}

const MAX_INPUT_BYTES: u64 = 1024 * 1024;
const USAGE: &str = "jin project|predict|rank|enso|kai|zen|inspect --bundle PATH --bundle-sha256 SHA256 --org ORG --project PROJECT [--allow-development] [--approved-receipt-sha256 SHA256] [--allowed-candidates ID,ID]\nReads one JSON request from stdin; writes JSON to stdout. Offline only; predictions never execute actions.\nFor kai: {ranking,descriptions:{id:description},context:text}. For zen: a ranking JSON. For enso: a latent-state JSON.";

struct Args {
    command: String,
    values: BTreeMap<String, String>,
    allow_development: bool,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut command = None;
        let mut values = BTreeMap::new();
        let mut allow_development = false;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--allow-development" {
                if allow_development {
                    return Err(Error::new(
                        "invalid_arguments",
                        "duplicate development option",
                    ));
                }
                allow_development = true;
            } else if arg.starts_with("--") {
                if ![
                    "--bundle",
                    "--bundle-sha256",
                    "--org",
                    "--project",
                    "--approved-receipt-sha256",
                    "--allowed-candidates",
                ]
                .contains(&arg.as_str())
                {
                    return Err(Error::new(
                        "invalid_arguments",
                        format!("unknown option {arg}"),
                    ));
                }
                let value = args
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| {
                        Error::new("invalid_arguments", format!("missing value for {arg}"))
                    })?;
                if values.insert(arg, value).is_some() {
                    return Err(Error::new("invalid_arguments", "duplicate option"));
                }
            } else if command.replace(arg).is_some() {
                return Err(Error::new(
                    "invalid_arguments",
                    "expected exactly one command",
                ));
            }
        }
        let command = command.ok_or_else(|| Error::new("invalid_arguments", USAGE))?;
        if ![
            "project", "predict", "rank", "enso", "kai", "zen", "inspect",
        ]
        .contains(&command.as_str())
        {
            return Err(Error::new("invalid_arguments", USAGE));
        }
        Ok(Self {
            command,
            values,
            allow_development,
        })
    }

    fn required(&self, key: &str) -> Result<&str> {
        self.values
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| Error::new("invalid_arguments", format!("missing {key}")))
    }
}

fn run() -> Result<Value> {
    let args = Args::parse()?;
    let path = args.required("--bundle")?;
    let file = std::fs::File::open(path).map_err(|e| Error::new("io_error", e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(MAX_BUNDLE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| Error::new("io_error", e.to_string()))?;
    let policy = LoadPolicy {
        allow_development: args.allow_development,
        approved_qualification_receipt_sha256: args
            .values
            .get("--approved-receipt-sha256")
            .cloned(),
    };
    let model = Jin::from_bytes(&bytes, args.required("--bundle-sha256")?, &policy)?;
    let scope = Scope {
        org_id: args.required("--org")?.into(),
        project_id: args.required("--project")?.into(),
    };
    if args.command == "inspect" {
        return Ok(json!({
            "schema": model.bundle().schema,
            "model_id": model.bundle().model_id,
            "classification": model.bundle().classification,
            "data_policy": model.bundle().data_policy,
            "bundle_sha256": model.bundle_sha256(),
            "latent_dim": model.bundle().latent_dim,
            "action_dim": model.bundle().action_dim,
            "action_schema": model.bundle().action_schema,
            "feature_spaces": model.feature_spaces(),
        }));
    }
    let mut raw = Vec::new();
    io::stdin()
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| Error::new("io_error", e.to_string()))?;
    if raw.len() > MAX_INPUT_BYTES as usize {
        return Err(Error::new("resource_limit", "stdin exceeds byte limit"));
    }
    let invalid = |e: serde_json::Error| Error::new("invalid_request", e.to_string());
    match args.command.as_str() {
        "project" => {
            let request: ProjectRequest = serde_json::from_slice(&raw).map_err(invalid)?;
            Ok(json!(model.project(&request, &scope)?))
        }
        "predict" => {
            let request: PredictRequest = serde_json::from_slice(&raw).map_err(invalid)?;
            Ok(json!(model.predict(&request, &scope)?))
        }
        "rank" => {
            let allowed: BTreeSet<String> = args
                .required("--allowed-candidates")?
                .split(',')
                .map(str::to_string)
                .collect();
            let request: RankRequest = serde_json::from_slice(&raw).map_err(invalid)?;
            Ok(json!(model.rank_candidates(&request, &scope, &allowed)?))
        }
        "enso" => {
            let state: LatentState = serde_json::from_slice(&raw).map_err(invalid)?;
            Ok(json!(model.enso_advice(&state, &scope)?))
        }
        "kai" => {
            let request: KaiInput = serde_json::from_slice(&raw).map_err(invalid)?;
            model.kai_request(
                &request.ranking,
                &request.descriptions,
                &request.context,
                &scope,
            )
        }
        "zen" => {
            let ranking: Ranking = serde_json::from_slice(&raw).map_err(invalid)?;
            let evidence = model.zen_evidence(&ranking, &scope, MAX_EVIDENCE_BYTES)?;
            serde_json::from_str(&evidence).map_err(invalid)
        }
        _ => Err(Error::new("invalid_arguments", USAGE)),
    }
}

fn main() {
    if std::env::args().skip(1).any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return;
    }
    match run() {
        Ok(result) => println!("{result}"),
        Err(error) => {
            println!(
                "{}",
                json!({"error":{"code":error.code,"message":error.message}})
            );
            std::process::exit(2);
        }
    }
}
