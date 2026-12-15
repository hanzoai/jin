import copy
import hashlib
import json

import pytest

from hanzo_jin.artifact import write_bundle
from hanzo_jin.data import content_digest


class TinyHead:
    def __init__(self):
        matrix = {"rows": 2, "cols": 2, "data": [1.0, 0.0, 0.0, 1.0]}
        self.tensors = {"latent_dim": 2, "action_dim": 1,
                        "projections": {name: {"weight": copy.deepcopy(matrix), "bias": [0.0, 0.0]} for name in ("text", "image")},
                        "dynamics": {"state_weight": matrix, "action_weight": {"rows": 2, "cols": 1, "data": [0.0, 1.0]}, "bias": [0.0, 0.0]}}

    def export_tensors(self):
        return copy.deepcopy(self.tensors)


def kwargs():
    dataset, split = content_digest("fixture dataset"), content_digest("fixture split")
    return {"model": TinyHead(), "feature_spaces": {name: {"dimension": 2, "feature_schema": "fixture.v1",
            "encoder_sha256": content_digest(name), "preprocessing_sha256": content_digest("preprocessing")} for name in ("text", "image")},
            "action_schema": "fixture.action.v1", "data_policy": {"classification": "synthetic", "scope": None},
            "dataset_sha256": dataset, "split_sha256": split,
            "training_receipt": {"data_classification": "synthetic", "dataset_sha256": dataset, "split_sha256": split,
                                 "optimizer_steps": 0, "fixture": True}}


def test_exact_bytes_receipt_binding_and_development_classification(tmp_path):
    result = write_bundle(tmp_path, **kwargs())
    bundle = json.loads((tmp_path / "bundle.json").read_text())
    assert hashlib.sha256((tmp_path / "bundle.json").read_bytes()).hexdigest() == result["bundle_sha256"]
    assert hashlib.sha256((tmp_path / "training_receipt.json").read_bytes()).hexdigest() == bundle["provenance"]["training_receipt_sha256"]
    assert bundle["classification"] == "development" and bundle["qualification"] is None
    assert bundle["data_policy"] == {"classification": "synthetic", "scope": None}


def test_private_training_scope_survives_export(tmp_path):
    args = kwargs()
    args["data_policy"] = {"classification": "private", "scope": {"org_id": "one", "project_id": "two"}}
    args["training_receipt"]["data_classification"] = "private"
    write_bundle(tmp_path, **args)
    assert json.loads((tmp_path / "bundle.json").read_text())["data_policy"] == args["data_policy"]


@pytest.mark.parametrize("mutation", ["nonfinite", "shape", "scope", "receipt", "classification"])
def test_invalid_exports_fail_before_any_artifact_is_written(tmp_path, mutation):
    args = kwargs()
    if mutation == "nonfinite":
        args["model"].tensors["dynamics"]["bias"][0] = float("nan")
    elif mutation == "shape":
        args["model"].tensors["projections"]["text"]["weight"]["rows"] = 4
    elif mutation == "scope":
        args["data_policy"] = {"classification": "private", "scope": None}
    elif mutation == "receipt":
        args["training_receipt"]["dataset_sha256"] = content_digest("wrong dataset")
    else:
        args["training_receipt"]["data_classification"] = "public"
    with pytest.raises(ValueError):
        write_bundle(tmp_path, **args)
    assert not list(tmp_path.iterdir())
