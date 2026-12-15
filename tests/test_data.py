import copy
import json

import pytest

from hanzo_jin.data import content_digest, dataset_data_policy, dataset_digest, grouped_split, load_dataset, validate_dataset, validate_split


def fixture_dataset():
    space = {"encoder_sha256": content_digest("encoder"), "preprocessing_sha256": content_digest("preprocessing"), "feature_schema": "fixture.v1", "dimension": 2}
    return {
        "schema": "hanzo.jin.dataset.v1", "classification": "synthetic", "action_schema": "fixture.actions.v1",
        "feature_spaces": {"text": space, "image": {**space, "encoder_sha256": content_digest("image")}},
        "episodes": [
            {"episode_id": f"e-{i}", "provenance_group": f"g-{i // 2}", "scope": {"org_id": "fixture", "project_id": "pilot"},
             "source_sha256": content_digest(["source", i // 2]), "state_sha256": content_digest(["state", i]),
             "views": {"text": [float(i), 1.0], "image": [1.0, float(i)]},
             "transition": {"action": [1.0], "next_state_sha256": content_digest(["future-state", i]),
                            "next_views": {"text": [float(i + 1), 1.0], "image": [1.0, float(i + 1)]}}}
            for i in range(12)
        ],
    }


def test_grouped_split_keeps_all_views_and_lineages_together():
    data = fixture_dataset()
    split = grouped_split(data)
    assert split == grouped_split(data)
    assert sum(map(len, split.values())) == 12
    for indices in split.values():
        for i in indices:
            assert (i ^ 1) in indices
    original = copy.deepcopy(data)
    grouped_split(data, seed=92)
    assert data == original


def test_duplicate_content_cannot_get_an_independent_group():
    data = fixture_dataset()
    data["episodes"][2]["source_sha256"] = data["episodes"][0]["source_sha256"]
    with pytest.raises(ValueError, match="crosses provenance"):
        validate_dataset(data)


def test_duplicates_cannot_hide_behind_another_tenant():
    data = fixture_dataset()
    data["episodes"][2]["scope"]["org_id"] = "other"
    data["episodes"][2]["state_sha256"] = data["episodes"][0]["state_sha256"]
    with pytest.raises(ValueError, match="crosses provenance"):
        validate_dataset(data)


@pytest.mark.parametrize("direction", ["future-first", "current-first"])
def test_future_target_cannot_leak_into_another_splits_current_state(direction):
    data = fixture_dataset()
    if direction == "future-first":
        data["episodes"][2]["state_sha256"] = data["episodes"][0]["transition"]["next_state_sha256"]
    else:
        data["episodes"][2]["transition"]["next_state_sha256"] = data["episodes"][0]["state_sha256"]
    with pytest.raises(ValueError, match="crosses provenance"):
        validate_dataset(data)


def test_private_artifact_policy_is_pinned_to_the_dataset_scope():
    data = fixture_dataset()
    assert dataset_data_policy(data) == {"classification": "synthetic", "scope": None}
    data["classification"] = "private"
    policy = dataset_data_policy(data)
    assert policy == {"classification": "private", "scope": {"org_id": "fixture", "project_id": "pilot"}}
    policy["scope"]["project_id"] = "mutated"
    assert data["episodes"][0]["scope"]["project_id"] == "pilot"


def test_private_corpus_does_not_implicitly_combine_projects():
    data = fixture_dataset()
    data["classification"] = "private"
    data["episodes"][2]["scope"]["project_id"] = "other"
    with pytest.raises(ValueError, match="one authorized project"):
        validate_dataset(data)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "1", 10**500])
def test_invalid_feature_values_rejected(value):
    data = fixture_dataset()
    data["episodes"][0]["views"]["text"][0] = value
    with pytest.raises(ValueError):
        validate_dataset(data)


@pytest.mark.parametrize("value", ["0" * 64, "a" * 63, "sha256:" + "a" * 64, "A" * 64])
def test_bad_encoder_fingerprints_rejected(value):
    data = fixture_dataset()
    data["feature_spaces"]["text"]["encoder_sha256"] = value
    with pytest.raises(ValueError, match="digest"):
        validate_dataset(data)


def test_changed_data_changes_digest():
    data = fixture_dataset()
    first = dataset_digest(data)
    data["episodes"][0]["transition"]["action"] = [2.0]
    assert first != dataset_digest(data)


def test_manual_split_cannot_leak_groups_or_drop_examples():
    data = fixture_dataset()
    split = grouped_split(data)
    moved = split["train"].pop()
    split["test"].append(moved)
    with pytest.raises(ValueError, match="crosses splits"):
        validate_split(data, split)
    split = grouped_split(data)
    split["train"].pop()
    with pytest.raises(ValueError, match="cover"):
        validate_split(data, split)


def test_json_reader_rejects_duplicate_keys_and_non_json_numbers(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('{"schema":"first","schema":"second"}')
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)
    path.write_text('{"schema":NaN}')
    with pytest.raises(ValueError, match="numeric"):
        load_dataset(path)
    path.write_text(json.dumps(fixture_dataset()))
    assert dataset_digest(load_dataset(path)) == dataset_digest(fixture_dataset())

