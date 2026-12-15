import json

import pytest
import torch

from hanzo_jin.data import grouped_split
from hanzo_jin.model import FeatureJEPA
from hanzo_jin.smoke import run_smoke, synthetic_dataset
from hanzo_jin.train import TrainConfig, evaluate, make_batch, train, train_dataset


def test_synthetic_views_and_transitions_have_disjoint_provenance_splits():
    dataset = synthetic_dataset(seed=8, episodes=96)
    split = grouped_split(dataset, seed=31)
    groups = {name: {dataset["episodes"][index]["provenance_group"] for index in indices} for name, indices in split.items()}
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["train"].isdisjoint(groups["development"])
    assert groups["test"].isdisjoint(groups["development"])
    assert synthetic_dataset(seed=8, episodes=96) == dataset
    row = dataset["episodes"][0]
    assert row["views"] != row["transition"]["next_views"]
    assert dataset["classification"] == "synthetic"


def test_training_changes_only_small_heads_and_never_backprops_to_features():
    dataset = synthetic_dataset(episodes=96)
    split = grouped_split(dataset)
    batch = make_batch(dataset, split["train"])
    for value in batch.views.values():
        value.requires_grad_(True)
    model = FeatureJEPA({"text": 12, "image": 10}, latent_dim=8, action_dim=3)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    result = train(model, batch, TrainConfig(steps=4, batch_size=16))
    assert result["optimizer_steps"] == 4
    assert result["foundation_model_optimizer_steps"] == 0
    assert result["reinforcement_learning"] is False
    assert result["trainable_parameters"] == 288
    assert any(not torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
    assert all(value.grad is None for value in batch.views.values())


def test_small_training_run_improves_heldout_alignment_and_action_prediction():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dataset = synthetic_dataset(seed=17, episodes=256)
        split = grouped_split(dataset)
        model = FeatureJEPA({"text": 12, "image": 10}, latent_dim=8, action_dim=3)
        heldout = make_batch(dataset, split["test"])
        before = evaluate(model, heldout)
        train(model, make_batch(dataset, split["train"]), TrainConfig(steps=200))
        after = evaluate(model, heldout)
        assert after["same_state_mse"] < before["same_state_mse"]
        assert after["cross_view_recall_at_1"] > before["cross_view_recall_at_1"]
        assert after["dynamics_mse_over_persistence"] < 0.75
        assert after["dynamics_mse"] < after["zero_action_dynamics_mse"]
        assert after["dynamics_mse"] < after["shuffled_action_dynamics_mse"]
        assert after["latent_std_min"] > 0.1
        assert after["effective_rank"] > 2
        assert after["cross_view_recall_at_1_modality_pair"] == ["image", "text"]
        assert "not comparable across checkpoints" in after["metric_space"]
    finally:
        torch.set_num_threads(original_threads)


def test_collapse_diagnostics_reject_distinct_constant_modalities():
    dataset = synthetic_dataset(episodes=48)
    model = FeatureJEPA({"text": 12, "image": 10}, latent_dim=8, action_dim=3)
    with torch.no_grad():
        for index, projection in enumerate(model.projections.values()):
            projection.weight.zero_()
            projection.bias.fill_(2.0 if index == 0 else -2.0)
    result = evaluate(model, make_batch(dataset, list(range(12))))
    # Pooling before centering would create apparent variance from the offsets.
    assert result["latent_std_min"] == 0
    assert result["latent_std_mean"] == 0
    assert result["effective_rank"] == 0
    assert all(value["latent_std_mean"] == 0 and value["effective_rank"] == 0
               for value in result["per_modality"].values())


def test_smoke_exports_real_development_weights_and_never_overwrites_receipts(tmp_path):
    destination = tmp_path / "smoke"
    result = run_smoke(destination, steps=4, episodes=48)
    bundle = json.loads((destination / "bundle.json").read_text())
    receipt = json.loads((destination / "training_receipt.json").read_text())
    assert bundle["classification"] == "development"
    assert bundle["qualification"] is None
    assert bundle["data_policy"] == {"classification": "synthetic", "scope": None}
    assert receipt["optimization"]["optimizer_steps"] == 4
    assert result["evaluation"]["qualification"] == "not_qualified"
    assert all(value == 0 for value in result["evaluation"]["group_overlap"].values())
    assert (destination / "parity_case.json").is_file()
    with pytest.raises(ValueError, match="new or empty"):
        run_smoke(destination, steps=4, episodes=48)


def test_generic_dataset_training_preserves_private_scope_and_omits_raw_rows(tmp_path):
    dataset = synthetic_dataset(episodes=48)
    dataset["classification"] = "private"
    for episode in dataset["episodes"]:
        episode["scope"] = {"org_id": "test-org", "project_id": "test-project"}
    source = tmp_path / "private-features.json"
    source.write_text(json.dumps(dataset))
    destination = tmp_path / "private-run"
    result = train_dataset(source, destination, latent_dim=8, config=TrainConfig(steps=3))
    bundle = json.loads((destination / "bundle.json").read_text())
    assert bundle["classification"] == "development"
    assert bundle["data_policy"] == {"classification": "private", "scope": {"org_id": "test-org", "project_id": "test-project"}}
    assert result["optimizer_steps"] == 3
    assert result["evaluation"]["qualification"] == "not_qualified"
    assert not (destination / "dataset.json").exists()
    assert destination.stat().st_mode & 0o777 == 0o700
    assert (destination / "evaluation_receipt.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="new or empty"):
        train_dataset(source, destination, config=TrainConfig(steps=3))


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"batch_size": 1}, {"learning_rate": float("nan")},
                                    {"regularizer": "invented"}, {"regularizer_weight": 0},
                                    {"agreement_weight": 0, "dynamics_weight": 0}])
def test_invalid_training_recipes_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


def test_batch_indices_must_be_unique_valid_episodes():
    dataset = synthetic_dataset(episodes=48)
    for indices in ([0, 0], [0], [0, 500], [True, 1]):
        with pytest.raises(ValueError):
            make_batch(dataset, indices)
