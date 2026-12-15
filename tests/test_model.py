import numpy as np
import pytest
import torch

from hanzo_jin.model import FeatureJEPA


def test_residual_dynamics_starts_as_persistence_and_uses_actions():
    model = FeatureJEPA({"text": 3, "image": 4}, latent_dim=2, action_dim=1)
    state = torch.tensor([[1.0, 2.0]])
    assert torch.equal(model.predict(state, torch.tensor([[3.0]])), state)
    with torch.no_grad():
        model.action_delta.weight.copy_(torch.tensor([[2.0], [-1.0]]))
    assert torch.equal(model.predict(state, torch.tensor([[3.0]])), torch.tensor([[7.0, -1.0]]))
    assert torch.equal(model.predict(state, torch.tensor([[0.0]])), state)


def test_exported_row_major_operators_match_independent_numpy_execution():
    model = FeatureJEPA({"text": 3, "image": 4}, latent_dim=2, action_dim=1)
    with torch.no_grad():
        model.state_delta.weight.copy_(torch.tensor([[0.5, -0.1], [0.25, 0.4]]))
        model.state_delta.bias.copy_(torch.tensor([0.2, -0.3]))
        model.action_delta.weight.copy_(torch.tensor([[0.4], [-0.2]]))
    exported = model.export_tensors()
    values = np.array([0.1, 0.5, -0.2], dtype=np.float32)
    projection = exported["projections"]["text"]
    weight = np.array(projection["weight"]["data"], dtype=np.float32).reshape(2, 3)
    expected = weight @ values + np.array(projection["bias"], dtype=np.float32)
    actual = model.project("text", torch.tensor(values).unsqueeze(0))
    np.testing.assert_allclose(actual.detach().numpy()[0], expected, atol=1e-6)
    dynamics = exported["dynamics"]
    state_weight = np.array(dynamics["state_weight"]["data"], dtype=np.float32).reshape(2, 2)
    action_weight = np.array(dynamics["action_weight"]["data"], dtype=np.float32).reshape(2, 1)
    expected_next = expected + state_weight @ expected + action_weight @ np.array([0.7], dtype=np.float32) + dynamics["bias"]
    predicted = model.predict(actual, torch.tensor([[0.7]]))
    np.testing.assert_allclose(predicted.detach().numpy()[0], expected_next, atol=1e-6)


def test_model_rejects_nonfinite_mismatched_or_unknown_features():
    model = FeatureJEPA({"text": 3, "image": 4}, latent_dim=2, action_dim=1)
    for name, values in (("unknown", torch.zeros(1, 3)), ("text", torch.zeros(1, 4)),
                         ("text", torch.tensor([[float("nan"), 0.0, 0.0]])),
                         ("text", torch.zeros(1, 3, dtype=torch.float64))):
        with pytest.raises(ValueError):
            model.project(name, values)
    with pytest.raises(ValueError):
        model.predict(torch.zeros(2, 2), torch.zeros(1, 1))
    with torch.no_grad():
        model.projections["text"].weight[0, 0] = float("inf")
    with pytest.raises(ValueError):
        model.export_tensors()


def test_initialization_is_reproducible_without_changing_callers_rng():
    state = torch.random.get_rng_state().clone()
    a = FeatureJEPA({"text": 3, "image": 4}, latent_dim=2, action_dim=1, seed=42)
    b = FeatureJEPA({"text": 3, "image": 4}, latent_dim=2, action_dim=1, seed=42)
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(torch.equal(left, right) for left, right in zip(a.parameters(), b.parameters()))


@pytest.mark.parametrize("dimensions", [{}, {"text.dot": 3}, {"text": 0}, {"text": True}])
def test_invalid_model_dimensions_fail_early(dimensions):
    with pytest.raises(ValueError):
        FeatureJEPA(dimensions)
