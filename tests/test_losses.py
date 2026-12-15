import pytest
import torch

from hanzo_jin.losses import SlicedGaussianRegularizer, paired_view_loss, variance_covariance_regularizer


def test_covariance_regularizer_excludes_diagonal_and_detects_duplicate_axes():
    independent = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    assert float(variance_covariance_regularizer(independent)) == 0.0
    duplicate = independent[:, :1].repeat(1, 2)
    assert float(variance_covariance_regularizer(duplicate)) > 0.1
    assert float(variance_covariance_regularizer(torch.zeros_like(independent))) > 0.9


def test_sliced_gaussian_penalty_distinguishes_collapse_and_shift_and_has_gradients():
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(2048, 4, generator=generator, requires_grad=True)
    regularizer = SlicedGaussianRegularizer(4, num_projections=16, seed=19)
    normal = regularizer(features)
    collapsed = regularizer(torch.zeros_like(features))
    shifted = regularizer(features + 3.0)
    assert normal < collapsed
    assert normal < shifted
    normal.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert float(features.grad.abs().sum()) > 0.0


def test_sliced_gaussian_directions_are_seeded_and_do_not_mutate_global_rng():
    state = torch.random.get_rng_state().clone()
    a = SlicedGaussianRegularizer(4, seed=8)
    b = SlicedGaussianRegularizer(4, seed=8)
    assert torch.equal(a.directions, b.directions)
    assert torch.equal(state, torch.random.get_rng_state())


def test_paired_loss_requires_matched_finite_multiview_batches():
    values = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    assert float(paired_view_loss({"text": values, "image": values})) == 0.0
    assert float(paired_view_loss({"text": values, "image": values + 2})) == 4.0
    for views in ({"text": values}, {"text": values, "image": values[:2]},
                  {"text": values, "image": torch.full_like(values, float("nan"))}):
        with pytest.raises(ValueError):
            paired_view_loss(views)


@pytest.mark.parametrize("values", [torch.zeros(1, 2), torch.ones(3, 2, dtype=torch.int64), torch.tensor([[0.0], [float("inf")]])])
def test_regularizers_reject_invalid_batches(values):
    with pytest.raises(ValueError):
        variance_covariance_regularizer(values)
    with pytest.raises(ValueError):
        SlicedGaussianRegularizer(2)(values)
