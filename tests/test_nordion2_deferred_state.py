import copy

import torch

from dion import NorDion2


def _identity_newton_schulz(x, epsilon=None):
    return x


def _optimizer(param, **kwargs):
    return NorDion2(
        [param],
        fraction=0.5,
        newton_schulz_func=_identity_newton_schulz,
        adjust_lr=None,
        **kwargs,
    )


def test_deferred_state_initialization_matches_eager_updates():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    initial = torch.randn(8, 8)
    expected_param = torch.nn.Parameter(initial.clone())
    actual_param = torch.nn.Parameter(initial.clone())
    expected = _optimizer(expected_param)
    actual = _optimizer(actual_param, defer_state_initialization=True)
    assert expected.state
    assert not actual.state

    expected_grad = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64
    expected_param.grad = expected_grad.clone()
    expected.step()
    before_closure = []

    def set_gradient():
        before_closure.append(len(actual.state))
        actual_param.grad = expected_grad.clone()

    actual.step(set_gradient)
    assert before_closure == [0]
    torch.testing.assert_close(actual_param, expected_param, rtol=0, atol=0)
    assert set(actual.state[actual_param]) == set(expected.state[expected_param])
    for name in ("momentum", "variance_neuron"):
        torch.testing.assert_close(
            actual.state[actual_param][name],
            expected.state[expected_param][name],
            rtol=0,
            atol=0,
        )

    # A valid checkpoint restores the current model as well as optimizer state.
    restored_param = torch.nn.Parameter(actual_param.detach().clone())
    restored = _optimizer(restored_param, defer_state_initialization=True)
    restored.load_state_dict(copy.deepcopy(actual.state_dict()))
    for name in ("momentum", "variance_neuron"):
        torch.testing.assert_close(
            restored.state[restored_param][name],
            actual.state[actual_param][name],
            rtol=0,
            atol=0,
        )

    next_grad = torch.full_like(initial, 0.125)
    expected_param.grad = next_grad.clone()
    actual_param.grad = next_grad.clone()
    restored_param.grad = next_grad.clone()
    expected.step()
    actual.step()
    restored.step()
    torch.testing.assert_close(restored_param, actual_param, rtol=0, atol=0)
    torch.testing.assert_close(actual_param, expected_param, rtol=0, atol=0)
