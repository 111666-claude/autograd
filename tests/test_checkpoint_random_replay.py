"""Regression tests for replayable random state in ``autograd.checkpoint``.

A checkpointed function is evaluated once on the forward pass and again while
its VJP graph is built.  If the function uses the global NumPy/Python random
streams, both evaluations must see the same captured state so that the
checkpoint gradient agrees with the first forward's random record.  These
tests cover single, repeated and nested higher-order differentiation as well
as the RNG lifecycle (one forward of stream consumption on success, full
rollback after failure/cancellation, and locality of the replay state).
"""

import random as stdlib_random

import numpy as np
import pytest

import autograd.numpy as anp
from autograd import checkpoint, grad, hessian, jacobian, value_and_grad
from autograd.tracer import isbox

X = np.array([1.0, 2.0, 3.0, -0.5])


def simple_random_loss(x):
    r = anp.random.randn(*x.shape)
    return anp.sum((x * r) ** 2)


def recorded_simple_grad(x, r):
    return grad(lambda xx: np.sum((xx * r) ** 2))(x)


def numpy_state_key(state):
    version, key, pos, has_gauss, cached = state
    cached = cached if isinstance(cached, np.ndarray) else np.asarray(cached)
    return version, key.copy(), pos, has_gauss, cached.copy()


# ---------------------------------------------------------------------------
# Functional correctness and compatibility
# ---------------------------------------------------------------------------


def test_checkpoint_grad_matches_independent_forward_record():
    seed = 2026
    x = X.copy()
    record = np.random.RandomState(seed).randn(*x.shape)

    np.random.seed(seed)
    g_checkpoint = grad(checkpoint(simple_random_loss))(x)

    assert np.allclose(g_checkpoint, recorded_simple_grad(x, record), atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 42, 12345])
def test_checkpoint_grad_matches_plain_grad_single(seed):
    x = X.copy()
    np.random.seed(seed)
    g_checkpoint = grad(checkpoint(simple_random_loss))(x)
    np.random.seed(seed)
    g_plain = grad(simple_random_loss)(x)
    assert np.allclose(g_checkpoint, g_plain, atol=1e-12)


def test_checkpoint_value_and_grad_share_the_forward_record():
    seed = 7
    x = X.copy()
    np.random.seed(seed)
    value_cp, grad_cp = value_and_grad(checkpoint(simple_random_loss))(x)
    np.random.seed(seed)
    value_plain, grad_plain = value_and_grad(simple_random_loss)(x)

    record = np.random.RandomState(seed).randn(*x.shape)
    assert np.allclose(value_cp, value_plain)
    assert np.allclose(grad_cp, grad_plain, atol=1e-12)
    assert np.allclose(value_cp, np.sum((x * record) ** 2))
    assert np.allclose(grad_cp, recorded_simple_grad(x, record), atol=1e-12)


def test_repeated_grad_calls_replay_each_own_forward():
    seed = 2026
    x = X.copy()
    checkpointed = checkpoint(simple_random_loss)

    np.random.seed(seed)
    g_first = grad(checkpointed)(x)
    g_second = grad(checkpointed)(x)

    reference_rng = np.random.RandomState(seed)
    record_first = reference_rng.randn(*x.shape)
    record_second = reference_rng.randn(*x.shape)
    assert np.allclose(g_first, recorded_simple_grad(x, record_first), atol=1e-12)
    assert np.allclose(g_second, recorded_simple_grad(x, record_second), atol=1e-12)

    np.random.seed(seed)
    plain_first = grad(simple_random_loss)(x)
    plain_second = grad(simple_random_loss)(x)
    assert np.allclose(g_first, plain_first, atol=1e-12)
    assert np.allclose(g_second, plain_second, atol=1e-12)
    assert not np.allclose(g_first, g_second)


def test_nested_higher_order_grad_matches_plain():
    seed = 2026
    x = X.copy()
    checkpointed = checkpoint(simple_random_loss)

    np.random.seed(seed)
    nested_cp = grad(lambda xx: anp.sum(grad(checkpointed)(xx)))(x)
    np.random.seed(seed)
    nested_plain = grad(lambda xx: np.sum(grad(simple_random_loss)(xx)))(x)
    assert np.allclose(nested_cp, nested_plain, atol=1e-10)

    record = np.random.RandomState(seed).randn(*x.shape)
    recorded_grad_fn = grad(lambda xx: np.sum((xx * record) ** 2))
    finite_diff = np.zeros_like(x)
    eps = 1e-6
    for i in range(x.shape[0]):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        finite_diff[i] = (recorded_grad_fn(xp).sum() - recorded_grad_fn(xm).sum()) / (2 * eps)
    assert np.allclose(nested_cp, finite_diff, atol=1e-6)


def test_hessian_and_jacobian_with_randomness_match_plain():
    x = np.array([1.0, 2.0, 3.0])

    np.random.seed(11)
    hess_cp = hessian(checkpoint(simple_random_loss))(x)
    np.random.seed(11)
    hess_plain = hessian(simple_random_loss)(x)
    assert np.allclose(hess_cp, hess_plain, atol=1e-9)

    def vector_random_loss(xx):
        return xx * anp.random.randn(3) + 0.1 * anp.random.randn(3)

    np.random.seed(13)
    jac_cp = jacobian(checkpoint(vector_random_loss))(x)
    np.random.seed(13)
    jac_plain = jacobian(vector_random_loss)(x)
    assert np.allclose(jac_cp, jac_plain, atol=1e-9)


def test_combined_single_repeat_and_nested_under_one_order():
    seed = 438
    x = np.array([0.7, -1.3, 2.1])
    checkpointed = checkpoint(simple_random_loss)

    np.random.seed(seed)
    single = grad(checkpointed)(x)
    repeated = grad(checkpointed)(x)
    nested = grad(lambda xx: anp.sum(grad(checkpointed)(xx)))(x)

    np.random.seed(seed)
    ref_single = grad(simple_random_loss)(x)
    ref_repeated = grad(simple_random_loss)(x)
    ref_nested = grad(lambda xx: np.sum(grad(simple_random_loss)(xx)))(x)

    assert np.allclose(single, ref_single, atol=1e-12)
    assert np.allclose(repeated, ref_repeated, atol=1e-12)
    assert np.allclose(nested, ref_nested, atol=1e-10)


def test_multiple_random_calls_are_all_replayed():
    def multi_draw_loss(x):
        r1 = anp.random.randn(5)
        uniform = anp.random.uniform(size=5)
        r2 = anp.random.randn(5)
        return anp.sum(x * r1 + 0.5 * uniform * r2)

    x = np.arange(5.0)
    np.random.seed(99)
    g_cp = grad(checkpoint(multi_draw_loss))(x)
    np.random.seed(99)
    g_plain = grad(multi_draw_loss)(x)
    assert np.allclose(g_cp, g_plain, atol=1e-12)


def test_plain_random_function_keeps_original_behavior():
    seed = 5
    x = X.copy()
    np.random.seed(seed)
    g_plain = grad(simple_random_loss)(x)
    record = np.random.RandomState(seed).randn(*x.shape)
    assert np.allclose(g_plain, recorded_simple_grad(x, record), atol=1e-12)


def test_random_free_checkpoint_unchanged():
    def deterministic_loss(x):
        return anp.sum(anp.sin(x**2 + 1.0) * x)

    x = np.array([0.3, 1.1, -0.7])
    assert np.allclose(grad(checkpoint(deterministic_loss))(x), grad(deterministic_loss)(x), atol=1e-12)
    assert np.allclose(
        hessian(checkpoint(deterministic_loss))(x), hessian(deterministic_loss)(x), atol=1e-10
    )


def test_checkpoint_grad_with_nonzero_argnum():
    def two_arg_loss(a, b):
        r = anp.random.randn(*a.shape)
        return anp.sum((a * r + b) ** 2)

    a = np.array([1.0, 2.0])
    b = np.array([0.5, -0.5])
    np.random.seed(3)
    grad_a_cp = grad(checkpoint(two_arg_loss), argnum=0)(a, b)
    grad_b_cp = grad(checkpoint(two_arg_loss), argnum=1)(a, b)
    np.random.seed(3)
    grad_a_plain = grad(two_arg_loss, argnum=0)(a, b)
    grad_b_plain = grad(two_arg_loss, argnum=1)(a, b)
    assert np.allclose(grad_a_cp, grad_a_plain, atol=1e-12)
    assert np.allclose(grad_b_cp, grad_b_plain, atol=1e-12)


# ---------------------------------------------------------------------------
# RNG state lifecycle
# ---------------------------------------------------------------------------


def test_success_advances_caller_stream_by_one_forward():
    seed = 123
    x = X.copy()

    np.random.seed(seed)
    grad(checkpoint(simple_random_loss))(x)
    state_after_checkpoint = numpy_state_key(np.random.get_state())

    np.random.seed(seed)
    simple_random_loss(x)
    state_after_forward = numpy_state_key(np.random.get_state())

    assert state_after_checkpoint[0] == state_after_forward[0]
    assert np.array_equal(state_after_checkpoint[1], state_after_forward[1])
    assert state_after_checkpoint[2] == state_after_forward[2]
    assert state_after_checkpoint[3] == state_after_forward[3]
    assert np.array_equal(state_after_checkpoint[4], state_after_forward[4])


def test_replay_is_local_and_keeps_ordinary_call_order():
    seed = 0
    x = X.copy()

    np.random.seed(seed)
    before = np.random.randn(4)
    g_checkpoint = grad(checkpoint(simple_random_loss))(x)
    after = np.random.randn(4)

    np.random.seed(seed)
    ref_before = np.random.randn(4)
    simple_random_loss(x)
    ref_after = np.random.randn(4)

    assert np.allclose(before, ref_before)
    assert np.allclose(after, ref_after)

    reference_rng = np.random.RandomState(seed)
    reference_rng.randn(4)  # the ordinary `before` draw
    record = reference_rng.randn(*x.shape)  # the checkpoint's own forward slot
    assert np.allclose(g_checkpoint, recorded_simple_grad(x, record), atol=1e-12)


def test_failing_forward_rolls_back_sequence_and_recovery_matches():
    seed = 55
    x = X.copy()
    expected_next = np.random.RandomState(seed).randn(len(x))

    def failing_loss(x):
        _ = anp.random.randn(*x.shape)
        raise RuntimeError("boom-forward")

    np.random.seed(seed)
    entry = numpy_state_key(np.random.get_state())
    with pytest.raises(RuntimeError, match="boom-forward"):
        grad(checkpoint(failing_loss))(x)
    after = numpy_state_key(np.random.get_state())
    assert after[2] == entry[2]
    assert np.array_equal(after[1], entry[1])
    assert np.array_equal(after[4], entry[4])

    assert np.allclose(np.random.randn(len(x)), expected_next)

    np.random.seed(seed)
    g_recovered = grad(checkpoint(simple_random_loss))(x)
    record = np.random.RandomState(seed).randn(*x.shape)
    assert np.allclose(g_recovered, recorded_simple_grad(x, record), atol=1e-12)


def test_failing_recompute_rolls_back_and_retry_replays():
    seed = 31
    x = X.copy()

    def recompute_failing_loss(x):
        r = anp.random.randn(*x.shape)
        if isbox(x):  # only the traced recomputation receives a Box
            raise RuntimeError("boom-recompute")
        return anp.sum((x * r) ** 2)

    np.random.seed(seed)
    entry = numpy_state_key(np.random.get_state())
    with pytest.raises(RuntimeError, match="boom-recompute"):
        grad(checkpoint(recompute_failing_loss))(x)
    after = numpy_state_key(np.random.get_state())
    assert after[2] == entry[2]
    assert np.array_equal(after[1], entry[1])

    np.random.seed(seed)
    g_retry = grad(checkpoint(simple_random_loss))(x)
    np.random.seed(seed)
    g_reference = grad(simple_random_loss)(x)
    assert np.allclose(g_retry, g_reference, atol=1e-12)


def test_transient_failure_then_retry_resumes_from_checkpoint_state():
    seed = 2026
    x = X.copy()
    gate = {"failed": False}

    def flaky_loss(x):
        r = anp.random.randn(*x.shape)
        if not gate["failed"]:
            gate["failed"] = True
            raise RuntimeError("transient")
        return anp.sum((x * r) ** 2)

    checkpointed = checkpoint(flaky_loss)
    np.random.seed(seed)
    with pytest.raises(RuntimeError, match="transient"):
        grad(checkpointed)(x)

    g_retry = grad(checkpointed)(x)
    record = np.random.RandomState(seed).randn(*x.shape)
    assert np.allclose(g_retry, recorded_simple_grad(x, record), atol=1e-12)


class _Cancellation(BaseException):
    pass


def test_cancellation_rolls_back_global_sequence():
    seed = 9
    x = X.copy()

    def cancelling_loss(x):
        _ = anp.random.randn(*x.shape)
        raise _Cancellation()

    np.random.seed(seed)
    entry = numpy_state_key(np.random.get_state())
    with pytest.raises(_Cancellation):
        grad(checkpoint(cancelling_loss))(x)
    after = numpy_state_key(np.random.get_state())
    assert after[2] == entry[2]
    assert np.array_equal(after[1], entry[1])


def test_stdlib_random_stream_is_replayed_and_rolled_back():
    numpy_seed, stdlib_seed = 3, 5
    x = X.copy()

    def mixed_loss(x):
        r = anp.random.randn(*x.shape)
        return anp.sum((x * r) ** 2) + stdlib_random.random()

    np.random.seed(numpy_seed)
    stdlib_random.seed(stdlib_seed)
    g_checkpoint = grad(checkpoint(mixed_loss))(x)
    np.random.seed(numpy_seed)
    stdlib_random.seed(stdlib_seed)
    g_plain = grad(mixed_loss)(x)
    assert np.allclose(g_checkpoint, g_plain, atol=1e-12)

    def failing_mixed_loss(x):
        _ = anp.random.randn(*x.shape)
        _ = stdlib_random.random()
        raise _Cancellation()

    np.random.seed(numpy_seed)
    stdlib_random.seed(stdlib_seed)
    numpy_entry = numpy_state_key(np.random.get_state())
    stdlib_entry = stdlib_random.getstate()
    with pytest.raises(_Cancellation):
        grad(checkpoint(failing_mixed_loss))(x)
    assert numpy_state_key(np.random.get_state())[2] == numpy_entry[2]
    assert stdlib_random.getstate() == stdlib_entry


def test_nested_failure_rolls_back_sequence():
    seed = 777
    x = X.copy()

    def nested_failing_loss(x):
        r = anp.random.randn(*x.shape)
        if isbox(x):
            raise RuntimeError("nested-boom")
        return anp.sum((x * r) ** 2)

    np.random.seed(seed)
    entry = numpy_state_key(np.random.get_state())
    with pytest.raises(RuntimeError):
        grad(lambda xx: anp.sum(grad(checkpoint(nested_failing_loss))(xx)))(x)
    after = numpy_state_key(np.random.get_state())
    assert after[2] == entry[2]
    assert np.array_equal(after[1], entry[1])
