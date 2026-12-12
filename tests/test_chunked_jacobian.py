"""Acceptance tests for the chunked, cancellable Jacobian.

These tests encode the delivery gates:

* the chunked Jacobian is elementwise identical to the one-shot
  `jacobian` reference and to an independent finite-difference reference;
* chunk boundaries and block permutations never change the matrix or the
  canonical per-row computation order;
* cancellation keeps only verified rows, resume never recomputes a row,
  and completed chunks are drained exactly once;
* on the fixed dense sample the chunk machinery's auxiliary working memory
  stays within 8 KiB;
* the legacy `jacobian(fun)(x)` entry keeps working.
"""

import threading
import time

import numpy as np
import pytest

import autograd.numpy as anp
from autograd import (
    JACOBIAN_CHUNK_SIZE,
    CancellationToken,
    ChunkedJacobian,
    JacobianCancelled,
    chunked_jacobian,
    grad,
    jacobian,
)

# Fixed fixtures: CPU, fixed dimensions and seed so the gates are reproducible.
SEED = 42
DENSE_N = 256
MEMORY_LIMIT_BYTES = 8 * 1024


def _dense_sample(n=DENSE_N, seed=SEED):
    rng = np.random.RandomState(seed)
    A = rng.randn(n, n)
    b = rng.randn(n)
    x = rng.randn(n)

    def fun(z):
        return anp.tanh(A @ z) + anp.sin(z) * b

    return fun, x, A, b


def _small_sample():
    rng = np.random.RandomState(7)
    n = 11
    A = rng.randn(n, n)
    x = rng.randn(n)

    def fun(z):
        return anp.sin(A @ z) + anp.cos(z)

    return fun, x, A


class _CountingToken:
    """Token that reports cancelled once `.cancelled` has been read more
    than `limit` times (deterministic mid-run cancellation)."""

    def __init__(self, limit):
        self._reads = 0
        self._limit = limit
        self._flag = False

    def cancel(self):
        self._flag = True

    @property
    def cancelled(self):
        self._reads += 1
        if self._reads > self._limit:
            self._flag = True
        return self._flag


# ---------------------------------------------------------------------------
# Gate 1: functional correctness and compatibility
# ---------------------------------------------------------------------------


def test_chunked_matches_full_reference_on_fixed_dense_sample():
    fun, x, _, _ = _dense_sample()
    reference = jacobian(fun)(x)
    result = chunked_jacobian(fun)(x)  # default fixed chunk size
    assert result.shape == reference.shape == (DENSE_N, DENSE_N)
    # Exact elementwise identity, not merely approximate agreement.
    assert np.array_equal(result, reference)
    assert JACOBIAN_CHUNK_SIZE == 4


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 257])
def test_every_chunk_boundary_is_bitwise_identical(chunk_size):
    fun, x, _, _ = _dense_sample(n=64, seed=123)
    reference = jacobian(fun)(x)
    result = chunked_jacobian(fun, chunk_size=chunk_size)(x)
    assert np.array_equal(result, reference)


def test_chunk_size_changes_do_not_change_row_computation_order():
    fun, x, _ = _small_sample()
    reference = jacobian(fun)(x)
    for chunk_size in (1, 2, 3, 5, 11):
        state = ChunkedJacobian(fun, x, chunk_size=chunk_size)
        requested = []
        original_basis = state._basis_vector

        def spy(row_index, _orig=original_basis, _log=requested):
            _log.append(row_index)
            return _orig(row_index)

        state._basis_vector = spy
        result = state.run()
        # Default canonical block order always walks rows 0..n_rows-1,
        # independent of where chunk boundaries fall.
        assert requested == list(range(state.n_rows))
        assert np.array_equal(result, reference)


def test_block_permutation_does_not_affect_matrix():
    fun, x, _ = _small_sample()
    reference = jacobian(fun)(x)
    rng = np.random.RandomState(2024)
    for chunk_size in (2, 3, 5):
        state = ChunkedJacobian(fun, x, chunk_size=chunk_size)
        order = list(range(state.n_chunks))
        rng.shuffle(order)
        result = state.run(block_order=order)
        assert np.array_equal(result, reference)
        assert state.is_complete


def test_chunked_matches_independent_numerical_reference():
    rng = np.random.RandomState(2024)
    m = k = 5
    W = rng.randn(m, k)
    c = rng.randn(m)
    x0 = rng.randn(k)

    def fun(z):
        return anp.tanh(W @ z) + c * anp.sin(z)

    got = chunked_jacobian(fun)(x0)
    reference_autograd = jacobian(fun)(x0)
    assert np.array_equal(got, reference_autograd)

    eps = 1e-7
    numerical = np.empty((m, k))
    for j in range(k):
        xp = x0.copy()
        xp[j] += eps
        xm = x0.copy()
        xm[j] -= eps
        numerical[:, j] = (fun(xp) - fun(xm)) / (2.0 * eps)
    assert np.max(np.abs(got - numerical)) < 1e-6


def test_multidimensional_and_scalar_inputs():
    xm = np.linspace(-1.0, 1.0, 6)

    def fun_md(x):
        return anp.stack([anp.sin(x).reshape(2, 3), anp.cos(x).reshape(2, 3)], axis=0)

    ref_md = jacobian(fun_md)(xm)
    got_md = chunked_jacobian(fun_md, chunk_size=2)(xm)
    assert got_md.shape == ref_md.shape == (2, 2, 3, 6)
    assert np.array_equal(got_md, ref_md)

    def fun_scalar(t):
        return anp.array([t, t**2, anp.sin(3.0 * t)])

    t = 0.7
    ref_s = jacobian(fun_scalar)(t)
    got_s = chunked_jacobian(fun_scalar, chunk_size=2)(t)
    assert got_s.shape == ref_s.shape == (3,)
    assert np.array_equal(got_s, ref_s)


def test_direct_and_curried_calling_conventions():
    fun, x, _, _ = _dense_sample(n=16, seed=99)
    reference = jacobian(fun)(x)
    assert np.array_equal(chunked_jacobian(fun)(x), reference)
    assert np.array_equal(chunked_jacobian(fun, x), reference)
    assert np.array_equal(chunked_jacobian(fun, x, chunk_size=3), reference)
    assert np.array_equal(
        chunked_jacobian(fun, chunk_size=2, token=CancellationToken())(x),
        reference,
    )


def test_argnum_convention_still_supported():
    rng = np.random.RandomState(3)
    n = 6
    A = rng.randn(n, n)
    x = rng.randn(n)
    a = 1.5
    b = 0.25

    def f(z):
        return anp.tanh(A @ z)

    def g(a_arg, z, b_arg):
        return anp.sin(a_arg) * f(z) + b_arg * z

    reference = jacobian(lambda z: g(a, z, b))(x)
    assert np.array_equal(chunked_jacobian(g, 1)(a, x, b), reference)
    assert np.array_equal(chunked_jacobian(g, argnum=1)(a, x, b), reference)


def test_public_aliases_and_exports():
    import autograd

    assert autograd.chunked_jacobian is chunked_jacobian
    assert autograd.jacobian_chunked is chunked_jacobian
    assert autograd.chunk_jacobian is chunked_jacobian
    assert autograd.CancelToken is CancellationToken
    assert autograd.ChunkedJacobianRunner is ChunkedJacobian
    assert autograd.ChunkedJacobianCancelled is JacobianCancelled
    assert autograd.JACOBIAN_BLOCK_SIZE == JACOBIAN_CHUNK_SIZE == 4


def test_legacy_jacobian_entry_unchanged():
    # The low-dimensional full entry must keep its original behavior.
    fun = lambda x: anp.array([x, x**2, x**3])
    value = 0.7
    expected = np.array([1.0, 2.0 * value, 3.0 * value**2])
    assert np.allclose(jacobian(fun)(value), expected)

    rng = np.random.RandomState(1)
    A = rng.randn(1, 3)
    fun2 = lambda x: np.sum(np.sin(x), axis=1, keepdims=True)
    assert np.allclose(grad(fun2)(A), jacobian(fun2)(A))


# ---------------------------------------------------------------------------
# Cancellation, verification and resume semantics
# ---------------------------------------------------------------------------


def test_deterministic_mid_chunk_cancel_keeps_verified_rows_and_no_repeat():
    fun, x, _ = _small_sample()  # 11 rows, chunk_size=3 -> chunks of 3,3,3,2
    reference = jacobian(fun)(x)
    state = ChunkedJacobian(fun, x, chunk_size=3)

    vjp_calls = {"n": 0}
    original_vjp = state._vjp

    def counting_vjp(cotangent, _orig=original_vjp, _calls=vjp_calls):
        _calls["n"] += 1
        return _orig(cotangent)

    state._vjp = counting_vjp

    # run() performs one pre-check read; chunk 0's three row checks are reads
    # two..four. Limit 4 => the check at chunk 1's first row observes cancel.
    token = _CountingToken(limit=4)
    with pytest.raises(JacobianCancelled) as exc_info:
        state.run(token=token)

    cancelled_state = exc_info.value.state
    assert cancelled_state is state
    assert state.verified_count == 3
    assert state.verified_row_indices() == [0, 1, 2]
    assert all(state.is_verified(i) for i in range(3))
    assert vjp_calls["n"] == 3

    # Completed chunks are consumable exactly once.
    assert state.drain_completed() == [0]
    assert state.drain_completed() == []

    resumed = state.resume(CancellationToken())
    assert np.array_equal(resumed, reference)
    assert state.is_complete
    # Every row's VJP ran exactly once in total: no recomputation on resume.
    assert vjp_calls["n"] == state.n_rows == 11
    assert state.drain_completed() == [1, 2, 3]
    assert state.drain_completed() == []


def test_high_level_entry_cancel_then_resume_from_exception_state():
    fun, x, _ = _small_sample()
    reference = jacobian(fun)(x)

    # chunk_size=2 over 11 rows; flip at the start of an intermediate chunk.
    token = _CountingToken(limit=1 + 2)  # run pre-check + chunk0's two rows
    entry = chunked_jacobian(fun, chunk_size=2, token=token)
    with pytest.raises(JacobianCancelled) as exc_info:
        entry(x)

    state = exc_info.value.state
    assert 0 < state.verified_count < state.n_rows
    first_drain = state.drain_completed()
    assert first_drain and state.drain_completed() == []
    result = state.resume()
    assert np.array_equal(result, reference)
    assert state.is_complete


def test_pre_cancelled_token_raises_with_empty_state():
    fun, x, _ = _small_sample()
    state = ChunkedJacobian(fun, x, chunk_size=2)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(JacobianCancelled) as exc_info:
        state.run(token=token)
    assert exc_info.value.state.verified_count == 0
    assert state.resume(CancellationToken()) is not None
    assert np.array_equal(state.result(), jacobian(fun)(x))


def test_threaded_cancellation_resumes_without_repetition():
    fun, x, _, _ = _dense_sample(n=32, seed=321)
    reference = jacobian(fun)(x)
    state = ChunkedJacobian(fun, x, chunk_size=4)

    calls = {"n": 0}
    original_vjp = state._vjp

    def slow_vjp(cotangent):
        calls["n"] += 1
        time.sleep(0.001)  # widen the cancellation window deterministically
        return original_vjp(cotangent)

    state._vjp = slow_vjp
    token = CancellationToken()
    error = {}

    def worker():
        try:
            state.run(token=token)
        except JacobianCancelled as exc:
            error["exc"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    deadline = time.time() + 10
    while state.verified_count < state.n_rows // 2 and time.time() < deadline:
        time.sleep(0.001)
    token.cancel()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert "exc" in error
    assert error["exc"].state is state
    assert state.verified_count > 0

    result = state.resume(CancellationToken())
    assert np.array_equal(result, reference)
    assert calls["n"] == state.n_rows


def test_state_internal_cancel_and_event_style_tokens():
    fun, x, _ = _small_sample()
    reference = jacobian(fun)(x)

    state = ChunkedJacobian(fun, x, chunk_size=2)
    state.cancel()
    with pytest.raises(JacobianCancelled):
        state.run()
    assert state.verified_count == 0
    state.reset_cancellation()
    assert np.array_equal(state.run(), reference)

    # threading.Event is accepted as a token.
    event = threading.Event()
    state2 = ChunkedJacobian(fun, x, chunk_size=2)
    event.set()
    with pytest.raises(JacobianCancelled):
        state2.run(token=event)


def test_manual_block_driving_publishes_and_drains_once():
    fun, x, _ = _small_sample()
    state = ChunkedJacobian(fun, x, chunk_size=2)
    for block in range(state.n_chunks):
        assert state.run_block(block) == block
    assert state.completed == tuple(range(state.n_chunks))
    assert state.drain_completed() == list(range(state.n_chunks))
    assert state.drain_completed() == []
    # Re-running a published block is a no-op at the VJP level.
    calls = {"n": 0}
    original = state._vjp
    state._vjp = lambda g: (calls.__setitem__("n", calls["n"] + 1), original(g))[1]
    assert state.run_block(0) == 0
    assert calls["n"] == 0
    assert np.array_equal(state.result(), jacobian(fun)(x))


def test_incomplete_result_and_bad_chunk_size():
    fun, x, _ = _small_sample()
    state = ChunkedJacobian(fun, x, chunk_size=2)
    state.run_block(0)
    with pytest.raises(ValueError):
        state.result()
    for bad in (0, -1, 1.5, "4", True):
        with pytest.raises(ValueError):
            ChunkedJacobian(fun, x, chunk_size=bad)


# ---------------------------------------------------------------------------
# Gate 2: bounded auxiliary memory on the fixed dense sample
# ---------------------------------------------------------------------------


def test_auxiliary_working_memory_within_8_kib():
    import tracemalloc

    fun, x, _, _ = _dense_sample()  # n=256, float64 -> one row is 2 KiB
    reference = jacobian(fun)(x)

    tracemalloc.start(25)
    peak_chunk_aux = 0
    try:
        state = ChunkedJacobian(fun, x, chunk_size=JACOBIAN_CHUNK_SIZE)
        result_bytes = state._result.nbytes
        token = CancellationToken()
        half = state.n_chunks // 2

        for block in range(state.n_chunks):
            if block == half:
                token.cancel()  # exercise the cancel/checkpoint path too
            completed = state.run_block(block, token)

            snapshot = tracemalloc.take_snapshot()
            live_in_chunk_module = 0
            for statistic in snapshot.statistics("lineno"):
                traceback = statistic.traceback
                if traceback is not None and traceback[0].filename.endswith("differential_operators.py"):
                    live_in_chunk_module += statistic.size
            # The pre-allocated output matrix is output storage, not
            # auxiliary working memory; everything else charged to the chunk
            # module is bookkeeping / single-row temporaries still live.
            auxiliary = max(0, live_in_chunk_module - result_bytes)
            peak_chunk_aux = max(peak_chunk_aux, auxiliary)

            if completed is None:
                token = CancellationToken()

        result = state.resume(token)
        current, peak_traced = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert np.array_equal(result, reference)
    assert state.is_complete
    # The core bounded-memory gate.
    assert peak_chunk_aux <= MEMORY_LIMIT_BYTES, (
        f"chunk auxiliary memory {peak_chunk_aux} B exceeds "
        f"{MEMORY_LIMIT_BYTES} B (tracemalloc peak window={peak_traced} B, "
        f"current={current} B)"
    )
    # Sanity: the fixed dense matrix itself is far larger than the budget.
    assert result_bytes > MEMORY_LIMIT_BYTES
