"""Isolation of concurrent differentiation contexts.

These tests exercise several independent differentiation tasks that share one
entry point (``grad``/``make_vjp``/``make_jvp``) at the same time.  Each task
must recover exactly the gradient it would get serially, tasks must not
observe each other's trace depth, nodes, or reverse closures, and the active
trace must unwind on success, exception, and cancellation.
"""

import asyncio
import sys
import threading

import numpy as onp
import pytest

import autograd.numpy as np
from autograd import grad, jacobian, make_vjp, value_and_grad
from autograd.extend import defvjp, primitive
from autograd.misc import const_graph
from autograd.tracer import isbox, trace_stack


# Primitives whose failure modes are used by the fault-injection tests.  They
# are registered here, at import time, so no worker thread mutates the shared
# primitive/VJP tables (see the threading notes in the docs).
@primitive
def forward_boom(x):
    raise RuntimeError("forward boom")


@primitive
def backward_boom(x):
    return x * 2.0


defvjp(
    backward_boom,
    lambda ans, x: lambda g: (_ for _ in ()).throw(RuntimeError("backward boom")),
)

# ---------------------------------------------------------------------------
# Four distinct functions and fixed inputs, run by fixed worker slots.
# ---------------------------------------------------------------------------

FUNCTIONS = [
    lambda x: np.sum(np.sin(x) ** 2 + np.exp(x)),
    lambda x: np.sum(x**3 - np.cos(x)),
    lambda x: np.sum(np.tanh(x) * x),
    lambda x: np.sum(np.log1p(x**2) + x),
]

INPUTS = [onp.linspace(0.1, 1.0, 5) + 0.75 * i for i in range(4)]

GRADS = [grad(f) for f in FUNCTIONS]
EXPECTED = [g(x) for g, x in zip(GRADS, INPUTS)]

# A fixed (shuffled) thread order.  The order is deterministic so that a
# failure can be reproduced; the point is that neighbours in the schedule use
# different functions and inputs.
THREAD_ORDER = [2, 0, 3, 1]


def run_threads(targets):
    """Run callables in parallel, collecting exceptions instead of raising."""
    barrier = threading.Barrier(len(targets))
    errors = [None] * len(targets)
    threads = []

    def wrap(i, fn):
        def runner():
            try:
                barrier.wait()
                fn()
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors[i] = exc

        return runner

    for i, fn in enumerate(targets):
        threads.append(threading.Thread(target=wrap(i, fn)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, err in enumerate(errors):
        if err is not None:
            raise AssertionError(f"worker {i} failed: {err!r}") from err


def assert_matches_reference(results, expected):
    for got, exp in zip(results, expected):
        onp.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)


def all_traces_open_simultaneously(bodies):
    """Run ``bodies`` so that every trace is entered before any of them exits.

    This is a fixed, ordered rendezvous: worker ``i`` enters its active trace,
    then waits until all workers have entered theirs, does the work, and
    finally waits for everyone before leaving.  The schedule is therefore the
    same on every run, and it guarantees the four traces overlap in time rather
    than merely being started concurrently.
    """
    n = len(bodies)
    entered = threading.Barrier(n + 1)
    may_finish = threading.Barrier(n)
    errors = [None] * n

    def runner(i):
        try:
            bodies[i](entered, may_finish)
        except BaseException as exc:  # noqa: BLE001
            errors[i] = exc

    threads = [threading.Thread(target=runner, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    entered.wait(timeout=30.0)  # all four traces are now active
    for t in threads:
        t.join(timeout=60.0)
    for i, err in enumerate(errors):
        if err is not None:
            raise AssertionError(f"worker {i} failed: {err!r}") from err


# ---------------------------------------------------------------------------
# Functional correctness under concurrency
# ---------------------------------------------------------------------------


def test_concurrent_interleaved_tasks_match_serial_reference():
    """Four workers, each on its own function/input, interleaved by a barrier."""
    results = [None] * 4

    def worker(slot):
        def run():
            for _ in range(100):
                results[slot] = GRADS[slot](INPUTS[slot])

        return run

    slots = [THREAD_ORDER[i] for i in range(4)]
    previous_switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        run_threads([worker(slot) for slot in slots])
    finally:
        sys.setswitchinterval(previous_switch)

    assert_matches_reference([results[i] for i in slots], [EXPECTED[i] for i in slots])


def test_concurrent_higher_order_grad_is_isolated():
    """Nested traces (3rd derivative) run concurrently without depth cross-talk."""
    third = [grad(grad(grad(f))) for f in FUNCTIONS]
    inputs = [0.11 + 0.13 * i for i in range(4)]
    expected = [t(x) for t, x in zip(third, inputs)]
    results = [None] * 4

    def worker(i):
        def run():
            for _ in range(75):
                results[i] = third[i](inputs[i])

        return run

    run_threads([worker(i) for i in range(4)])
    assert_matches_reference(results, expected)


def test_all_four_traces_active_at_once_stay_independent():
    """Every worker sits inside its propagation while the others do the same."""

    def body(i):
        def run(entered, may_finish):
            fn = FUNCTIONS[i]
            x = INPUTS[i]

            def instrumented(x):
                # A fresh trace is now active in this task.  Wait until all
                # four are active before doing the recorded work.
                entered.wait(timeout=30.0)
                return fn(x)

            got = grad(instrumented)(x)
            may_finish.wait(timeout=30.0)  # leave together, not early
            results[i] = got

        return run

    results = [None] * 4
    all_traces_open_simultaneously([body(i) for i in range(4)])
    assert_matches_reference(results, EXPECTED)
    assert trace_stack.top == -1


def test_concurrent_jacobian_and_vjp_match_serial_reference():
    jac_fn = [jacobian(f) for f in FUNCTIONS]
    expected_jac = [j(x) for j, x in zip(jac_fn, INPUTS)]

    results = [None] * 4

    def worker(i):
        def run():
            for _ in range(40):
                results[i] = jac_fn[i](INPUTS[i])

        return run

    run_threads([worker(i) for i in range(4)])
    for got, exp in zip(results, expected_jac):
        onp.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)


def test_concurrent_value_and_grad_and_make_vjp():
    def worker(i):
        def run():
            for _ in range(50):
                val, g = value_and_grad(FUNCTIONS[i])(INPUTS[i])
                onp.testing.assert_allclose(val, FUNCTIONS[i](INPUTS[i]), rtol=1e-12)
                onp.testing.assert_allclose(g, EXPECTED[i], rtol=1e-12)
                vjp, _ = make_vjp(FUNCTIONS[i])(INPUTS[i])
                _ = vjp(1.0)

        return run

    run_threads([worker(i) for i in range(4)])


# ---------------------------------------------------------------------------
# Failures and cancellation must not disturb other tasks
# ---------------------------------------------------------------------------


def test_one_task_raising_does_not_corrupt_others():
    """One worker raises inside its trace, repeatedly; the rest still match."""
    grads_boom = [grad(forward_boom), grad(backward_boom)]

    def bad(i, g_boom):
        def run():
            for _ in range(60):
                with pytest.raises(RuntimeError):
                    g_boom(1.0)

        return run

    def good(i):
        def run():
            for _ in range(60):
                onp.testing.assert_allclose(GRADS[i](INPUTS[i]), EXPECTED[i], rtol=1e-12, atol=1e-12)

        return run

    run_threads(
        [
            good(0),
            bad(1, grads_boom[0]),
            bad(2, grads_boom[1]),
            good(3),
        ]
    )


def test_cancelled_async_task_unwinds_active_trace():
    """An asyncio task cancelled while a trace is active must unwind it."""
    depths = []

    async def cancellable():
        with trace_stack.new_trace() as t:
            depths.append(t)
            await asyncio.sleep(10.0)  # cancellation point inside the context

    async def main():
        task = asyncio.create_task(cancellable())
        while not depths:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    assert depths == [0]
    # The trace context in this thread is fully unwound after cancellation.
    assert trace_stack.top == -1
    # And a subsequent differentiation still matches its serial reference.
    assert_matches_reference([GRADS[0](INPUTS[0])], [EXPECTED[0]])


def test_cancelled_error_raised_inside_trace_does_not_leak():
    """``asyncio.CancelledError`` is a BaseException; it must still unwind."""

    def cancelled_trace(x):
        raise asyncio.CancelledError()

    for _ in range(5):
        with pytest.raises(asyncio.CancelledError):
            grad(cancelled_trace)(1.0)
        assert trace_stack.top == -1

    assert_matches_reference([GRADS[2](INPUTS[2])], [EXPECTED[2]])


def test_activity_is_cleaned_up_after_each_call():
    """After success and after failure, no trace/node graph is left behind."""

    def failing(x):
        raise ValueError("expected failure")

    assert trace_stack.top == -1
    for _ in range(5):
        GRADS[0](INPUTS[0])
        assert trace_stack.top == -1
        with pytest.raises(ValueError):
            grad(failing)(1.0)
        assert trace_stack.top == -1

    # A later serial differentiation is unchanged by the failures above.
    assert_matches_reference([GRADS[3](INPUTS[3])], [EXPECTED[3]])


def _ones_like(value):
    from autograd.core import vspace

    return vspace(value).ones()


def test_no_nodes_or_reverse_closures_survive_the_call():
    """The returned gradient is plain data: no boxes, nodes, or VJP closures."""

    def collect_boxes(value, acc):
        if isbox(value):
            acc.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                collect_boxes(v, acc)
        elif isinstance(value, (list, tuple)):
            for v in value:
                collect_boxes(v, acc)
        return acc

    for i in range(4):
        g = GRADS[i](INPUTS[i])
        assert collect_boxes(g, []) == [], f"task {i} leaked a boxed result"

        # And the closure returned by make_vjp is single-task state: exercising
        # it twice cannot accumulate into some other task's outgrads.
        vjp, ans = make_vjp(FUNCTIONS[i])(INPUTS[i])
        first = vjp(_ones_like(ans))
        second = vjp(_ones_like(ans))
        onp.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12)
        onp.testing.assert_allclose(first, EXPECTED[i], rtol=1e-12, atol=1e-12)

    assert trace_stack.top == -1


# ---------------------------------------------------------------------------
# Shared compile cache may be reused, but node/closure state is per task
# ---------------------------------------------------------------------------


def test_shared_const_graph_cache_is_reused_but_results_isolated():
    """Many first-callers race to fill one shared cache; each still own result."""
    cg = const_graph(FUNCTIONS[0])
    inputs = [INPUTS[0] + 0.01 * i for i in range(1, 5)]
    expected = [FUNCTIONS[0](x) for x in inputs]
    results = [None] * 4

    def worker(i):
        def run():
            results[i] = cg(inputs[i])

        return run

    run_threads([worker(i) for i in range(4)])
    for got, exp in zip(results, expected):
        onp.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)

    # Repeated concurrent calls replay the same cached graph without error.
    for _ in range(5):
        run_threads([worker(i) for i in range(4)])
    for got, exp in zip(results, expected):
        onp.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)


def test_failed_first_const_graph_fill_does_not_poison_cache():
    """A cancelled/failed first trace must leave the shared cache reusable."""
    attempts = [0]

    def flaky(x):
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("first fill fails")
        return np.sum(np.sin(x) + x * 2)

    cg = const_graph(flaky)
    x = INPUTS[1]

    with pytest.raises(RuntimeError):
        cg(x)

    # The failed attempt must not leave a half-built or popped function behind.
    assert trace_stack.top == -1
    onp.testing.assert_allclose(cg(x), flaky(x), rtol=1e-12, atol=1e-12)
    for _ in range(3):
        onp.testing.assert_allclose(cg(x), flaky(x), rtol=1e-12, atol=1e-12)


def test_concurrent_reverse_closures_do_not_share_outgrads():
    """VJP closures from concurrent tasks accumulate only their own outgrads."""
    made = [None] * 4
    evaluation = [None] * 4

    barrier = threading.Barrier(4)

    def make(i):
        def run():
            vjp, _ = make_vjp(FUNCTIONS[i])(INPUTS[i])
            made[i] = vjp
            barrier.wait()
            # All four closures are now live at once; evaluate after the
            # barrier so their backward passes overlap in time.
            evaluation[i] = vjp(1.0)

        return run

    run_threads([make(i) for i in range(4)])
    assert_matches_reference(evaluation, EXPECTED)


def test_concurrent_tasks_use_independent_random_streams():
    """Gradient-check RNG state is per task, so results do not depend on peers.

    ``check_equivalent`` seeds a fresh ``RandomState`` per call; each task's
    verdict must therefore be identical whether it runs alone or alongside
    others that are drawing from their own streams.
    """
    from autograd.test_util import check_grads

    checks = [lambda f=FUNCTIONS[i], x=INPUTS[i]: check_grads(f, modes=["rev"])(x) for i in range(4)]

    # Serial baseline: every check must pass on its own.
    for check in checks:
        check()

    # All four concurrently, many times: still every check passes.
    def worker(i):
        def run():
            for _ in range(25):
                checks[i]()

        return run

    run_threads([worker(i) for i in range(4)])
    assert trace_stack.top == -1


# ---------------------------------------------------------------------------
# Logging / observability is per task; changing task count changes nothing
# ---------------------------------------------------------------------------


def test_single_task_log_is_independent_of_concurrent_task_count():
    """Observed trace depths during one call do not depend on other workers."""

    def observed_depths(i, samples):
        real_fun = FUNCTIONS[i]

        def instrumented(x):
            samples.append(trace_stack.top)
            return real_fun(x)

        return grad(instrumented)

    # Serial baseline for task 0.
    serial_samples = []
    observed_depths(0, serial_samples)(INPUTS[0])
    serial_log = list(serial_samples)

    # Same task 0, but with 1, 2, and 3 unrelated concurrent workers.
    for n_others in (1, 2, 3):
        samples = []
        g0 = observed_depths(0, samples)

        def other(i):
            def run():
                for _ in range(80):
                    GRADS[i](INPUTS[i])

            return run

        def main_task(g0=g0):
            for _ in range(80):
                g0(INPUTS[0])

        targets = [main_task] + [other(i) for i in range(1, n_others + 1)]
        run_threads(targets)
        assert samples[-1:] == serial_log[-1:]
        # Every log line from the main task is identical to the serial run.
        assert samples[: len(serial_log)] == serial_log


# ---------------------------------------------------------------------------
# Single-threaded behaviour is untouched
# ---------------------------------------------------------------------------


def test_serial_entry_points_unchanged():
    assert trace_stack.top == -1
    for i in range(4):
        assert_matches_reference([GRADS[i](INPUTS[i])], [EXPECTED[i]])
        assert trace_stack.top == -1
    # Nested serial differentiation still works and resets cleanly.
    # d/dx [cos(x) * x] = cos(x) - x * sin(x)
    nested = grad(lambda x: grad(lambda y: np.sin(y) * x)(x))(0.7)
    onp.testing.assert_allclose(nested, np.cos(0.7) - 0.7 * np.sin(0.7), rtol=1e-12)
    assert trace_stack.top == -1


def test_trace_stack_depth_restores_on_exception():
    assert trace_stack.top == -1
    with pytest.raises(ValueError), trace_stack.new_trace() as t:
        assert t == 0
        with trace_stack.new_trace() as u:
            assert u == 1
            raise ValueError("inner")
    assert trace_stack.top == -1


def test_unrelated_threads_do_not_share_depth():
    """A trace opened in one thread is invisible to another."""

    inside = threading.Event()
    observed = []

    def holder():
        with trace_stack.new_trace():
            inside.set()
            inside.wait(timeout=2.0)
            # keep it open while the other thread checks
            threading.Event().wait(0.2)

    def observer():
        inside.wait(timeout=2.0)
        observed.append(trace_stack.top)
        observed.append(trace_stack.active())

    t1 = threading.Thread(target=holder)
    t2 = threading.Thread(target=observer)
    t1.start()
    t2.start()
    inside.set()
    t1.join()
    t2.join()

    assert observed == [-1, False]
    assert trace_stack.top == -1


def test_trace_ids_do_not_depend_on_other_tasks():
    """A task's visible trace depth is unaffected by another task's open trace.

    This is the deterministic discriminator for a process-global counter: with
    one, a trace opened in another thread shifts the depth observed here even
    though the two tasks share no values.
    """

    other_open = threading.Event()
    release_other = threading.Event()
    observed = []
    errors = []

    def other_task():
        try:
            with trace_stack.new_trace():
                other_open.set()
                # Hold the trace open while the main task samples its depth.
                release_other.wait(timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def main_task():
        other_open.wait(timeout=5.0)
        with trace_stack.new_trace() as t:
            observed.append(t)
        observed.append(trace_stack.top)
        release_other.set()

    holder = threading.Thread(target=other_task)
    main = threading.Thread(target=main_task)
    holder.start()
    main.start()
    main.join(timeout=10.0)
    holder.join(timeout=10.0)

    assert not errors, errors
    # The main task opened a *fresh* trace: its id and restored depth must be
    # the same as if no other task existed.
    assert observed == [0, -1]
    assert trace_stack.top == -1
