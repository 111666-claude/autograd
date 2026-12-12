"""Replayable random state for :func:`autograd.checkpoint`.

A checkpointed function is evaluated twice: once on the forward pass whose
output is returned, and again while the checkpoint's VJP is built (and the
resulting graph is traversed during the backward pass).  When the function
draws random numbers from the caller's global RNG streams, those two
evaluations would otherwise consume different draws, so the gradient would
correspond to a different random realization than the returned value.

This module gives each checkpoint invocation a transactional, replayable RNG
snapshot, mirroring ``preserve_rng_state`` in PyTorch's checkpoint:

* At checkpoint entry the current global RNG state is captured in a
  :class:`_CheckpointRngSession`.  The original forward keeps consuming the
  caller's live stream exactly as an ordinary call would, so after a
  successful checkpoint the caller's sequence has advanced by exactly one
  forward's worth of draws.
* Every recomputation runs inside :func:`replay_checkpoint_rng`, which
  temporarily installs the captured entry state and restores the caller's
  live state afterwards.  All recomputations of the same checkpoint (also
  the extra recomputation traces created by repeated or nested
  higher-order differentiation) therefore draw the identical sequence, and
  replay never consumes the caller's stream.
* If the checkpoint call fails or is cancelled (any ``BaseException``), the
  global streams are rolled back to the entry snapshot.  A retry then starts
  from the original checkpoint state instead of skipping draws.

Only the global NumPy legacy random stream (the one behind ``np.random.*`` /
``autograd.numpy.random.*``) and the standard-library ``random`` stream are
managed.  The machinery is entirely local to checkpoint calls: ordinary
random functions and random-free functions never enter a session and keep
their original behavior.
"""

from __future__ import annotations

import random as _stdlib_random
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as _np


class _CheckpointRngSession:
    """Immutable snapshot of the global RNG state at one checkpoint entry."""

    __slots__ = ("numpy_state", "stdlib_state")

    def __init__(self, numpy_state, stdlib_state):
        self.numpy_state = numpy_state
        self.stdlib_state = stdlib_state


# Stack of sessions for the checkpoint invocations currently on the call
# stack.  A ``ContextVar`` keeps the scoping correct for nested checkpoints
# and for synchronous re-entrant evaluation; autograd itself evaluates
# synchronously on one thread.
_session_stack: ContextVar[tuple[_CheckpointRngSession, ...]] = ContextVar(
    "autograd_checkpoint_rng_session_stack", default=()
)


def _capture_numpy_state():
    version, state_array, pos, has_gauss, cached_gaussian = _np.random.get_state()
    # Copy the mutable MT19937 key and a cached Gaussian so later in-place
    # advances or set_state calls cannot mutate the snapshot.
    state_array = state_array.copy()
    if isinstance(cached_gaussian, _np.ndarray):
        cached_gaussian = cached_gaussian.copy()
    return version, state_array, pos, has_gauss, cached_gaussian


def _capture_stdlib_state():
    return _stdlib_random.getstate()


def _capture_states():
    return _capture_numpy_state(), _capture_stdlib_state()


def _restore_numpy_state(state):
    # Copy the mutable state pieces so installing a snapshot can never alias
    # the generator's internal state into a session replayed more than once.
    version, state_array, pos, has_gauss, cached_gaussian = state
    state_array = state_array.copy()
    if isinstance(cached_gaussian, _np.ndarray):
        cached_gaussian = cached_gaussian.copy()
    _np.random.set_state((version, state_array, pos, has_gauss, cached_gaussian))


def _restore_states(states):
    numpy_state, stdlib_state = states
    _restore_numpy_state(numpy_state)
    _stdlib_random.setstate(stdlib_state)


def current_checkpoint_session():
    """Return the innermost active checkpoint session, or ``None``."""
    stack = _session_stack.get()
    return stack[-1] if stack else None


@contextmanager
def checkpoint_rng_session():
    """Scope the RNG lifecycle of one top-level ``checkpoint`` call.

    Captures the caller's RNG state on entry.  On success the live streams
    are left as the original forward left them (all replay contexts restore
    the live state on exit).  On any failure or cancellation the streams are
    rolled back to the entry snapshot so the failed attempt consumes no
    part of the caller's random sequence.
    """
    entry_states = _capture_states()
    session = _CheckpointRngSession(*entry_states)
    token = _session_stack.set(_session_stack.get() + (session,))
    try:
        yield session
    except BaseException:
        # Roll back consumption from a partially completed forward, a failed
        # recomputation, or a cancellation.  The original exception is
        # re-raised after the state has been restored.
        _restore_states(entry_states)
        raise
    finally:
        _session_stack.reset(token)


@contextmanager
def replay_checkpoint_rng(session):
    """Run a checkpoint recomputation against ``session``'s captured state.

    The caller's live RNG state is saved before the swap and restored in a
    ``finally`` block, so a recomputation (including one that raises) neither
    consumes nor permanently moves the caller's random sequence.  Reusing
    the same entry state for every recomputation makes all replays within
    one checkpoint draw the same random values as the original forward.
    """
    live_states = _capture_states()
    try:
        _restore_states((session.numpy_state, session.stdlib_state))
        yield
    finally:
        _restore_states(live_states)
