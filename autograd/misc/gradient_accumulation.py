"""
Transactional accumulation of per-batch gradient trees.

A training loop typically sums the gradients computed on successive batches
into a single nested container (lists, tuples and dicts of arrays and
scalars).  If one batch is malformed -- a leaf with the wrong shape, or a
missing/extra dict key -- naïvely adding it leaves the prefix of that batch
already merged into the accumulator, so retrying the batch double-counts it.

:class:`GradientAccumulator` makes each batch an all-or-nothing transaction:

* the whole batch is validated against the accumulator's reference structure
  (the structure of the first non-empty batch) before any leaf is touched;
* every leaf merge is built on freshly copied data, never on an input array;
* any failure restores the exact checkpoint taken at ``begin()`` /
  ``accumulate()`` entry, so a corrected retry is counted exactly once;
* empty batches are no-ops and zero-dimensional scalars keep their scalar
  gradient shape rather than being promoted to arrays.
"""

import copy

import numpy as np

from autograd.builtins import dict_, list_, tuple_
from autograd.extend import vspace

__all__ = ["GradientAccumulator", "GradientStructureError", "accumulate_gradients"]

# raw builtin container types; the autograd boxed constructors must not be
# called with zero arguments because they rebuild via primitives.
container_types = (dict_, list_, tuple_)


class GradientStructureError(ValueError):
    """Raised when a batch does not match the accumulator's reference tree."""


def _is_container(x):
    return isinstance(x, container_types)


def _keys(node):
    """Canonical key sequence of a container, in the reference's own order."""
    if isinstance(node, dict):
        return list(node.keys())
    return list(range(len(node)))


def _get(node, key):
    return node[key]


# ---------------------------------------------------------------------------
# reference structure: vspaces, key order, dtype and "is zero space" are all
# decided here, independently of any later (possibly failing) batch.
# ---------------------------------------------------------------------------


class _ContainerRef:
    """Reference node recording the concrete container kind and child refs."""

    __slots__ = ("children", "kind")

    def __init__(self, kind, children):
        self.kind = kind
        self.children = children


def _build_reference(node, path=()):
    if _is_container(node):
        children = {key: _build_reference(_get(node, key), path + (key,)) for key in _keys(node)}
        return _ContainerRef(_container_kind(node), children)
    try:
        return vspace(node)
    except (TypeError, KeyError) as e:
        raise GradientStructureError(
            f"Unsupported gradient leaf of type {type(node).__name__} at {_fmt_path(path)}"
        ) from e


def _container_kind(node):
    if isinstance(node, dict_):
        return dict_
    if isinstance(node, tuple_):
        return tuple_
    return list_


def _fmt_path(path):
    if not path:
        return "<root>"
    return "".join(f"[{k!r}]" if isinstance(k, str) else f"[{k}]" for k in path)


def _zeros_from_reference(ref):
    if isinstance(ref, _ContainerRef):
        if ref.kind is dict_:
            return {key: _zeros_from_reference(sub) for key, sub in ref.children.items()}
        return ref.kind(_zeros_from_reference(sub) for sub in ref.children.values())
    return ref.zeros()


# ---------------------------------------------------------------------------
# validation: compares a batch tree against the reference without mutating
# anything, collecting a precise error for the first mismatch encountered.
# ---------------------------------------------------------------------------


def _validate(node, ref, path=()):
    ref_is_container = isinstance(ref, _ContainerRef)
    if ref_is_container != _is_container(node):
        raise GradientStructureError(
            f"Structure mismatch at {_fmt_path(path)}: expected "
            f"{'container' if ref_is_container else 'leaf'}, got {type(node).__name__}"
        )

    if ref_is_container:
        if _container_kind(node) is not ref.kind:
            raise GradientStructureError(
                f"Container type mismatch at {_fmt_path(path)}: expected "
                f"{ref.kind.__name__}, got {type(node).__name__}"
            )
        expected_keys = list(ref.children.keys())
        actual_keys = _keys(node)
        if isinstance(node, dict_):
            if set(actual_keys) != set(expected_keys):
                missing = [k for k in expected_keys if k not in node]
                extra = [k for k in actual_keys if k not in ref.children]
                details = []
                if missing:
                    details.append(f"missing keys {missing}")
                if extra:
                    details.append(f"unexpected keys {extra}")
                raise GradientStructureError(f"Dict key mismatch at {_fmt_path(path)}: {'; '.join(details)}")
            # same key set: ordering is normalized to the reference order on
            # merge, so the input order is irrelevant but keys are unique by
            # dict semantics and merged only under the reference rule.
        elif len(actual_keys) != len(expected_keys):
            raise GradientStructureError(
                f"Length mismatch at {_fmt_path(path)}: expected "
                f"{len(expected_keys)} elements, got {len(actual_keys)}"
            )
        for key in expected_keys:
            _validate(_get(node, key), ref.children[key], path + (key,))
        return

    try:
        batch_vs = vspace(node)
    except (TypeError, KeyError) as e:
        raise GradientStructureError(
            f"Unsupported gradient leaf of type {type(node).__name__} at {_fmt_path(path)}"
        ) from e
    if batch_vs != ref:
        raise GradientStructureError(f"Leaf mismatch at {_fmt_path(path)}: expected {ref}, got {batch_vs}")


# ---------------------------------------------------------------------------
# immutable merge: every returned leaf is fresh storage, so neither the
# accumulator state nor the caller's batch objects are mutated in place.
# ---------------------------------------------------------------------------


def _merge(acc_node, batch_node, ref):
    if isinstance(ref, _ContainerRef):
        if ref.kind is dict_:
            merged = {}
            for key in ref.children:
                merged[key] = _merge(_get(acc_node, key), _get(batch_node, key), ref.children[key])
            return merged
        return ref.kind(_merge(a, b, sub) for a, b, sub in zip(acc_node, batch_node, ref.children.values()))
    if isinstance(acc_node, np.ndarray) and acc_node.ndim == 0:
        # np.add preserves the 0-d array identity; VSpace.add uses x + y which
        # would demote a 0-d array to an np scalar, losing its () shape.
        return np.add(acc_node, batch_node)
    # VSpace.add is the documented merge rule (x + y), always allocating new
    # storage for ndarrays; the batch leaf itself is never written to.
    return ref.add(acc_node, batch_node)


class GradientAccumulator:
    """Accumulates gradient batches transactionally.

    Typical usage::

        acc = GradientAccumulator()
        for batch in batches:
            g = loss_grad(batch)
            try:
                acc.accumulate(g)
            except GradientStructureError:
                fixed_g = repair(batch)   # the failed batch added nothing
                acc.accumulate(fixed_g)   # counted exactly once
        total = acc.value()

    For explicit multi-step transactions (including cancellation), pair
    :meth:`begin` with :meth:`commit` / :meth:`rollback`.
    """

    def __init__(self):
        self._reference = None  # nested dict of VSpaces, or None
        self._value = None  # nested containers of array/scalar leaves
        self._checkpoint = None
        self._checkpoint_reference = None
        self._checkpoint_count = 0
        self._in_transaction = False
        self._num_committed = 0

    # -- introspection -----------------------------------------------------

    @property
    def reference(self):
        """Read-only view of the vspace reference, or ``None`` if empty."""
        return copy.deepcopy(self._reference)

    def is_empty(self):
        """True until the first non-empty batch has been committed."""
        return self._value is None

    def __len__(self):
        """Number of non-empty batches committed so far."""
        return self._num_committed

    # -- transaction boundary ---------------------------------------------

    def begin(self):
        """Take a checkpoint.  Changes commit via :meth:`commit` or are
        discarded via :meth:`rollback`.  Nested ``begin`` calls extend the
        outermost transaction."""
        if not self._in_transaction:
            self._checkpoint = copy.deepcopy(self._value)
            self._checkpoint_reference = self._reference
            self._checkpoint_count = self._num_committed
            self._in_transaction = True
        return self

    def commit(self):
        """Commit the changes staged since :meth:`begin`."""
        if not self._in_transaction:
            raise RuntimeError("commit() called without begin()")
        self._checkpoint = None
        self._checkpoint_reference = None
        self._in_transaction = False

    def rollback(self):
        """Restore the checkpoint taken by :meth:`begin`."""
        if not self._in_transaction:
            raise RuntimeError("rollback() called without begin()")
        self._value = self._checkpoint
        self._reference = self._checkpoint_reference
        self._num_committed = self._checkpoint_count
        self._checkpoint = None
        self._checkpoint_reference = None
        self._in_transaction = False

    def __enter__(self):
        return self.begin()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False

    # -- core operations ---------------------------------------------------

    def accumulate(self, batch):
        """Add one gradient tree as a single transaction.

        On any :class:`GradientStructureError` the accumulator is restored to
        its state on entry, so the failed batch contributes nothing and a
        corrected retry is counted once.  The input ``batch`` and all of its
        leaves are never modified.
        """
        own_transaction = not self._in_transaction
        if own_transaction:
            self.begin()
        try:
            self._stage(batch)
        except BaseException:
            # Roll back even for CancelledError / KeyboardInterrupt: a prefix
            # must never be left committed after a failure or cancellation.
            if own_transaction and self._in_transaction:
                self.rollback()
            raise
        if own_transaction:
            self.commit()
        return self

    def _stage(self, batch):
        if not _is_container(batch):
            raise GradientStructureError(
                f"Top-level gradient must be a list/tuple/dict, got {type(batch).__name__}"
            )
        if self._is_blank(batch):
            # Empty batch: keep the existing gradient shape (or stay empty).
            return

        if self._reference is None:
            # The first non-empty batch fixes leaf order, dtype and whether
            # each leaf lives in a zero-sized space, via its vspaces. Build
            # everything in locals first so a failure leaves self untouched.
            reference = _build_reference(batch)
            merged = _merge(_zeros_from_reference(reference), batch, reference)
            self._reference = reference
            self._value = merged
        else:
            _validate(batch, self._reference)
            self._value = _merge(self._value, batch, self._reference)
        self._num_committed += 1

    @staticmethod
    def _is_blank(batch):
        if isinstance(batch, dict):
            return len(batch) == 0
        return len(batch) == 0

    # -- output ------------------------------------------------------------

    def value(self):
        """Return a deep copy of the accumulated gradient.

        Mutating the returned tree can never corrupt the accumulator, and the
        returned leaves share no storage with any batch the caller passed in.
        """
        if self._value is None:
            return None
        return copy.deepcopy(self._value)

    def zeros(self):
        """A zero gradient with exactly the reference structure."""
        if self._reference is None:
            return None
        return _zeros_from_reference(self._reference)


def accumulate_gradients(batches):
    """Sum an iterable of gradient batches transactionally.

    Equivalent to folding :meth:`GradientAccumulator.accumulate` over
    ``batches``, returning the accumulated tree (or ``None`` when every batch
    is empty).  A failing batch leaves no trace in the result.
    """
    acc = GradientAccumulator()
    for batch in batches:
        acc.accumulate(batch)
    return acc.value()
