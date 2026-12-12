import copy

import numpy as np
import pytest

from autograd.misc.gradient_accumulation import (
    GradientAccumulator,
    GradientStructureError,
    accumulate_gradients,
)

# ---------------------------------------------------------------------------
# fixed samples: nested lists/dicts, varied shapes, zero-d scalars, zero-sized
# spaces and missing keys.
# ---------------------------------------------------------------------------


def sample_batch(seed):
    rng = np.random.RandomState(seed)
    return {
        "encoder": [rng.randn(3, 2), rng.randn(4)],
        "head": {
            "w": rng.randn(2, 5),
            "scale": np.array(rng.randn()),  # 0-d scalar leaf
            "empty": np.zeros((0, 2)),  # zero-sized space
        },
        "bias": rng.randn(1),
    }


def independent_sum(batches):
    """Reference implementation: per-leaf independent batch-wise summation."""
    total = None
    for batch in batches:
        if total is None:
            total = copy.deepcopy(batch)
        else:

            def walk(a, b):
                if isinstance(b, dict):
                    return {k: walk(a[k], b[k]) for k in b}
                if isinstance(b, (list, tuple)):
                    # a + b rebuilds with the same concrete container type
                    return type(b)(walk(x, y) for x, y in zip(a, b))
                if isinstance(a, np.ndarray) and a.ndim == 0:
                    # np.add keeps 0-d arrays 0-d; plain "+" would demote them
                    return np.add(a, b)
                return a + b

            total = walk(total, batch)
    return total


def leaves(tree):
    if isinstance(tree, dict):
        for sub in tree.values():
            yield from leaves(sub)
    elif isinstance(tree, (list, tuple)):
        for sub in tree:
            yield from leaves(sub)
    else:
        yield tree


def _kind(x):
    if isinstance(x, dict):
        return dict
    if isinstance(x, tuple):
        return tuple
    if isinstance(x, list):
        return list
    if isinstance(x, np.ndarray):
        # 0-d arrays and numpy scalars share the () gradient shape
        return np.ndarray
    return type(x)


def _is_leaf(x):
    return not isinstance(x, (dict, list, tuple))


def assert_trees_equal(actual, expected):
    if _is_leaf(expected):
        assert _is_leaf(actual)
    else:
        assert _kind(actual) is _kind(expected)
    if isinstance(expected, dict):
        assert list(actual.keys()) == list(expected.keys())
        for k in expected:
            assert_trees_equal(actual[k], expected[k])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_trees_equal(a, b)
    else:
        assert np.asarray(actual).shape == np.asarray(expected).shape
        # 0-d arrays and np scalars share the () gradient shape
        assert np.result_type(actual) == np.result_type(expected)
        assert np.array_equal(np.asarray(actual), np.asarray(expected))


# ---------------------------------------------------------------------------
# gate 1: functional correctness and compatibility
# ---------------------------------------------------------------------------


def test_nested_accumulation_matches_independent_sum():
    batches = [sample_batch(i) for i in range(5)]
    acc = GradientAccumulator()
    for batch in batches:
        acc.accumulate(copy.deepcopy(batch))

    assert_trees_equal(acc.value(), independent_sum(batches))


def test_accumulate_gradients_helper_matches_independent_sum():
    batches = [sample_batch(i) for i in range(4)]
    assert_trees_equal(
        accumulate_gradients(copy.deepcopy(b) for b in batches),
        independent_sum(batches),
    )


def test_leaf_shapes_dtypes_and_order_follow_reference():
    batches = [sample_batch(i) for i in range(3)]
    result = accumulate_gradients(copy.deepcopy(b) for b in batches)
    ref = batches[0]

    # dict leaf order comes from the first batch, independent of later order.
    shuffled = [dict(reversed(list(b.items()))) for b in batches[1:]]
    result_shuffled = accumulate_gradients(
        [copy.deepcopy(batches[0])] + [copy.deepcopy(b) for b in shuffled]
    )
    assert list(result.keys()) == list(ref.keys())
    assert list(result["head"].keys()) == list(ref["head"].keys())
    assert list(result_shuffled.keys()) == list(ref.keys())

    for got, want in zip(leaves(result), leaves(ref)):
        assert np.asarray(got).shape == np.asarray(want).shape
        assert np.asarray(got).dtype == np.asarray(want).dtype


def test_zero_dimensional_scalar_keeps_scalar_shape():
    batch = {"s": np.array(1.5), "nested": [np.array(2.0)]}
    acc = GradientAccumulator()
    acc.accumulate(copy.deepcopy(batch))
    acc.accumulate(copy.deepcopy(batch))
    result = acc.value()
    assert result["s"].shape == ()
    assert result["nested"][0].shape == ()
    assert result["s"] == np.array(3.0)


def test_zero_sized_space_preserved():
    batches = [sample_batch(i) for i in range(3)]
    result = accumulate_gradients(copy.deepcopy(b) for b in batches)
    empty = result["head"]["empty"]
    assert empty.shape == (0, 2)
    assert empty.dtype == np.float64


def test_empty_batches_keep_existing_gradient_shape():
    acc = GradientAccumulator()
    assert acc.value() is None
    acc.accumulate({})
    acc.accumulate([])
    assert acc.is_empty() and len(acc) == 0

    acc.accumulate(sample_batch(0))
    snapshot = acc.value()
    acc.accumulate({})
    acc.accumulate([])
    assert_trees_equal(acc.value(), snapshot)
    assert len(acc) == 1

    # zeros() reproduces the reference shape after empty-only construction.
    z = acc.zeros()
    for leaf in leaves(z):
        assert np.count_nonzero(leaf) == 0
    assert_trees_equal_structural(z, snapshot)


def assert_trees_equal_structural(a, b):
    if _is_leaf(b):
        assert _is_leaf(a)
        assert np.asarray(a).shape == np.asarray(b).shape
        assert np.result_type(a) == np.result_type(b)
        return
    assert _kind(a) is _kind(b)
    if isinstance(b, dict):
        assert list(a.keys()) == list(b.keys())
        for k in b:
            assert_trees_equal_structural(a[k], b[k])
    elif isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_trees_equal_structural(x, y)


def test_lists_and_tuples_supported():
    batches = [
        ([np.ones(2), (np.array(1.0), {"k": np.eye(2)})]),
        ([np.ones(2), (np.array(2.0), {"k": np.eye(2)})]),
    ]
    result = accumulate_gradients(copy.deepcopy(b) for b in batches)
    assert isinstance(result, list)
    assert isinstance(result[1], tuple)
    assert np.array_equal(result[0], np.full(2, 2.0))
    assert result[1][0] == np.array(3.0)
    assert np.array_equal(result[1][1]["k"], 2 * np.eye(2))


def test_python_scalars_supported():
    result = accumulate_gradients([{"a": 1.5}, {"a": 2.5}])
    assert result["a"] == 4.0


# ---------------------------------------------------------------------------
# gate 2: state lifecycle -- failures/cancellation never commit a prefix
# ---------------------------------------------------------------------------


def bad_shape_batch():
    b = sample_batch(99)
    b["encoder"][0] = np.zeros((7, 7))  # wrong shape
    return b


def missing_key_batch():
    b = sample_batch(99)
    del b["head"]["w"]  # missing nested key
    return b


def extra_key_batch():
    b = sample_batch(99)
    b["head"]["new"] = np.zeros(3)  # unexpected key
    return b


def test_failed_batch_rolls_back_to_checkpoint():
    acc = GradientAccumulator()
    good = [sample_batch(i) for i in range(2)]
    for batch in good:
        acc.accumulate(copy.deepcopy(batch))
    checkpoint = acc.value()

    for bad in (bad_shape_batch(), missing_key_batch(), extra_key_batch()):
        with pytest.raises(GradientStructureError):
            acc.accumulate(copy.deepcopy(bad))
        assert_trees_equal(acc.value(), checkpoint)
        assert len(acc) == 2


def test_retry_after_failure_counts_once():
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))

    with pytest.raises(GradientStructureError):
        acc.accumulate(bad_shape_batch())

    fixed = sample_batch(1)
    acc.accumulate(copy.deepcopy(fixed))

    expected = independent_sum([sample_batch(0), sample_batch(1)])
    assert_trees_equal(acc.value(), expected)
    assert len(acc) == 2


def test_structure_mismatch_does_not_commit_any_prefix_leaf():
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))
    before = acc.value()

    # mismatch sits deep in the tree; earlier leaves must not be merged
    bad = sample_batch(99)
    bad["head"]["w"] = np.zeros((3, 3))
    with pytest.raises(GradientStructureError):
        acc.accumulate(bad)
    assert_trees_equal(acc.value(), before)


def test_first_batch_failures_leave_empty_accumulator():
    acc = GradientAccumulator()
    # a structurally invalid first batch cannot even establish a reference
    with pytest.raises(GradientStructureError):
        acc.accumulate(np.ones(3))
    assert acc.is_empty()
    assert acc.value() is None and acc.reference is None

    good = sample_batch(0)
    acc.accumulate(copy.deepcopy(good))
    assert_trees_equal(acc.value(), independent_sum([good]))


def test_explicit_rollback_and_cancellation():
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))
    checkpoint = acc.value()

    acc.begin()
    acc.accumulate(sample_batch(1))
    assert len(acc) == 2
    acc.rollback()
    assert_trees_equal(acc.value(), checkpoint)
    assert len(acc) == 1

    # context manager rolls back on any exception, including cancellation
    with pytest.raises(RuntimeError), acc.begin():
        acc.accumulate(sample_batch(2))
        raise RuntimeError("cancelled")
    assert_trees_equal(acc.value(), checkpoint)
    assert len(acc) == 1

    # a clean context transaction commits exactly once
    with acc.begin():
        acc.accumulate(sample_batch(3))
    assert_trees_equal(acc.value(), independent_sum([sample_batch(0), sample_batch(3)]))
    assert len(acc) == 2


def test_rollback_of_first_batches_restores_empty_reference():
    acc = GradientAccumulator()
    acc.begin()
    acc.accumulate(sample_batch(0))
    assert not acc.is_empty()
    acc.rollback()
    assert acc.is_empty()
    assert acc.value() is None and acc.reference is None and len(acc) == 0

    # a failed first batch inside an explicit transaction is equally invisible
    acc.begin()
    with pytest.raises(GradientStructureError):
        acc.accumulate(np.ones(3))
    acc.rollback()
    assert acc.is_empty() and acc.reference is None

    # the accumulator is still usable and establishes a fresh reference
    acc.accumulate(sample_batch(1))
    assert len(acc) == 1
    assert_trees_equal(acc.value(), independent_sum([sample_batch(1)]))


def test_begin_commit_without_active_transaction_guarded():
    acc = GradientAccumulator()
    with pytest.raises(RuntimeError):
        acc.commit()
    with pytest.raises(RuntimeError):
        acc.rollback()


def test_keyboard_interrupt_does_not_commit_prefix(monkeypatch):
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))
    checkpoint = acc.value()

    # interrupt while staging a valid batch, after the checkpoint was taken
    def interrupting_merge(acc_node, batch_node, ref):
        raise KeyboardInterrupt

    monkeypatch.setattr("autograd.misc.gradient_accumulation._merge", interrupting_merge)
    with pytest.raises(KeyboardInterrupt):
        acc.accumulate(sample_batch(1))
    assert_trees_equal(acc.value(), checkpoint)
    assert not acc._in_transaction


# ---------------------------------------------------------------------------
# aliasing / identity: inputs untouched, failures leave no mutable alias
# ---------------------------------------------------------------------------


def test_input_batch_is_never_modified():
    batches = [sample_batch(i) for i in range(4)]
    originals = copy.deepcopy(batches)
    acc = GradientAccumulator()
    for batch in batches:
        acc.accumulate(batch)
    for batch, original in zip(batches, originals):
        assert_trees_equal(batch, original)


def test_no_storage_alias_with_inputs():
    batch = sample_batch(0)
    input_ids = {id(x) for x in leaves(batch)}
    acc = GradientAccumulator()
    acc.accumulate(batch)
    result = acc.value()
    # ndarray leaves must be distinct storage objects from the input arrays
    assert input_ids.isdisjoint({id(x) for x in leaves(result) if isinstance(x, np.ndarray)})

    # mutating an input leaf after accumulation cannot move the accumulator
    batch["encoder"][0][0, 0] = 1e9
    assert acc.value()["encoder"][0][0, 0] != 1e9


def test_failure_leaves_no_mutable_alias():
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))
    value_view = acc.value()

    with pytest.raises(GradientStructureError):
        acc.accumulate(bad_shape_batch())

    # the restored state is independent storage: mutating an old view and
    # re-reading leaves the accumulator unaffected, and vice versa.
    value_view["bias"][0] = 1234.0
    assert acc.value()["bias"][0] != 1234.0

    fresh = acc.value()
    fresh["bias"][0] = 4321.0
    assert acc.value()["bias"][0] != 4321.0


def test_value_returns_independent_copy_each_time():
    acc = GradientAccumulator()
    acc.accumulate(sample_batch(0))
    first = acc.value()
    second = acc.value()
    assert {id(x) for x in leaves(first) if isinstance(x, np.ndarray)}.isdisjoint(
        {id(x) for x in leaves(second) if isinstance(x, np.ndarray)}
    )


def test_repeated_merge_rule_is_vector_addition():
    # repeated keys cannot occur in a dict; the sanctioned merge rule is the
    # vspace add, so three identical batches equal three times one batch.
    batches = [sample_batch(7) for _ in range(3)]
    result = accumulate_gradients(copy.deepcopy(b) for b in batches)
    single = batches[0]
    for got, one in zip(leaves(result), leaves(single)):
        assert np.allclose(got, 3 * np.asarray(one))
