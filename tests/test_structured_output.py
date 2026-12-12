"""Tests for structured (dict/list/tuple) outputs and the cotangent mapping
built by `make_vjp`.

Covers the two acceptance gates:
1. functional correctness and compatibility: structured outputs agree with
   per-leaf reference gradients, plain array outputs are unchanged;
2. state lifecycle: a failed cotangent never commits a partial result and no
   cotangent map is reused across calls or across output structures.
"""

import warnings

import numpy as onp
import pytest

import autograd.numpy as np
import autograd.numpy.random as npr
from autograd import grad, jacobian, value_and_grad
from autograd.builtins import dict as ag_dict
from autograd.builtins import list as ag_list
from autograd.builtins import tuple as ag_tuple
from autograd.core import (
    StructuredOutputError,
    StructureKeyError,
    StructureShapeError,
    make_jvp,
    make_vjp,
    vspace,
)

npr.seed(0)


def _nested(x):
    return {
        "a": (x, np.array(x)),
        "b": [x * 2, {"c": x * 3, "empty": []}],
        "loose": [],
        "z": np.sum(x),
    }


def _nested_cotangent():
    return {
        "a": (np.ones(2), np.ones(2)),
        "b": [np.ones(2), {"c": np.ones(2), "empty": []}],
        "loose": [],
        "z": 1.0,
    }


def _reference(x):
    return (
        np.sum(_nested(x)["a"][0])
        + np.sum(_nested(x)["a"][1])
        + np.sum(_nested(x)["b"][0])
        + np.sum(_nested(x)["b"][1]["c"])
        + np.sum(_nested(x)["z"])
    )


def test_structured_output_matches_reference():
    x = np.array([1.0, 2.0])
    vjp, _ = make_vjp(_nested, x)
    assert np.allclose(vjp(_nested_cotangent()), grad(_reference)(x))


def test_structured_output_per_leaf_consistent():
    """One structured call equals the sum of independent per-leaf gradients."""
    x = np.array([1.0, 2.0])

    def leaf_a0(x):
        return np.sum(_nested(x)["a"][0])

    def leaf_c(x):
        return np.sum(_nested(x)["b"][1]["c"])

    vjp, _ = make_vjp(_nested, x)
    cot = _nested_cotangent()
    cot["a"] = (np.ones(2), np.zeros(2))
    cot["b"] = [np.zeros(2), {"c": np.zeros(2), "empty": []}]
    cot["z"] = 0.0
    assert np.allclose(vjp(cot), grad(leaf_a0)(x))

    cot = _nested_cotangent()
    cot["a"] = (np.zeros(2), np.zeros(2))
    cot["b"] = [np.zeros(2), {"c": np.ones(2), "empty": []}]
    cot["z"] = 0.0
    assert np.allclose(vjp(cot), grad(leaf_c)(x))


def test_empty_containers_keep_position():
    def fun(x):
        return {"empty": [], "pair": (x, x), "none": {}}

    vjp, ans = make_vjp(fun, 1.0)
    assert ans["empty"] == [] and ans["none"] == {}
    # An empty container at the front and middle must still be accepted, and
    # the traced leaves must keep their positions.
    assert vjp({"empty": [], "pair": (1.0, 1.0), "none": {}}) == 2.0


def test_empty_container_only_returns_zero_gradient():
    def fun(x):
        return {"empty": []}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vjp, ans = make_vjp(fun, 1.0)
    assert ans == {"empty": []}
    assert vjp({"empty": []}) == 0.0


def test_zero_dim_and_scalar_leaves():
    def fun(x):
        return {"scalar": x, "zerodim": np.array(x), "arr": x * np.ones((2, 3))}

    vjp, ans = make_vjp(fun, 1.0)
    assert onp.shape(ans["zerodim"]) == ()
    assert np.allclose(vjp({"scalar": 1.0, "zerodim": np.array(1.0), "arr": np.ones((2, 3))}), 8.0)


def test_repeated_leaves_accumulate():
    def fun(x):
        y = x * 2
        return {"a": y, "b": [y, y], "c": (y, y)}

    vjp, _ = make_vjp(fun, 1.0)
    assert vjp({"a": 1.0, "b": [1.0, 1.0], "c": (1.0, 1.0)}) == 10.0


def test_broadcast_tensor_output():
    def fun(x):
        return {"t": x * np.ones((2, 3))}

    vjp, _ = make_vjp(fun, 1.0)
    assert vjp({"t": np.ones((2, 3))}) == 6.0


def test_higher_order_shapes_and_values_stable():
    def fun(x):
        return {"u": x**2, "v": (np.sin(x), [x**3])}

    weights = {"u": 0.7, "v": (1.3, [2.1])}

    def fold(x):
        vjp, _ = make_vjp(fun, x)
        return vjp(weights)

    def reference(x):
        return weights["u"] * x**2 + weights["v"][0] * np.sin(x) + weights["v"][1][0] * x**3

    for x in (0.3, 1.2, -0.7):
        # `fold` returns the gradient of `reference`, so compare equal orders.
        fns = [fold, grad(fold), grad(grad(fold)), grad(grad(grad(fold)))]
        refs = [
            grad(reference),
            grad(grad(reference)),
            grad(grad(grad(reference))),
            grad(grad(grad(grad(reference)))),
        ]
        for fn, ref in zip(fns, refs):
            got, want = fn(x), ref(x)
            assert onp.shape(got) == onp.shape(want)
            assert np.allclose(got, want)


def test_missing_and_unknown_keys_are_deterministic_errors():
    def fun(x):
        return {"a": x, "b": x}

    vjp, _ = make_vjp(fun, 1.0)
    with pytest.raises(StructureKeyError):
        vjp({"a": 1.0})
    with pytest.raises(StructureKeyError):
        vjp({"a": 1.0, "b": 1.0, "c": 1.0})
    # The error type is also a KeyError, for callers that expect that.
    assert issubclass(StructureKeyError, KeyError)
    assert issubclass(StructureKeyError, StructuredOutputError)


def test_container_kind_and_length_mismatch_are_errors():
    def fun(x):
        return {"a": x, "b": [x, x]}

    vjp, _ = make_vjp(fun, 1.0)
    with pytest.raises(StructureShapeError):
        vjp({"a": 1.0, "b": (1.0, 1.0)})
    with pytest.raises(StructureShapeError):
        vjp({"a": 1.0, "b": [1.0]})
    with pytest.raises(StructureShapeError):
        vjp({"a": 1.0, "b": [1.0, 1.0, 1.0]})


def test_leaf_shape_mismatch_is_error():
    def fun(x):
        return {"a": x}

    vjp, _ = make_vjp(fun, np.ones(3))
    with pytest.raises(StructureShapeError):
        vjp({"a": np.ones(2)})
    assert np.allclose(vjp({"a": np.ones(3)}), np.ones(3))


def _failing_primitive():
    from autograd.extend import defvjp, primitive

    @primitive
    def explode(x):
        return x * 2.0

    def bad_vjp(ans, x):
        def vjp(g):
            raise RuntimeError("deliberate backward failure")

        return vjp

    defvjp(explode, bad_vjp)
    return explode


def test_failure_does_not_commit_partial_cotangent():
    explode = _failing_primitive()

    def fun(x):
        return {"a": x * 3.0, "b": explode(x)}

    vjp, _ = make_vjp(fun, 1.0)

    # The first leaf's backward VJP runs and raises; nothing may be returned.
    with pytest.raises(RuntimeError, match="deliberate backward failure"):
        vjp({"a": 1.0, "b": 1.0})

    # A subsequent, correct structure on a clean trace still works.
    def clean(x):
        return {"a": x * 3.0}

    vjp_clean, _ = make_vjp(clean, 1.0)
    assert vjp_clean({"a": 1.0}) == 3.0


def test_failure_does_not_publish_partial_result():
    explode = _failing_primitive()

    def fun(x):
        return {"a": x, "b": explode(x)}

    vjp, _ = make_vjp(fun, 1.0)
    # A failed call must raise rather than return the "a" contribution alone.
    with pytest.raises(RuntimeError):
        (vjp({"a": 1.0, "b": 1.0}))

    # And retrying with the same cotangent fails the same way, deterministically.
    with pytest.raises(RuntimeError):
        (vjp({"a": 1.0, "b": 1.0}))


def test_cross_call_structures_are_isolated():
    def fun(x):
        return {"a": x} if x > 0 else [x, x]

    vjp_pos, _ = make_vjp(fun, 1.0)
    vjp_neg, _ = make_vjp(fun, -1.0)

    assert vjp_pos({"a": 2.0}) == 2.0
    with pytest.raises(StructureShapeError):
        vjp_pos([2.0, 2.0])
    assert vjp_neg([2.0, 3.0]) == 5.0
    with pytest.raises(StructureShapeError):
        vjp_neg({"a": 2.0})

    # A failed call does not poison either mapping.
    assert vjp_pos({"a": 5.0}) == 5.0
    assert vjp_neg([1.0, 1.0]) == 2.0


def test_repeated_calls_do_not_reuse_cotangents():
    def fun(x):
        return {"a": x * 2, "b": (np.sum(x), [x * 3])}

    x = np.array([1.0, 2.0, 3.0])
    vjp, _ = make_vjp(fun, x)
    cot = {"a": np.ones(3), "b": (1.0, [np.ones(3)])}
    first, second, third = vjp(cot), vjp(cot), vjp(cot)
    assert np.allclose(first, second) and np.allclose(second, third)
    assert onp.shape(first) == onp.shape(second) == onp.shape(third) == (3,)

    zero = {"a": np.zeros(3), "b": (0.0, [np.zeros(3)])}
    assert np.allclose(vjp(zero), np.zeros(3))
    assert np.allclose(vjp(cot), first)


def test_forward_mode_structured_output():
    def fun(x):
        return {"a": x * 2, "b": (np.sin(x), [x**3]), "empty": []}

    val, tangent = make_jvp(fun, 1.3)(1.0)
    assert np.allclose(val["a"], 2.6)
    assert np.allclose(tangent["a"], 2.0)
    assert np.allclose(tangent["b"][0], np.cos(1.3))
    assert np.allclose(tangent["b"][1][0], 3 * 1.3**2)
    assert tangent["empty"] == [] and val["empty"] == []


def test_forward_mode_structured_output_independent():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value, tangent = make_jvp(lambda x: {"a": 1.0, "empty": []}, 1.0)(1.0)
    assert value == {"a": 1.0, "empty": []}
    assert tangent["a"] == 0.0 and tangent["empty"] == []


def test_plain_array_path_unchanged():
    def fun(x):
        return np.array([x * 2, np.sin(x)])

    assert np.allclose(jacobian(fun)(1.0), [2.0, np.cos(1.0)])
    vjp, ans = make_vjp(fun, 1.0)
    assert np.allclose(vjp(np.array([1.0, 1.0])), 2.0 + np.cos(1.0))
    assert onp.shape(ans) == (2,)


def test_plain_scalar_path_unchanged():
    vjp, ans = make_vjp(lambda x: x**3, 2.0)
    assert vjp(1.0) == 12.0
    assert ans == 8.0


def test_high_level_operators_accept_structured_output():
    def fun(x):
        return {"a": x**2}

    assert grad(fun)(3.0) == 6.0
    value, g = value_and_grad(fun)(3.0)
    assert value == {"a": 9.0} and g == 6.0

    vjp, _ = make_vjp(fun, 3.0)
    vspace_of_grad = vspace(vjp({"a": 1.0}))
    assert vspace_of_grad.shape == ()


def test_builtins_container_outputs_still_work():
    vjp, _ = make_vjp(lambda x: ag_tuple((x * 2, x * 3)), 1.0)
    assert vjp((2.0, 3.0)) == 13.0
    vjp, _ = make_vjp(lambda x: ag_list([x * 2, x * 3]), 1.0)
    assert vjp([2.0, 3.0]) == 13.0
    vjp, _ = make_vjp(lambda x: ag_dict({"a": x * 2}), 1.0)
    assert vjp({"a": 2.0}) == 4.0
