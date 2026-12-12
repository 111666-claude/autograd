from functools import reduce
from itertools import count
from typing import ClassVar

from .tracer import Box, Node, getval, isbox, nodes_present, primitive, toposort, trace_structured
from .util import func, subval

# -------------------- reverse mode --------------------


def make_vjp(fun, x):
    start_node = VJPNode.new_root()
    end_value, end_nodes = trace_structured(start_node, fun, x)
    if _is_structured_output(end_nodes):
        # Structured outputs are matched leaf-by-leaf against the cotangent.
        # The mapping is built from this trace alone and validates on every
        # call, so no state (and no partial result) can survive a failed call
        # or leak into a later call with a different structure.
        cotangent_map = make_cotangent_map(end_nodes, end_value)
        output_nodes = flatten_nodes(end_nodes)
        if output_nodes:

            def vjp(g):
                return backward_pass_structured(cotangent_map(g), output_nodes)
        else:

            def vjp(g):
                # A structured output with no traced leaves is legal (e.g. an
                # empty container); its cotangent still has to be well formed.
                cotangent_map(g)
                return vspace(x).zeros()

    elif not nodes_present(end_nodes):
        # Preserve the historical plain-output path exactly.
        def vjp(g):
            return vspace(x).zeros()

    else:

        def vjp(g):
            return backward_pass(g, end_nodes)

    return vjp, end_value


def _is_structured_output(end_nodes):
    t = type(end_nodes)
    return t is dict or t is list or t is tuple


class StructuredOutputError(Exception):
    """Base class for errors raised while matching a cotangent to the output
    structure of a function differentiated with `make_vjp`."""


class StructureKeyError(StructuredOutputError, KeyError):
    """A cotangent container is missing a key present in the output."""


class StructureShapeError(StructuredOutputError, TypeError, ValueError):
    """A cotangent container does not match the output structure, or a leaf
    cotangent does not match its leaf value's shape/type."""


def _container_kind(value):
    """The plain container type of `value`, looking through a Box for
    higher-order traces.  Returns None for anything else."""
    t = type(value)
    if t is dict or t is list or t is tuple:
        return t
    if isbox(value):
        tv = type(getval(value))
        if tv is dict or tv is list or tv is tuple:
            return tv
    return None


def make_cotangent_map(end_nodes, end_value):
    """Builds a function mapping a user-supplied cotangent to a list of
    `(node, cotangent)` pairs, one per traced output leaf.

    The mapping walks the *output* structure captured by the trace and fails
    with a deterministic error if the supplied cotangent does not match it:
    missing/extra dict keys, mismatched container kinds, or leaf cotangents
    whose shape/type is not a valid cotangent for the corresponding output
    leaf.  Empty containers are retained rather than dropped, so every leaf
    keeps its position.  Nothing is cached between calls: the mapping is
    derived afresh from the trace that produced `end_nodes`, and `collect`
    runs on every invocation."""

    def collect(nodes, value, g):
        if isinstance(nodes, Node):
            _check_leaf_cotangent(value, g)
            return [(nodes, g)]
        if nodes is None:
            # This leaf does not depend on the input; its cotangent must
            # still be well formed, but contributes no gradient.
            _check_leaf_cotangent(value, g)
            return []
        if type(nodes) is dict:
            if _container_kind(g) is not dict:
                raise StructureShapeError(
                    f"Cotangent container {type(g).__name__} does not match output container dict"
                )
            missing = [key for key in nodes if key not in g]
            if missing:
                raise StructureKeyError(f"Cotangent dict is missing output keys {missing!r}")
            extra = [key for key in g if key not in nodes]
            if extra:
                raise StructureKeyError(f"Cotangent dict has unknown keys {extra!r}")
            pairs = []
            for key in nodes:
                pairs.extend(collect(nodes[key], value[key], g[key]))
            return pairs
        if type(nodes) is list or type(nodes) is tuple:
            g_kind = _container_kind(g)
            if g_kind is not type(nodes):
                raise StructureShapeError(
                    f"Cotangent container {type(getval(g)).__name__} does not match output container "
                    f"{type(nodes).__name__}"
                )
            if len(g) != len(nodes):
                raise StructureShapeError(
                    f"Cotangent sequence has length {len(g)}, output has length {len(nodes)}"
                )
            pairs = []
            for i, node in enumerate(nodes):
                pairs.extend(collect(node, value[i], g[i]))
            return pairs
        raise StructureShapeError(f"Unsupported output structure element {nodes!r}")

    def cotangent_map(g):
        return collect(end_nodes, end_value, g)

    return cotangent_map


def _check_leaf_cotangent(value, g):
    if isbox(value) or isbox(g) or type(g) in sparse_object_types:
        # Boxed output leaves (autograd.builtins containers, LAPACK result
        # tuples, ...) have their own VJPs which interpret the cotangent, and
        # a boxed cotangent can only arise from a higher-order trace.
        return
    if type(g) is dict or type(g) is list or type(g) is tuple:
        raise StructureShapeError(
            f"Cotangent {type(g).__name__} does not match scalar/array output leaf {value!r}"
        )
    try:
        value_shape = vspace(value).shape
    except (TypeError, AttributeError):
        # The output leaf is not something with a vector space (e.g. an
        # independent non-numeric value); there is no shape to check against.
        return
    try:
        g_shape = vspace(g).shape
    except (TypeError, AttributeError) as err:
        raise StructureShapeError(f"Invalid cotangent leaf {g!r}") from err
    if value_shape != g_shape:
        raise StructureShapeError(
            f"Cotangent leaf has shape {g_shape}, expected {value_shape} for output leaf {value!r}"
        )


def backward_pass(g, end_node):
    outgrads = {end_node: (g, False)}
    for node in toposort(end_node):
        outgrad = outgrads.pop(node)
        ingrads = node.vjp(outgrad[0])
        for parent, ingrad in zip(node.parents, ingrads):
            outgrads[parent] = add_outgrads(outgrads.get(parent), ingrad)
    return outgrad[0]


def backward_pass_structured(pairs, output_nodes):
    outgrads = {}
    for node, g in pairs:
        outgrads[node] = add_outgrads(outgrads.get(node), g)
    visited = False
    for node in toposort_outputs(output_nodes):
        visited = True
        try:
            outgrad = outgrads.pop(node)
        except KeyError:
            raise RuntimeError(f"No cotangent reached output node {node!r}") from None
        ingrads = node.vjp(outgrad[0])
        for parent, ingrad in zip(node.parents, ingrads):
            outgrads[parent] = add_outgrads(outgrads.get(parent), ingrad)
    assert visited, "structured backward pass requires at least one output node"
    return outgrad[0]


def flatten_nodes(nodes):
    """Flattens a node structure (as produced by `trace_structured`) into a
    flat list of traced nodes, dropping independent leaves and preserving the
    relative order of traced leaves."""
    if isinstance(nodes, Node):
        return [nodes]
    if nodes is None:
        return []
    if type(nodes) is dict:
        found = []
        for node in nodes.values():
            found.extend(flatten_nodes(node))
        return found
    found = []
    for node in nodes:
        found.extend(flatten_nodes(node))
    return found


def toposort_outputs(output_nodes):
    """Yields every traced output node exactly once, in dependency order.

    The outputs may share subgraphs (or even be the same node several times),
    so we wrap them in a synthetic `EndNode` whose parents are the outputs and
    let the regular toposort visit each node once.  The synthetic node itself
    is skipped."""
    sink = EndNode(output_nodes)
    for node in toposort(sink):
        if node is not sink:
            yield node


class EndNode(Node):
    """Synthetic node whose parents are the traced output nodes, so that the
    shared graph behind several outputs is visited in a valid order.  Its VJP
    is never computed."""

    __slots__ = ["parents"]

    def __init__(self, nodes):
        self.parents = tuple(nodes)

    def initialize_root(self):
        self.parents = ()


class VJPNode(Node):
    __slots__ = ["parents", "vjp"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        self.parents = parents
        try:
            vjpmaker = primitive_vjps[fun]
        except KeyError:
            fun_name = getattr(fun, "__name__", fun)
            raise NotImplementedError(f"VJP of {fun_name} wrt argnums {parent_argnums} not defined")
        self.vjp = vjpmaker(parent_argnums, value, args, kwargs)

    def initialize_root(self):
        self.parents = []
        self.vjp = lambda g: ()


primitive_vjps = {}


def defvjp_argnums(fun, vjpmaker):
    primitive_vjps[fun] = vjpmaker


def defvjp_argnum(fun, vjpmaker):
    def vjp_argnums(argnums, *args):
        vjps = [vjpmaker(argnum, *args) for argnum in argnums]
        return lambda g: (vjp(g) for vjp in vjps)

    defvjp_argnums(fun, vjp_argnums)


def defvjp(fun, *vjpmakers, **kwargs):
    argnums = kwargs.get("argnums", count())
    vjps_dict = {
        argnum: translate_vjp(vjpmaker, fun, argnum) for argnum, vjpmaker in zip(argnums, vjpmakers)
    }

    def vjp_argnums(argnums, ans, args, kwargs):
        L = len(argnums)
        # These first two cases are just optimizations
        if L == 1:
            argnum = argnums[0]
            try:
                vjpfun = vjps_dict[argnum]
            except KeyError:
                raise NotImplementedError(f"VJP of {fun.__name__} wrt argnum 0 not defined")
            vjp = vjpfun(ans, *args, **kwargs)
            return lambda g: (vjp(g),)
        elif L == 2:
            argnum_0, argnum_1 = argnums
            try:
                vjp_0_fun = vjps_dict[argnum_0]
                vjp_1_fun = vjps_dict[argnum_1]
            except KeyError:
                raise NotImplementedError(f"VJP of {fun.__name__} wrt argnums 0, 1 not defined")
            vjp_0 = vjp_0_fun(ans, *args, **kwargs)
            vjp_1 = vjp_1_fun(ans, *args, **kwargs)
            return lambda g: (vjp_0(g), vjp_1(g))
        else:
            vjps = [vjps_dict[argnum](ans, *args, **kwargs) for argnum in argnums]
            return lambda g: (vjp(g) for vjp in vjps)

    defvjp_argnums(fun, vjp_argnums)


def translate_vjp(vjpfun, fun, argnum):
    if vjpfun is None:
        return lambda ans, *args, **kwargs: lambda g: vspace(args[argnum]).zeros()
    elif callable(vjpfun):
        return vjpfun
    else:
        raise TypeError(f"Bad VJP '{vjpfun}' for '{fun.__name__}'")


# -------------------- forward mode --------------------


def make_jvp(fun, x):
    def jvp(g):
        start_node = JVPNode.new_root(g)
        end_value, end_nodes = trace_structured(start_node, fun, x)
        if _is_structured_output(end_nodes):
            values = _map_output_tree(
                lambda node, value: vspace(value).zeros() if node is None else node.g,
                end_nodes,
                end_value,
            )
            return end_value, values
        if end_nodes is None:
            return end_value, vspace(end_value).zeros()
        else:
            return end_value, end_nodes.g

    return jvp


def _map_output_tree(f, nodes, values):
    """Applies `f(node, value)` to every leaf of a structure produced by
    `trace_structured`, mirroring the container structure (including empty
    containers)."""
    if isinstance(nodes, Node) or nodes is None:
        return f(nodes, values)
    if type(nodes) is dict:
        return {key: _map_output_tree(f, nodes[key], values[key]) for key in nodes}
    if type(nodes) is list:
        return [_map_output_tree(f, node, value) for node, value in zip(nodes, values)]
    return tuple(_map_output_tree(f, node, value) for node, value in zip(nodes, values))


class JVPNode(Node):
    __slots__ = ["g"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        parent_gs = [parent.g for parent in parents]
        try:
            jvpmaker = primitive_jvps[fun]
        except KeyError:
            name = getattr(fun, "__name__", fun)
            raise NotImplementedError(f"JVP of {name} wrt argnums {parent_argnums} not defined")
        self.g = jvpmaker(parent_argnums, parent_gs, value, args, kwargs)

    def initialize_root(self, g):
        self.g = g


primitive_jvps = {}


def defjvp_argnums(fun, jvpmaker):
    primitive_jvps[fun] = jvpmaker


def defjvp_argnum(fun, jvpmaker):
    def jvp_argnums(argnums, gs, ans, args, kwargs):
        return sum_outgrads(jvpmaker(argnum, g, ans, args, kwargs) for argnum, g in zip(argnums, gs))

    defjvp_argnums(fun, jvp_argnums)


def defjvp(fun, *jvpfuns, **kwargs):
    argnums = kwargs.get("argnums", count())
    jvps_dict = {argnum: translate_jvp(jvpfun, fun, argnum) for argnum, jvpfun in zip(argnums, jvpfuns)}

    def jvp_argnums(argnums, gs, ans, args, kwargs):
        return sum_outgrads(jvps_dict[argnum](g, ans, *args, **kwargs) for argnum, g in zip(argnums, gs))

    defjvp_argnums(fun, jvp_argnums)


def translate_jvp(jvpfun, fun, argnum):
    if jvpfun is None:
        return lambda g, ans, *a, **k: vspace(ans).zeros()
    elif jvpfun == "same":
        return lambda g, ans, *args, **kwargs: fun(*subval(args, argnum, g), **kwargs)
    elif callable(jvpfun):
        return jvpfun
    else:
        raise TypeError(f"Bad JVP '{jvpfun}' for '{fun.__name__}'")


def def_linear(fun):
    """Flags that a function is linear wrt all args"""
    defjvp_argnum(fun, lambda argnum, g, ans, args, kwargs: fun(*subval(args, argnum, g), **kwargs))


# -------------------- vector behavior --------------------


def add_outgrads(prev_g_flagged, g):
    sparse = type(g) in sparse_object_types
    if prev_g_flagged:
        vs = vspace(g)
        prev_g, mutable = prev_g_flagged
        if mutable:
            if sparse:
                return sparse_add(vs, prev_g, g), True
            else:
                return vs.mut_add(prev_g, g), True
        else:
            if sparse:
                prev_g_mutable = vs.mut_add(None, prev_g)
                return sparse_add(vs, prev_g_mutable, g), True
            else:
                return vs.add(prev_g, g), True
    else:
        if sparse:
            return sparse_add(vspace(g), None, g), True
        else:
            return g, False


def sum_outgrads(gs):
    return reduce(add_outgrads, gs, None)[0]


@primitive
def sparse_add(vs, x_prev, x_new):
    x_prev = x_prev if x_prev is not None else vs.zeros()
    return x_new.mut_add(x_prev)


class VSpace:
    __slots__ = []
    mappings: ClassVar[dict] = {}
    iscomplex = False

    def __init__(self, value):
        pass

    def zeros(self):
        assert False, repr(self)

    def ones(self):
        assert False, repr(self)

    def standard_basis(self):
        assert False, repr(self)

    def randn(self):
        assert False, repr(self)

    @primitive
    def mut_add(self, x_prev, x_new):
        x_prev = x_prev if x_prev is not None else self.zeros()
        return self._mut_add(x_prev, x_new)

    @primitive
    def add(self, x_prev, x_new):
        return self._add(x_prev, x_new)

    @primitive
    def scalar_mul(self, x, a):
        return self._scalar_mul(x, a)

    @primitive
    def inner_prod(self, x, y):
        return self._inner_prod(x, y)

    @primitive
    def covector(self, x):
        return self._covector(x)

    def _add(self, x, y):
        return x + y

    def _mut_add(self, x, y):
        x += y
        return x

    def _scalar_mul(self, x, a):
        return x * a

    def _inner_prod(self, x, y):
        assert False

    def _covector(self, x):
        return x

    def __eq__(self, other):
        return type(self) == type(other) and self.__dict__ == other.__dict__

    def __repr__(self):
        return f"{type(self).__name__}_{self.__dict__}"

    @classmethod
    def register(cls, value_type, vspace_maker=None):
        if vspace_maker:
            VSpace.mappings[value_type] = vspace_maker
        else:
            VSpace.mappings[value_type] = cls


def vspace(value):
    try:
        return VSpace.mappings[type(value)](value)
    except KeyError:
        if isbox(value):
            return vspace(getval(value))
        else:
            raise TypeError(
                f"Can't find vector space for value {value} of type {type(value)}. Valid types are {VSpace.mappings.keys()}"
            )


class SparseBox(Box):
    __slots__ = []


class SparseObject:
    __slots__ = ["mut_add", "vs"]

    def __init__(self, vs, mut_add):
        self.vs = vs
        self.mut_add = mut_add


VSpace.register(SparseObject, lambda x: x.vs)
SparseBox.register(SparseObject)
sparse_object_types = {SparseObject, SparseBox}

# -------------------- core reverse mode grads --------------------

identity_vjp = lambda argnums, *args: lambda g: g
defvjp(sparse_add, None, identity_vjp, identity_vjp)
defvjp(func(VSpace.add), None, identity_vjp, identity_vjp)
defvjp(func(VSpace.mut_add), None, identity_vjp, identity_vjp)
defvjp(
    func(VSpace.inner_prod),
    None,
    lambda ans, vs, x, y: lambda g: vs.covector(vs.scalar_mul(y, g)),
    lambda ans, vs, x, y: lambda g: vs.covector(vs.scalar_mul(x, g)),
)
defvjp(func(VSpace.covector), None, lambda ans, vs, x: lambda g: vs.covector(g))
defvjp(
    func(VSpace.scalar_mul),
    None,
    lambda ans, vs, x, a: lambda g: vs.covector(vs.scalar_mul(vs.covector(g), a)),
    lambda ans, vs, x, a: lambda g: vs.inner_prod(g, vs.covector(x)),
)

# -------------------- core forward mode grads --------------------

identity_jvp = lambda g, *args, **kwargs: g
defjvp(sparse_add, None, identity_jvp, identity_jvp)
defjvp(func(VSpace.mut_add), None, identity_jvp, identity_jvp)
defjvp(func(VSpace.add), None, identity_jvp, identity_jvp)
defjvp(func(VSpace.scalar_mul), None, "same", "same")
defjvp(func(VSpace.inner_prod), None, "same", "same")
defjvp(func(VSpace.covector), None, "same")

# -------------------- deprecation warnings -----------------------

import warnings

deprecated_defvjp_message = """
The {} method is deprecated. See the update guide and tutorial:
https://github.com/HIPS/autograd/blob/master/docs/updateguide.md
https://github.com/HIPS/autograd/blob/master/docs/tutorial.md"""


def deprecated_defvjp(primitive_fun):
    deprecation_msg = deprecated_defvjp_message.format("defvjp")
    vjpfuns = {}

    def defvjp_unstaged(vjpmaker, argnum=0):
        warnings.warn(deprecation_msg)

        def staged_vjpmaker(ans, *args, **kwargs):
            def vjp(g):
                vs, gvs = vspace(args[argnum]), vspace(g)
                return vjpmaker(g, ans, vs, gvs, *args, **kwargs)

            return vjp

        vjpfuns[argnum] = staged_vjpmaker
        argnums, vjpmakers = zip(*[(argnum, vjpfuns[argnum]) for argnum in sorted(vjpfuns.keys())])
        defvjp(primitive_fun, *vjpmakers, argnums=argnums)

    return defvjp_unstaged


def deprecated_defvjp_is_zero(primitive_fun):
    deprecation_msg = deprecated_defvjp_message.format("defvjp_is_zero")
    zero_vjps = [set()]

    def defvjp_is_zero(argnums=(0,)):
        warnings.warn(deprecation_msg)
        zero_vjps[0] |= set(argnums)
        nones = [None] * len(zero_vjps[0])
        defvjp(primitive_fun, *nones, argnums=sorted(zero_vjps[0]))

    return defvjp_is_zero


def deprecated_defgrad(primitive_fun):
    deprecation_msg = deprecated_defvjp_message.format("defgrad")
    gradfuns = {}

    def defgrad(gradfun, argnum=0):
        warnings.warn(deprecation_msg)
        gradfuns[argnum] = gradfun
        argnums, vjpmakers = zip(*[(argnum, gradfuns[argnum]) for argnum in sorted(gradfuns.keys())])
        defvjp(primitive_fun, *vjpmakers, argnums=argnums)

    return defgrad


primitive_ = primitive


def primitive_with_deprecation_warnings(f_raw):
    f_wrapped = primitive_(f_raw)
    f_wrapped.defvjp = deprecated_defvjp(f_wrapped)
    f_wrapped.defvjp_is_zero = deprecated_defvjp_is_zero(f_wrapped)
    f_wrapped.defgrad = deprecated_defgrad(f_wrapped)
    return f_wrapped


primitive = primitive_with_deprecation_warnings
