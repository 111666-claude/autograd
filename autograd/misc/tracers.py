import threading
from functools import partial
from itertools import repeat

from autograd.tracer import Node, trace
from autograd.util import subvals, toposort
from autograd.wrap_util import wraps


class ConstGraphNode(Node):
    __slots__ = ["parents", "partial_fun"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        args = subvals(args, zip(parent_argnums, repeat(None)))

        def partial_fun(partial_args):
            return fun(*subvals(args, zip(parent_argnums, partial_args)), **kwargs)

        self.parents = parents
        self.partial_fun = partial_fun

    def initialize_root(self):
        self.parents = []


def const_graph_unary(fun):
    graph = []
    # Keep the function until the one-time trace succeeds. Retaining it (rather
    # than popping it before tracing) means a failed or cancelled first call
    # leaves the cache empty and the function intact, so the next caller can
    # still build the graph.
    _fun = [fun]

    # See https://py-free-threading.github.io/porting/#locking
    # The graph is traced once and the immutable result is shared by every
    # thread. The lock serializes only the one-time fill and the hand-off to
    # replay; once the graph is published, callers hold the lock only long
    # enough to read the reference, so concurrent replays run in parallel.
    lock = threading.Lock()

    def replay(_graph, x):
        vals = {_graph[0]: x}
        for node in _graph[1:]:
            vals[node] = node.partial_fun([vals[p] for p in node.parents])
        return vals[node]

    def maybe_cached_fun(x):
        with lock:
            if not graph:
                start_node = ConstGraphNode.new_root()
                # The fill runs in this caller's own trace context, so a
                # failure or cancellation here cannot leak into another task.
                end_value, end_node = trace(start_node, _fun[0], x)
                if end_node is None:
                    raise ValueError("Output is independent of input")
                graph.append(list(toposort(end_node))[::-1])
                _fun[0] = None  # release the bound function
                return end_value
            _graph = graph[0]
        # Replay outside the lock: the graph is immutable, and each call builds
        # its own value map, so no node or intermediate value is shared.
        return replay(_graph, x)

    return maybe_cached_fun


def const_graph(fun, *args, **kwargs):
    partial_fun = partial(fun, *args, **kwargs)
    unary_fun = lambda args: partial_fun(*args)
    maybe_cached_unary_fun = const_graph_unary(unary_fun)

    @wraps(fun)
    def _fun(*args):
        return maybe_cached_unary_fun(args)

    return _fun


class FullGraphNode(Node):
    __slots__ = ["recipe", "value"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        self.value = value
        self.recipe = (fun, args, kwargs, zip(parent_argnums, parents))

    def initialize_root(self):
        self.value = None
        self.recipe = (lambda x: x, (), {}, [])


def full_graph(fun, *args, **kwargs):
    unary_fun = lambda args: fun(*args, **kwargs)
    start_node = FullGraphNode.new_root()
    _end_value, end_node = trace(start_node, unary_fun, args)
    return end_node
