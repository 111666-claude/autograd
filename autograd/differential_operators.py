"""Convenience functions built on top of `make_vjp`."""

import functools
from array import array
from collections import OrderedDict
from itertools import islice

try:
    from inspect import getfullargspec as _getargspec  # Python 3
except ImportError:
    from inspect import getargspec as _getargspec  # Python 2
import warnings

import numpy as _numpy

import autograd.numpy as np

from .builtins import tuple as atuple
from .core import make_jvp as _make_jvp
from .core import make_vjp as _make_vjp
from .extend import defvjp_argnum, primitive, vspace
from .util import subvals
from .wrap_util import unary_to_nary

make_vjp = unary_to_nary(_make_vjp)
make_jvp = unary_to_nary(_make_jvp)

# Fixed default block size for the chunked Jacobian. A block is only a
# cancellation/checkpointing and completion-accounting unit: every row is
# written directly into the pre-allocated output at its canonical flat index,
# so at most one output basis vector and one gradient row are ever alive at the
# same time and the auxiliary working memory stays bounded regardless of this
# value (see ChunkedJacobian). The value is fixed on purpose: chunk boundaries
# never affect the result or the order of the per-row computations.
JACOBIAN_CHUNK_SIZE = 4

_UNSET = object()


def _token_is_cancelled(token):
    """Cooperatively probe a cancellation request.

    Accepts a `CancellationToken`, a plain bool, a `threading.Event`-like
    object (`is_set`/`is_cancelled`), an object exposing a `cancelled` flag
    (attribute, property or zero-argument callable), or a zero-argument
    callable returning a truthy value. `None` means "no cancellation". A
    sequence of tokens is treated as an OR-combination.
    """
    if token is None:
        return False
    if isinstance(token, (tuple, list, frozenset, set)):
        return any(_token_is_cancelled(t) for t in token)
    if isinstance(token, bool):
        return token
    flag = getattr(token, "cancelled", None)
    if callable(flag):
        try:
            return bool(flag())
        except TypeError:
            return bool(flag)
    if flag is not None:
        return bool(flag)
    for method_name in ("is_cancelled", "is_set"):
        method = getattr(token, method_name, None)
        if callable(method):
            return bool(method())
    if callable(token):
        return bool(token())
    return False


@unary_to_nary
def grad(fun, x):
    """
    Returns a function which computes the gradient of `fun` with respect to
    positional argument number `argnum`. The returned function takes the same
    arguments as `fun`, but returns the gradient instead. The function `fun`
    should be scalar-valued. The gradient has the same type as the argument."""
    vjp, ans = _make_vjp(fun, x)
    if not vspace(ans).size == 1:
        raise TypeError(
            "Grad only applies to real scalar-output functions. "
            "Try jacobian, elementwise_grad or holomorphic_grad."
        )
    return vjp(vspace(ans).ones())


@unary_to_nary
def elementwise_grad(fun, x):
    """
    Returns a function that computes the sum of each column of the Jacobian of
    `fun`, in one pass. If the Jacobian is diagonal, then this is the diagonal
    of the Jacobian.
    """
    vjp, ans = _make_vjp(fun, x)
    if vspace(ans).iscomplex:
        raise TypeError("Elementwise_grad only applies to real-output functions.")
    return vjp(vspace(ans).ones())


@unary_to_nary
def deriv(fun, x):
    return _make_jvp(fun, x)(vspace(x).ones())[1]


@unary_to_nary
def jacobian(fun, x):
    """
    Returns a function which computes the Jacobian of `fun` with respect to
    positional argument number `argnum`, which must be a scalar or array. Unlike
    `grad` it is not restricted to scalar-output functions, but also it cannot
    take derivatives with respect to some argument types (like lists or dicts).
    If the input to `fun` has shape (in1, in2, ...) and the output has shape
    (out1, out2, ...) then the Jacobian has shape (out1, out2, ..., in1, in2, ...).
    """
    vjp, ans = _make_vjp(fun, x)
    ans_vspace = vspace(ans)
    jacobian_shape = ans_vspace.shape + vspace(x).shape
    grads = map(vjp, ans_vspace.standard_basis())
    return np.reshape(np.stack(grads), jacobian_shape)


class JacobianCancelled(Exception):
    """Raised when a chunked Jacobian computation is cancelled through its
    cancellation token. The partially built state, containing only fully
    verified rows, remains attached as `state` and can be resumed."""

    def __init__(self, state):
        self.state = state
        self.verified_count = state.verified_count
        super().__init__(
            f"Chunked Jacobian cancelled after {state.verified_count} of {state.n_rows} verified rows."
        )

    @property
    def partial_rows(self):
        """Mapping of verified canonical row indices to their row views."""
        return self.state.partial_result()

    def partial_jacobian(self):
        """Reshaped output storage; rows that were not verified are zero."""
        return self.state.partial_matrix()


# Descriptive alias for callers that prefer the feature-qualified name.
ChunkedJacobianCancelled = JacobianCancelled


class CancellationToken:
    """Cooperative cancellation flag. Set `cancelled` to True (or call
    `cancel()`) to request a chunked computation to stop at the next safe
    point: the current row is allowed to finish, and a chunk is published
    only once all of its rows are verified, so only verified work is retained."""

    __slots__ = ("cancelled",)

    def __init__(self, cancelled=False):
        self.cancelled = bool(cancelled)

    def cancel(self):
        self.cancelled = True

    def reset(self):
        self.cancelled = False

    def is_cancelled(self):
        return self.cancelled

    def __bool__(self):
        return self.cancelled


class ChunkedJacobian:
    """Chunked, cancellable Jacobian.

    The full Jacobian is pre-allocated once as output storage and filled one
    row at a time. Rows are produced lazily from single basis vectors of the
    output vector space (in the same canonical order used by the one-shot
    `jacobian`), so at most one basis vector and one gradient row are alive
    simultaneously: the chunk machinery's auxiliary working memory is O(one
    row plus bookkeeping) and never scales with the number of basis vectors or
    chunks.

    Chunks serve only as cancellation checkpoints and completion accounting.
    Every row is written at its canonical flat index, so the order in which
    blocks are run (including arbitrary permutations) and the chosen chunk
    boundaries cannot change the matrix or the per-row computation order. A
    chunk is published only after all of its rows have been verified; a
    cancellation observed before a row leaves that row uncomputed. Rows that
    did finish are marked verified and are skipped on resume, so no row is
    ever computed twice. Completed chunk indices are handed out by
    `drain_completed` and consumed exactly once.
    """

    def __init__(self, fun, x, chunk_size=JACOBIAN_CHUNK_SIZE, token=None):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self._vjp, ans = _make_vjp(fun, x)
        self._x_vspace = vspace(x)
        self._ans_vspace = vspace(ans)
        self.jacobian_shape = self._ans_vspace.shape + self._x_vspace.shape
        self.n_rows = int(self._ans_vspace.size)
        self.row_width = int(self._x_vspace.size)
        self.chunk_size = int(chunk_size)
        self.n_chunks = (self.n_rows + self.chunk_size - 1) // self.chunk_size

        # Canonical basis geometry, used to materialize a single basis vector
        # directly (equivalent to the i-th yield of standard_basis()).
        self._ans_shape = getattr(self._ans_vspace, "shape", None)
        self._ans_dtype = getattr(self._ans_vspace, "dtype", None)
        self._ans_complex = bool(getattr(self._ans_vspace, "iscomplex", False))

        # Output storage (the delivered matrix), allocated once. It is not
        # auxiliary working memory; plain NumPy keeps its allocation site
        # independent of autograd's tracing wrapper.
        self._result = _numpy.zeros(self.n_rows * self.row_width, dtype=self._x_vspace.zeros().dtype)
        self._result_flat = self._result.ravel()
        # Canonical-position bookkeeping: which rows are verified, which
        # fully-verified chunks have been published, and a compact FIFO of
        # completed chunks waiting to be drained (4 bytes per chunk id).
        self._verified = bytearray(self.n_rows)
        self._chunk_published = bytearray(self.n_chunks)
        self._completed = array("I")
        # Optional token supplied at construction plus an internal token used
        # by state.cancel(); both are honoured by every run.
        self._external_token = token
        self._own_token = CancellationToken()
        self._cancelled = False

    # -- introspection -----------------------------------------------------

    @property
    def verified_count(self):
        return sum(self._verified)

    def is_verified(self, row_index):
        return bool(self._verified[row_index])

    def verified_row_indices(self):
        return [i for i in range(self.n_rows) if self._verified[i]]

    @property
    def is_complete(self):
        return self.verified_count == self.n_rows

    def chunk_bounds(self, chunk_index):
        """Canonical (start, stop) flat row range of a chunk."""
        start = chunk_index * self.chunk_size
        return start, min(start + self.chunk_size, self.n_rows)

    def remaining_chunks(self):
        """Chunk indices that still contain unverified rows, in canonical order."""
        return [b for b in range(self.n_chunks) if not self._chunk_published[b]]

    @property
    def completed(self):
        """Non-consuming snapshot of completed, not-yet-drained chunk indices."""
        return tuple(self._completed)

    def cancel(self):
        """Request cancellation via the state's internal token (useful when
        driving `run()` without an external token)."""
        self._own_token.cancel()

    def reset_cancellation(self):
        """Clear the state's internal cancellation request."""
        self._own_token.reset()

    # -- row / chunk computation ------------------------------------------

    def _basis_vector(self, row_index):
        # Materialize exactly the row_index-th vector of the canonical
        # standard basis (C-order ndindex enumeration), without retaining or
        # regenerating the preceding basis vectors.
        if self._ans_shape is not None and self._ans_dtype is not None:
            if not self._ans_complex:
                vect = _numpy.zeros(self._ans_shape, dtype=self._ans_dtype)
                vect[_numpy.unravel_index(row_index, self._ans_shape)] = 1
                return vect
            # ComplexArrayVSpace yields a real then an imaginary basis vector
            # for every flat output position.
            position, component = divmod(row_index, 2)
            vect = _numpy.zeros(self._ans_shape, dtype=self._ans_dtype)
            index = _numpy.unravel_index(position, self._ans_shape)
            vect[index] = 1.0 if component == 0 else 1.0j
            return vect
        # Fallback for exotic VSpaces: consume the same generator jacobian uses.
        return next(islice(self._ans_vspace.standard_basis(), row_index, None))

    def _compute_row(self, row_index):
        if self._verified[row_index]:
            return
        row = self._vjp(self._basis_vector(row_index))
        start = row_index * self.row_width
        self._result_flat[start : start + self.row_width] = _numpy.ravel(row)
        # Publish the row only after its VJP result has been written.
        self._verified[row_index] = 1

    def run_block(self, chunk_index, token=None):
        """Verify every unverified row of one chunk.

        Cancellation is checked before each row. A request observed at a row
        boundary stops the chunk before that row is computed; the chunk is not
        published and `None` is returned. Rows of an interrupted chunk that
        already finished remain marked verified and are skipped on resume.
        Returns the chunk index when it is fully verified, otherwise None.
        """
        if self._chunk_published[chunk_index]:
            return chunk_index
        start, stop = self.chunk_bounds(chunk_index)
        active_tokens = (token, self._own_token)
        for row_index in range(start, stop):
            if _token_is_cancelled(active_tokens):
                return None
            self._compute_row(row_index)
        self._chunk_published[chunk_index] = 1
        self._completed.append(chunk_index)
        return chunk_index

    def run(self, token=_UNSET, block_order=None):
        """Run all remaining chunks.

        On success returns the assembled Jacobian. On cancellation raises
        `JacobianCancelled`, whose `state` holds the verified rows.
        `block_order` is an iterable of chunk indices; because rows land at
        canonical indices it may be any permutation without changing the
        result. When `token` is omitted the token passed to the constructor
        (if any) and the state's internal token are honoured.
        """
        if token is _UNSET:
            token = self._external_token
        if _token_is_cancelled((token, self._own_token)):
            self._cancelled = True
            raise JacobianCancelled(self)
        if block_order is None:
            block_order = self.remaining_chunks()
        for chunk_index in block_order:
            if self.run_block(chunk_index, token) is None:
                self._cancelled = True
                raise JacobianCancelled(self)
        return self.result()

    def resume(self, token=None):
        """Continue after cancellation: verified rows are skipped, so no row
        is ever recomputed. Pass a fresh `CancellationToken` to arm another
        cancellation point; by default no new cancellation is requested."""
        return self.run(token=token)

    def iter_blocks(self, token=None, block_order=None):
        """Yield `(chunk_index, row_views)` as each chunk becomes verified.
        Raises `JacobianCancelled` if cancellation is observed."""
        order = self.remaining_chunks() if block_order is None else list(block_order)
        for chunk_index in order:
            if self.run_block(chunk_index, token) is None:
                raise JacobianCancelled(self)
            start, stop = self.chunk_bounds(chunk_index)
            rows = [
                self._result_flat[i * self.row_width : (i + 1) * self.row_width] for i in range(start, stop)
            ]
            yield chunk_index, rows

    # -- completion accounting --------------------------------------------

    def drain_completed(self):
        """Return and remove all completed-but-unconsumed chunk indices in
        completion order. Every completed chunk is handed out exactly once;
        a second call returns an empty list."""
        completed = list(self._completed)
        self._completed = array("I")
        return completed

    # -- outputs -----------------------------------------------------------

    def result(self):
        """Assemble the full Jacobian. Raises unless every row is verified."""
        if not self.is_complete:
            raise ValueError(f"Jacobian incomplete: {self.verified_count} of {self.n_rows} rows verified")
        return self._result.reshape(self.jacobian_shape)

    def partial_matrix(self):
        """The output storage reshaped to the Jacobian shape. Rows that have
        not been verified still contain zeros; use `partial_result` for the
        verified rows only."""
        return self._result.reshape(self.jacobian_shape)

    def partial_result(self):
        """Mapping of verified flat row indices to row views."""
        return {
            i: self._result_flat[i * self.row_width : (i + 1) * self.row_width]
            for i in range(self.n_rows)
            if self._verified[i]
        }


def _chunked_nary(fun, argnum, chunk_size, token, block_order):
    """Autograd-style n-ary wrapper for `chunked_jacobian`, mirroring
    `unary_to_nary` but threading chunk controls through."""

    @functools.wraps(fun)
    def nary_f(*args, **kwargs):
        # Per-call overrides of the chunk controls (popped so they are not
        # forwarded to the user function).
        call_chunk_size = kwargs.pop("chunk_size", chunk_size)
        call_token = kwargs.pop("token", token)
        call_block_order = kwargs.pop("block_order", block_order)

        def unary_f(x):
            if isinstance(argnum, int):
                subargs = subvals(args, [(argnum, x)])
            else:
                subargs = subvals(args, zip(argnum, x))
            return fun(*subargs, **kwargs)

        if isinstance(argnum, int):
            x = args[argnum]
        else:
            x = tuple(args[i] for i in argnum)
        state = ChunkedJacobian(unary_f, x, chunk_size=call_chunk_size)
        return state.run(token=call_token, block_order=call_block_order)

    return nary_f


def chunked_jacobian(
    fun,
    *args,
    argnum=0,
    chunk_size=JACOBIAN_CHUNK_SIZE,
    token=None,
    block_order=None,
):
    """Compute the Jacobian of `fun` in bounded-memory, cancellable chunks.

    Supported calling conventions::

        chunked_jacobian(fun)(x)                                  # autograd idiom
        chunked_jacobian(fun, chunk_size=4, token=tok)(x)         # options at factory
        chunked_jacobian(fun, x)                                  # direct call
        chunked_jacobian(fun, x, chunk_size=4, token=tok)        # direct with options
        chunked_jacobian(fun, argnum)(*args)                      # argnum convention

    On normal completion returns the assembled Jacobian, elementwise
    identical to `jacobian(fun)(x)` for every chunk size and block order.
    If `token` (a `CancellationToken`, or any cooperatively-cancellable
    token) is cancelled mid-computation, raises `JacobianCancelled`; its
    `.state` is a `ChunkedJacobian` retaining only verified rows, which can
    be continued with `state.resume()`. For block-level control construct
    `ChunkedJacobian(fun, x, ...)` directly.
    """
    if args:
        first = args[0]
        if isinstance(first, int) and not isinstance(first, bool):
            # chunked_jacobian(fun, argnum)(*args)
            return _chunked_nary(fun, first, chunk_size, token, block_order)
        # chunked_jacobian(fun, x[, ...]) — direct computation
        x = first
        state = ChunkedJacobian(fun, x, chunk_size=chunk_size, token=token)
        return state.run(block_order=block_order)
    # chunked_jacobian(fun)(x) — curried autograd-style entry
    return _chunked_nary(fun, argnum, chunk_size, token, block_order)


# Convenience aliases for alternative naming conventions used by callers.
jacobian_chunked = chunked_jacobian
chunk_jacobian = chunked_jacobian
CancelToken = CancellationToken
ChunkedJacobianRunner = ChunkedJacobian
JACOBIAN_BLOCK_SIZE = JACOBIAN_CHUNK_SIZE


@unary_to_nary
def holomorphic_grad(fun, x):
    if not vspace(x).iscomplex:
        warnings.warn("Input to holomorphic_grad is not complex")
    return grad(lambda x: np.real(fun(x)))(x)


def grad_named(fun, argname):
    """Takes gradients with respect to a named argument.
    Doesn't work on *args or **kwargs."""
    arg_index = _getargspec(fun).args.index(argname)
    return grad(fun, arg_index)


@unary_to_nary
def hessian(fun, x):
    "Returns a function that computes the exact Hessian."
    return jacobian(jacobian(fun))(x)


@unary_to_nary
def make_hvp(fun, x):
    """Builds a function for evaluating the Hessian-vector product at a point,
    which may be useful when evaluating many Hessian-vector products at the same
    point while caching the results of the forward pass."""
    return _make_vjp(grad(fun), x)


def hessian_tensor_product(fun, argnum=0):
    """Builds a function that returns the exact Hessian-tensor product.
    The returned function has arguments (*args, tensor, **kwargs), and for
    vectors takes roughly 4x as long to evaluate as the original function."""
    fun_grad = grad(fun, argnum)

    def vector_dot_grad(*args, **kwargs):
        args, vector = args[:-1], args[-1]
        return np.tensordot(fun_grad(*args, **kwargs), vector, np.ndim(vector))

    return grad(vector_dot_grad, argnum)


hessian_vector_product = hessian_tensor_product


def tensor_jacobian_product(fun, argnum=0):
    """Builds a function that returns the exact tensor-Jacobian product, that
    is the Jacobian matrix left-multiplied by tensor. The returned function
    has arguments (*args, tensor, **kwargs)."""

    def vector_dot_fun(*args, **kwargs):
        args, vector = args[:-1], args[-1]
        return np.tensordot(vector, fun(*args, **kwargs), axes=np.ndim(vector))

    return jacobian(vector_dot_fun, argnum)


vector_jacobian_product = tensor_jacobian_product


@unary_to_nary
def make_jvp_reversemode(fun, x):
    """Builds a function for evaluating the Jacobian-vector product at a
    point. Roughly 1.5x more FLOPs than forward-mode, plus memory requirements
    that scale with the number of primitives applied in the evaluation of f, as
    well as other overheads. See j-towns.github.io/2017/06/12/A-new-trick.html."""
    vjp, y = _make_vjp(fun, x)
    vjp_vjp, _ = _make_vjp(vjp, vspace(y).zeros())
    return vjp_vjp  # vjp_vjp is just jvp by linearity


# TODO(mattjj): update this function using make_jvp and const_graph
def make_ggnvp(f, g=lambda x: 1.0 / 2 * np.sum(x**2, axis=-1), f_argnum=0):
    """Builds a function for evaluating generalized-Gauss-Newton-vector products
    at a point. Slightly more expensive than mixed-mode."""

    @unary_to_nary
    def _make_ggnvp(f, x):
        f_vjp, f_x = _make_vjp(f, x)
        g_hvp, grad_g_x = _make_vjp(grad(g), f_x)
        f_jvp, _ = _make_vjp(f_vjp, vspace(grad_g_x).zeros())

        def ggnvp(v):
            return f_vjp(g_hvp(f_jvp(v)))

        return ggnvp

    return _make_ggnvp(f, f_argnum)


@unary_to_nary
def value_and_grad(fun, x):
    """Returns a function that returns both value and gradient. Suitable for use
    in scipy.optimize"""
    vjp, ans = _make_vjp(fun, x)
    if not vspace(ans).size == 1:
        raise TypeError(
            "value_and_grad only applies to real scalar-output "
            "functions. Try jacobian, elementwise_grad or "
            "holomorphic_grad."
        )
    return ans, vjp(vspace(ans).ones())


@unary_to_nary
def grad_and_aux(fun, x):
    """Builds a function that returns the gradient of the first output and the
    (unmodified) second output of a function that returns two outputs."""
    vjp, (ans, aux) = _make_vjp(lambda x: atuple(fun(x)), x)
    return vjp((vspace(ans).ones(), vspace(aux).zeros())), aux


def multigrad_dict(fun):
    "Takes gradients wrt all arguments simultaneously,"
    "returns a dict mapping 'argname' to 'gradval'"

    import funcsigs

    sig = funcsigs.signature(fun)

    def select(preds, lst):
        idx = lambda item: next((i for i, pred in enumerate(preds) if pred(item)), len(preds))
        results = [[] for _ in preds] + [[]]
        for item in lst:
            results[idx(item)].append(item)
        return results

    is_var_pos = lambda name: sig.parameters[name].kind == sig.parameters[name].VAR_POSITIONAL
    is_var_kwd = lambda name: sig.parameters[name].kind == sig.parameters[name].VAR_KEYWORD
    var_pos, var_kwd, argnames = select([is_var_pos, is_var_kwd], sig.parameters)

    todict = lambda dct: {key: dct[key] for key in dct}

    def apply_defaults(arguments):
        defaults = {
            name: param.default for name, param in sig.parameters.items() if param.default is not param.empty
        }
        return OrderedDict(
            (name, arguments[name] if name in arguments else defaults[name]) for name in sig.parameters
        )

    def gradfun(*args, **kwargs):
        bindings = sig.bind(*args, **kwargs)

        args = lambda dct: tuple(dct[var_pos[0]]) if var_pos else ()
        kwargs = lambda dct: todict(dct[var_kwd[0]]) if var_kwd else {}
        others = lambda dct: tuple(dct[argname] for argname in argnames if argname not in var_kwd + var_pos)

        newfun = lambda dct: fun(*(others(dct) + args(dct)), **kwargs(dct))

        argdict = apply_defaults(bindings.arguments)
        grad_dict = grad(newfun)(dict(argdict))
        return OrderedDict((argname, grad_dict[argname]) for argname in argdict)

    return gradfun


def checkpoint(fun):
    """Returns a checkpointed version of `fun`, where intermediate values
    computed during the forward pass of `fun` are discarded and then recomputed
    for the backward pass. Useful to save memory, effectively trading off time
    and memory. See e.g. arxiv.org/abs/1604.06174.
    """

    def wrapped_grad(argnum, ans, args, kwargs):
        return make_vjp(fun, argnum)(*args, **kwargs)[0]

    wrapped = primitive(fun)
    defvjp_argnum(wrapped, wrapped_grad)
    return wrapped
