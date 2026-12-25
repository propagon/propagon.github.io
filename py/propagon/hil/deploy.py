"""Trained models for programs that are not written in Python.

:func:`export_c` turns a trained receiver (:class:`propagon.link.NeuralReceiver`)
or any network of :mod:`propagon.link.nn` into C99 source code with its weights
in it: two files without any dependency that can be compiled into
OpenAirInterface, srsRAN or a program of your own, and a third that checks on
the target machine that the numbers are the same as here.

:func:`export_onnx` writes the network as an ONNX file for ONNX Runtime,
TensorRT, OpenVINO and others (needs ``pip install onnx``).

:class:`NativeReceiver` is a receiver that runs the exported C code from
Python, some times faster than NumPy.

The C function takes what a stack has after its own channel estimation: the
received grid, the channel estimate, the noise variance, and where the
reference symbols and the data lie. It gives log-likelihood ratios, ready for
descrambling and the LDPC decoder.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np

from ..link import nn
from ..link.neural import NeuralReceiver
from . import native

__all__ = ["NativeReceiver", "export_c", "export_onnx"]


def _flat(net):
    """The layers in the order in which the C code runs them:
    ``[(op, layer)]``."""
    out = []
    for la in net.layers if isinstance(net, nn.Sequential) else [net]:
        if isinstance(la, nn.Sequential):
            out += _flat(la)
        elif isinstance(la, nn.Residual):
            out += [("PG_SAVE", None), *_flat(la.block), ("PG_ADD", None)]
        elif isinstance(la, nn.SeparableConv2D):
            out += [("PG_DEPTHWISE", la.depthwise), ("PG_CONV", la.pointwise)]
        elif isinstance(la, nn.DepthwiseConv2D):
            out.append(("PG_DEPTHWISE", la))
        elif isinstance(la, nn.Conv2D):
            out.append(("PG_CONV", la))
        elif isinstance(la, nn.LayerNorm):
            out.append(("PG_NORM_GRID" if la.over == "grid" else "PG_NORM_CHANNELS", la))
        elif isinstance(la, nn.ReLU):
            out.append(("PG_RELU", None))
        else:
            raise TypeError(f"cannot export a {type(la).__name__}")
    return out


def _numbers(a) -> str:
    v = np.asarray(a, np.float32).ravel()
    if not np.isfinite(v).all():
        raise ValueError("a weight is not finite")
    text = [f"{x:.9g}" for x in v]
    text = [t + ("f" if any(c in t for c in ".e") else ".0f") for t in text]
    return ",\n    ".join(", ".join(text[i:i + 8]) for i in range(0, len(text), 8))


def _network(net, name):
    """C arrays of a network: ``(text, number of layers, largest number of
    channels, largest borders, depth of residual blocks)``."""
    arrays, rows, channels, pf, pt = [], [], 1, 0, 0
    depth = deepest = 0
    c = None
    for i, (op, la) in enumerate(_flat(net)):
        w = b = "0"
        dims = (0, 0, 1, 1, 1, 1)
        if op in ("PG_CONV", "PG_DEPTHWISE"):
            kf, kt = la.kernel
            if op == "PG_CONV":
                n_in, n_out, W = la.c_in, la.c_out, la.w.value
                pad = -n_out % 16
                W = np.pad(W, ((0, 0), (0, pad)))
                W = W.reshape(W.shape[0], -1, 16).transpose(1, 0, 2)
                bias = np.pad(np.zeros(n_out) if la.b is None else la.b.value, (0, pad))
            else:
                n_in = n_out = la.channels
                W, bias = la.w.value, None
            dims = (n_in, n_out, kf, kt, *la.dilation)
            channels = max(channels, n_in, n_out)
            pf, pt = max(pf, la.pf), max(pt, la.pt)
            c = n_out
        elif op.startswith("PG_NORM"):
            W, bias = la.g.value, la.b.value
            dims = (la.channels, la.channels, 1, 1, 1, 1)
        else:
            W = bias = None
            dims = (c or 0, c or 0, 1, 1, 1, 1)
        depth += (op == "PG_SAVE") - (op == "PG_ADD")
        deepest = max(deepest, depth)
        for key, v in (("w", W), ("b", bias)):
            if v is not None:
                arrays.append(f"static const float {name}_{key}{i}[] = {{\n    {_numbers(v)}\n}};")
        w, b = (f"{name}_{k}{i}" if v is not None else "0" for k, v in (("w", W), ("b", bias)))
        rows.append(f"    {{{op}, {', '.join(map(str, dims))}, {w}, {b}}},")
    text = "\n".join(arrays) + f"\nstatic const pg_layer {name}_layers[] = {{\n" + "\n".join(rows) + "\n};\n"
    return text, len(rows), channels, pf, pt, deepest


_ABOUT = """/* {title}
 *
 * Made by Propagon {version} (https://propagon.github.io) with
 * propagon.hil.export_c. Apache License 2.0. Powered by JuliaSpace LLC.
 *
 * Compile with -O3 -march=native -ffast-math; add -fopenmp for several
 * threads.
 */
"""

_RX_HEADER = """#ifndef {guard}
#define {guard}
#ifdef __cplusplus
extern "C" {{
#endif

#define {NAME}_ANTENNAS {R}
#define {NAME}_BITS {Qm}          /* per symbol: {scheme} */

/* Floats that `work` must have room for. */
long {name}_work(int n_subcarriers, int n_symbols);

/* Log-likelihood ratios of one slot of one user with one layer.
 *
 * y, h   [{NAME}_ANTENNAS][n_subcarriers][n_symbols][2]: the received
 *        resource grid of the allocated subcarriers and the channel estimate
 *        there (real, imaginary part), in the same units;
 * n0     variance of the noise in a resource element, in the units of y;
 * dmrs   [n_subcarriers][n_symbols][2]: the reference symbols as they were
 *        sent, zero elsewhere;
 * data   [n_subcarriers][n_symbols]: 1 where there is data, else 0;
 * llr    [n_subcarriers][n_symbols][{NAME}_BITS]: the result; a positive
 *        number stands for the bit 0; it means nothing where there is no data. */
void {name}_llr(const float *y, const float *h, float n0, const float *dmrs, const unsigned char *data,
{pad}int n_subcarriers, int n_symbols, float *llr, float *work);

#ifdef __cplusplus
}}
#endif
#endif
"""

_NET_HEADER = """#ifndef {guard}
#define {guard}
#ifdef __cplusplus
extern "C" {{
#endif

#define {NAME}_INPUTS {c_in}
#define {NAME}_OUTPUTS {c_out}

/* Floats that `work` must have room for. */
long {name}_work(int n_rows, int n_columns);

/* x [n_rows][n_columns][{NAME}_INPUTS], y [n_rows][n_columns][{NAME}_OUTPUTS] */
void {name}_run(const float *x, int n_rows, int n_columns, float *y, float *work);

#ifdef __cplusplus
}}
#endif
#endif
"""


def _receiver_source(rx, name):
    text, count, C, pf, pt, depth = _network(rx.net, name + "_first")
    F, G, R, Q = rx.n_in, rx.n_in2, rx.n_rx, rx.qm
    body = [text]
    if rx.stages == 2:
        text2, count2, C2, pf2, pt2, depth2 = _network(rx.net2, name + "_second")
        C, pf, pt, depth = max(C, C2), max(pf, pf2), max(pt, pt2), max(depth, depth2)
        pts = np.stack([rx._pts.real, rx._pts.imag], 1)
        body += [text2, f"static const float {name}_points[] = {{\n    {_numbers(pts)}\n}};",
                 f"static const unsigned char {name}_labels[] = {{" +
                 ", ".join(str(int(v)) for v in rx._lab.ravel()) + "};\n"]
    widest = max(C, G if rx.stages == 2 else F)
    run = "pg_run({n}_{s}_layers, {c}, {x}, n_subcarriers, n_symbols, {C}, {pf}, {pt}, llr, work);"
    first = run.format(n=name, s="first", c=count, x="f", C=widest, pf=pf, pt=pt)
    lines = [f"    const long n = (long)n_subcarriers * n_symbols;\n    float *f = work, *g = f + n * {F};",
             f"    work = g + n * {G if rx.stages == 2 else 0};",
             f"    pg_features(y, h, n0, dmrs, data, {R}, n_subcarriers, n_symbols, f);", "    " + first]
    if rx.stages == 2:
        lines += [f"    pg_soft(f, llr, {name}_points, {name}_labels, {Q}, {R}, n, g);",
                  "    " + run.format(n=name, s="second", c=count2, x="g", C=widest, pf=pf, pt=pt)]
    else:
        lines.append("    (void)g;")
    body.append(f"""long {name}_work(int n_subcarriers, int n_symbols)
{{
    return (long)n_subcarriers * n_symbols * {F + (G if rx.stages == 2 else 0)}
           + pg_space(n_subcarriers, n_symbols, {widest}, {pf}, {pt}, {depth});
}}

void {name}_llr(const float *y, const float *h, float n0, const float *dmrs, const unsigned char *data,
{' ' * (len(name) + 10)}int n_subcarriers, int n_symbols, float *llr, float *work)
{{
""" + "\n".join(lines) + "\n}\n")
    return "\n".join(body)


def _net_source(net, name, c_in, c_out):
    text, count, C, pf, pt, depth = _network(net, name)
    return text + f"""
long {name}_work(int n_rows, int n_columns)
{{
    return pg_space(n_rows, n_columns, {C}, {pf}, {pt}, {depth});
}}

void {name}_run(const float *x, int n_rows, int n_columns, float *y, float *work)
{{
    pg_run({name}_layers, {count}, x, n_rows, n_columns, {C}, {pf}, {pt}, y, work);
}}
"""


def _example(rx, n_rb=4, seed=0):
    """A received slot for the self-check: the grid, the channel estimate, the
    noise variance and the :class:`propagon.link.SlotGrid`."""
    from ..link import Carrier, SharedChannel, estimate_channel, slot_grid
    rng = np.random.default_rng(seed)
    sg = slot_grid(Carrier(n_rb=n_rb, scs_khz=30), SharedChannel())
    x = sg.map(rx._pts[rng.integers(0, len(rx._pts), sg.n_data_re)][None])
    gains = (rng.standard_normal((rx.n_rx, 3)) + 1j * rng.standard_normal((rx.n_rx, 3))) / math.sqrt(6)
    H = gains @ np.exp(-2j * np.pi * 30e3 * np.outer([0, 200e-9, 700e-9], np.arange(12 * n_rb)))
    noise = rng.standard_normal((rx.n_rx, *x.shape[1:], 2)) @ [1, 1j]
    y = H[:, :, None] * x + 0.1 * noise
    est = estimate_channel(y, sg, method=rx.estimator)
    return y, est.H, float(est.n0), sg


def _grids(rx, y, H, sg):
    """The arrays of the C function."""
    k0, k1 = 12 * sg.rb[0], 12 * (sg.rb[0] + sg.rb[1])
    yy = np.ascontiguousarray(y[:, k0:k1], np.complex64)
    hh = np.ascontiguousarray(H[:, k0:k1, :, 0].transpose(2, 1, 0), np.complex64)
    d = np.ascontiguousarray(sg.dmrs[0, k0:k1], np.complex64)
    return yy, hh, d, np.ascontiguousarray(sg.data[k0:k1], np.uint8)


_CHECK = """/* Checks {name}.c on this machine:
 *
 *   cc -O3 -march=native -ffast-math {name}.c {name}_check.c -lm -o check && ./check
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "{name}.h"

{arrays}
int main(void)
{{
    static float out[sizeof(expected) / sizeof(float)];
    float *work = malloc(sizeof(float) * (size_t){name}_work({K}, {T}));
    double worst = 0, t;
    int n = 0;
    clock_t a = clock();
    if (!work)
        return 2;
    do {{
        {call}
        n++;
        t = (double)(clock() - a) / CLOCKS_PER_SEC;
    }} while (t < 0.5);
    for (int i = 0; i < {size}; i++) {{
        double d = fabs(out[i] - expected[i]) / (1 + fabs(expected[i]));
        if ({used} && !(d <= worst))
            worst = d;
    }}
    printf("largest difference %.2e, %.3f ms per run ({K} x {T} grid)\\n", worst, 1e3 * t / n);
    free(work);
    return worst < 1e-2 ? 0 : 1;
}}
"""


def export_c(model, folder, name: str = "propagon_rx") -> list[Path]:
    """Write ``model`` as C99 source code: ``name.h``, ``name.c`` and
    ``name_check.c`` in ``folder``. Returns the paths.

    ``model``: a :class:`propagon.link.NeuralReceiver` or a network of
    :mod:`propagon.link.nn` (:class:`~propagon.link.nn.Sequential`)."""
    from .. import __version__
    if not name.isidentifier():
        raise ValueError("the name must be a C identifier")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    engine = [native.source("nn.c").read_text(encoding="utf-8")]
    key = {"name": name, "NAME": name.upper(), "guard": name.upper() + "_H"}
    if isinstance(model, NeuralReceiver):
        title = (f"Trained receiver for {model.scheme}, one layer, {model.n_rx} antennas, "
                 f"{model.n_params} weights.")
        header = _RX_HEADER.format(R=model.n_rx, Qm=model.qm, scheme=model.scheme, pad=" " * (len(name) + 10), **key)
        around = native.source("receiver.c").read_text(encoding="utf-8")
        engine.append(around if model.stages == 2 else around[:around.index("/* Second stage")])
        code = _receiver_source(model, name)
        y, H, n0, sg = _example(model)
        yy, hh, d, data = _grids(model, y, H, sg)
        f, _ = model.features(y, sg, n0, H_ls=H)
        out = model.logits(f)
        K, T = data.shape
        arrays = "".join(f"static const float {k}[] = {{\n    {_numbers(v)}\n}};\n" for k, v in (
            ("y", yy.view(np.float32)), ("h", hh.view(np.float32)), ("dmrs", d.view(np.float32)), ("expected", out)))
        arrays += "static const unsigned char data[] = {" + ", ".join(map(str, data.ravel())) + "};\n"
        call = f"{name}_llr(y, h, {_numbers([n0])}, dmrs, data, {K}, {T}, out, work);"
        used = f"data[i / {model.qm}]"
    else:
        flat = _flat(model)
        convs = [la for op, la in flat if op in ("PG_CONV", "PG_DEPTHWISE")]
        c_in = getattr(convs[0], "c_in", None) or convs[0].channels
        c_out = getattr(convs[-1], "c_out", None) or convs[-1].channels
        title = f"Convolutional network, {sum(p.value.size for p in model.params())} weights."
        header = _NET_HEADER.format(c_in=c_in, c_out=c_out, **key)
        code = _net_source(model, name, c_in, c_out)
        K, T = 24, 14
        x = np.random.default_rng(0).standard_normal((1, K, T, c_in)).astype(np.float32)
        out = model.forward(x)[0]
        arrays = "".join(f"static const float {k}[] = {{\n    {_numbers(v)}\n}};\n" for k, v in (("x", x),
                                                                                              ("expected", out)))
        call, used = f"{name}_run(x, {K}, {T}, out, work);", "1"
    about = _ABOUT.format(title=title, version=__version__)
    files = {f"{name}.h": about + header,
             f"{name}.c": about + f'#include "{name}.h"\n' + "\n".join(engine) + "\n" + code,
             f"{name}_check.c": _CHECK.format(arrays=arrays, K=K, T=T, call=call, size=out.size, used=used, **key)}
    for k, v in files.items():
        (folder / k).write_text(v, encoding="utf-8")
    return [folder / k for k in files]


class NativeReceiver:
    """A trained receiver that runs as compiled C code: the files of
    :func:`export_c`, compiled on this machine. Use it wherever a
    :class:`propagon.link.NeuralReceiver` fits, for example in
    :class:`~propagon.hil.Listener`. The channel estimate still comes from
    Propagon Link. ``threads`` needs a compiler with OpenMP."""

    def __init__(self, receiver: NeuralReceiver, threads: int = 1):
        import tempfile
        self.receiver, self.threads = receiver, int(threads)
        self.n_rx, self.scheme, self.qm, self.estimator = (receiver.n_rx, receiver.scheme, receiver.qm,
                                                           receiver.estimator)
        with tempfile.TemporaryDirectory() as folder:
            source = export_c(receiver, folder)[1]
            try:
                path = native.build([source], flags=("-fopenmp",) if self.threads > 1 else ())
            except RuntimeError:
                if self.threads == 1:
                    raise
                self.threads = 1                                      # this compiler has no OpenMP
                path = native.build([source])
        self._lib = ctypes.CDLL(str(path))
        f = self._lib.propagon_rx_llr
        P = ctypes.c_void_p
        f.restype = None
        f.argtypes = [P, P, ctypes.c_float, P, P, ctypes.c_int, ctypes.c_int, P, P]
        self._lib.propagon_rx_work.restype = ctypes.c_long
        self._work = np.zeros(0, np.float32)

    def grid_llr(self, y, H, n0, sg) -> np.ndarray:
        """LLRs ``(n_sc, n_symbols, Qm)`` of the allocation, from a grid and
        a channel estimate."""
        yy, hh, d, data = _grids(self, np.asarray(y), np.asarray(H), sg)
        K, T = data.shape
        need = self._lib.propagon_rx_work(K, T)
        if self._work.size < need:
            self._work = np.empty(need, np.float32)
        out = np.empty((K, T, self.qm), np.float32)
        if self.threads > 1:
            self._lib.omp_set_num_threads(self.threads)               # it holds for the thread that calls
        self._lib.propagon_rx_llr(yy.ctypes.data, hh.ctypes.data, float(n0), d.ctypes.data, data.ctypes.data, K, T,
                                  out.ctypes.data, self._work.ctypes.data)
        return out

    def llr(self, y, sg, n0=None) -> np.ndarray:
        """Like :meth:`propagon.link.NeuralReceiver.llr`."""
        from ..link.estimation import estimate_channel
        y = np.asarray(y)
        y = y[None] if y.ndim == 2 else y
        if y.shape[0] != self.n_rx:
            raise ValueError(f"the receiver was built for {self.n_rx} antennas, got {y.shape[0]}")
        est = estimate_channel(y, sg, n0=n0, method=self.estimator)
        out = self.grid_llr(y, est.H, est.n0 if n0 is None else n0, sg)
        kk, ll = sg._order()
        return out[kk - 12 * sg.rb[0], ll].astype(float)[:, None, :]


def export_onnx(model, path) -> Path:
    """Write ``model`` as an ONNX file (needs the package ``onnx``).

    A receiver gets the input ``features`` ``(batch, subcarriers, symbols,
    6 n_rx + 9)`` of :meth:`propagon.link.NeuralReceiver.features` and gives
    ``llr`` ``(batch, subcarriers, symbols, Qm)``, with both stages in the
    file; a network has the input ``x`` and the output ``y``. The first three
    dimensions may have any size."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as e:
        raise ImportError("export_onnx needs the package onnx: pip install onnx") from e
    from .. import __version__
    nodes, weights, n = [], [], [0]

    def const(v, kind=np.float32):
        n[0] += 1
        weights.append(numpy_helper.from_array(np.asarray(v, kind), f"c{n[0]}"))
        return f"c{n[0]}"

    def op(kind, *inputs, **attributes):
        n[0] += 1
        nodes.append(helper.make_node(kind, list(inputs), [f"t{n[0]}"], **attributes))
        return f"t{n[0]}"

    def run(net, x):
        x = op("Transpose", x, perm=[0, 3, 1, 2])
        kept = []
        for kind, la in _flat(net):
            if kind in ("PG_CONV", "PG_DEPTHWISE"):
                kf, kt = la.kernel
                deep = kind == "PG_DEPTHWISE"
                w = la.w.value
                w = (w.reshape(kf, kt, -1).transpose(2, 0, 1)[:, None] if deep else
                     w.reshape(kf, kt, la.c_in, la.c_out).transpose(3, 2, 0, 1))
                b = [] if deep or la.b is None else [const(la.b.value)]
                x = op("Conv", x, const(w), *b, kernel_shape=[kf, kt], dilations=list(la.dilation),
                       pads=[la.pf, la.pt, la.pf, la.pt], group=la.channels if deep else 1)
            elif kind.startswith("PG_NORM"):
                axes = const([1, 2, 3] if kind == "PG_NORM_GRID" else [1], np.int64)
                d = op("Sub", x, op("ReduceMean", x, axes, keepdims=1))
                v = op("ReduceMean", op("Mul", d, d), axes, keepdims=1)
                d = op("Div", d, op("Sqrt", op("Add", v, const(la.eps))))
                x = op("Add", op("Mul", d, const(la.g.value[:, None, None])), const(la.b.value[:, None, None]))
            elif kind == "PG_RELU":
                x = op("Relu", x)
            elif kind == "PG_SAVE":
                kept.append(x)
            else:
                x = op("Add", kept.pop(), x)
        return op("Transpose", x, perm=[0, 2, 3, 1])

    if isinstance(model, NeuralReceiver):
        source, result, c_in, c_out = "features", "llr", model.n_in, model.qm
        y = run(model.net, source)
        if model.stages == 2:
            R = model.n_rx

            def take(a, b):
                return op("Slice", source, const([a], np.int64), const([b], np.int64), const([3], np.int64))

            half = op("Softplus", op("Neg", y))                       # -log P(bit = 0)
            full = op("Softplus", y)                                  # -log P(bit = 1)
            lab = model._lab.astype(np.float32)
            logp = op("Neg", op("Add", op("MatMul", full, const(lab.T)), op("MatMul", half, const(1 - lab.T))))
            p = op("Exp", logp)
            pts = model._pts
            xr, xi = op("MatMul", p, const(pts.real[:, None])), op("MatMul", p, const(pts.imag[:, None]))
            square = op("Add", op("Mul", xr, xr), op("Mul", xi, xi))
            var = op("Relu", op("Sub", op("MatMul", p, const((np.abs(pts) ** 2)[:, None])), square))
            data, pilot = take(6 * R + 6, 6 * R + 7), take(6 * R + 5, 6 * R + 6)
            pilot = op("Mul", pilot, op("Sub", const(1.0), data))
            xr = op("Add", op("Mul", data, xr), op("Mul", pilot, take(6 * R + 7, 6 * R + 8)))
            xi = op("Add", op("Mul", data, xi), op("Mul", pilot, take(6 * R + 8, 6 * R + 9)))
            yr, yi = take(0, R), take(R, 2 * R)
            ur = op("Add", op("Mul", yr, xr), op("Mul", yi, xi))
            ui = op("Sub", op("Mul", yi, xr), op("Mul", yr, xi))
            bits = op("Mul", op("Tanh", op("Mul", y, const(0.5))), data)
            y = run(model.net2, op("Concat", source, ur, ui, xr, xi, op("Mul", var, data), bits, axis=3))
    else:
        convs = [la for k, la in _flat(model) if k in ("PG_CONV", "PG_DEPTHWISE")]
        source, result = "x", "y"
        c_in = getattr(convs[0], "c_in", None) or convs[0].channels
        c_out = getattr(convs[-1], "c_out", None) or convs[-1].channels
        y = run(model, source)
    nodes.append(helper.make_node("Identity", [y], [result]))

    def port(name, c):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", "subcarriers", "symbols", c])

    graph = helper.make_graph(nodes, "propagon", [port(source, c_in)], [port(result, c_out)], weights)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="Propagon",
                          producer_version=__version__, ir_version=8)
    onnx.checker.check_model(m)
    path = Path(path)
    onnx.save(m, str(path))
    return path
