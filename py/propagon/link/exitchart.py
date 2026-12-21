"""EXIT charts: mutual information of LLRs, Gaussian priors and decoder transfer curves.

* :func:`j_fun` / :func:`j_inv` - the J-function, the mutual information between a bit and a
  consistent Gaussian LLR of standard deviation sigma, and its inverse (closed-form
  approximation of Brannstrom, Rasmussen and Grant 2005, error below 0.1 %);
* :func:`llr_to_mi` - mutual information measured from LLRs and the bits they describe
  (``1 - E[log2(1 + exp(-(1 - 2b) L))]``);
* :func:`gaussian_prior` - consistent Gaussian a-priori LLRs with a chosen mutual information;
* :func:`ldpc_exit_curves` - analytic EXIT curves of the variable and check nodes of an LDPC
  code (any ``H``, from its edge degree distributions) on the BI-AWGN channel;
* :func:`bcjr_exit_curve` - simulated EXIT curve of a convolutional decoder (the constituent
  decoder of a turbo code), extrinsic information against a-priori information;
* :func:`turbo_exit_trajectory` / :func:`ldpc_exit_trajectory` - the decoding trajectory of
  real decoders, to draw between the curves.

LLRs are ``ln P(0)/P(1)``; Eb/N0 maps to the channel LLR variance ``sigma_ch^2 = 8 R Eb/N0``.
"""
import numpy as np

_H1, _H2, _H3 = 0.3073, 0.8935, 1.1064


def j_fun(sigma):
    """J(sigma): mutual information of a consistent Gaussian LLR with std ``sigma``."""
    s = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    return (1.0 - 2.0 ** (-_H1 * s ** (2 * _H2))) ** _H3


def j_inv(mi):
    """Inverse J-function: the LLR standard deviation that carries mutual information ``mi``."""
    i = np.clip(np.asarray(mi, dtype=np.float64), 0.0, 1.0 - 1e-12)
    return (-np.log2(1.0 - i ** (1.0 / _H3)) / _H1) ** (1.0 / (2 * _H2))


def llr_to_mi(llr, bits=None) -> float:
    """Mutual information between LLRs and bits (all-zero bits when ``bits`` is None)."""
    L = np.asarray(llr, dtype=np.float64)
    if bits is not None:
        L = L * (1.0 - 2.0 * np.asarray(bits))
    return float(1.0 - np.mean(np.logaddexp(0.0, -L)) / np.log(2.0))


def gaussian_prior(bits, mi, rng=None) -> np.ndarray:
    """Consistent Gaussian LLRs for ``bits`` with mutual information ``mi``."""
    rng = np.random.default_rng(rng)
    b = np.asarray(bits)
    s = float(j_inv(mi))
    return (1.0 - 2.0 * b) * (0.5 * s * s) + s * rng.standard_normal(b.shape)


def channel_sigma(ebno_db, rate) -> float:
    """Std of the channel LLRs of BPSK on AWGN at Eb/N0 (dB) for code rate ``rate``."""
    return float(np.sqrt(8.0 * rate * 10 ** (np.asarray(ebno_db) / 10.0)))


def degree_distributions(H):
    """Edge-perspective degree distributions of ``H``: (variable degrees, lambda, check degrees, rho)."""
    H = np.asarray(H) % 2
    dv, dc = H.sum(axis=0), H.sum(axis=1)
    E = H.sum()
    vd = np.unique(dv[dv > 0])
    cd = np.unique(dc[dc > 0])
    lam = np.array([d * np.sum(dv == d) / E for d in vd])
    rho = np.array([d * np.sum(dc == d) / E for d in cd])
    return vd, lam, cd, rho


def ldpc_exit_curves(H, ebno_db, rate=None, n_points: int = 101):
    """Analytic EXIT curves of an LDPC code at Eb/N0 (dB).

    Returns ``(ia, ie_vn, ie_cn)``: on the grid ``ia`` of a-priori information, the extrinsic
    information of the variable-node decoder and of the check-node decoder.  The chart draws
    ``ie_vn`` against ``ia`` and ``ia`` against ``ie_cn`` (the check curve, flipped); decoding
    converges when the two do not cross.  The check curve uses the duality approximation
    ``I_E,C(I_A) = 1 - J(sqrt(d_c - 1) J^-1(1 - I_A))``.
    """
    H = np.asarray(H) % 2
    if rate is None:
        rate = 1.0 - H.shape[0] / H.shape[1]
    vd, lam, cd, rho = degree_distributions(H)
    sch = channel_sigma(ebno_db, rate)
    ia = np.linspace(0.0, 1.0, int(n_points))
    sa = j_inv(ia)
    ie_vn = sum(l * j_fun(np.sqrt((d - 1) * sa ** 2 + sch ** 2)) for d, l in zip(vd, lam))
    sb = j_inv(1.0 - ia)
    ie_cn = sum(r * (1.0 - j_fun(np.sqrt(d - 1) * sb)) for d, r in zip(cd, rho))
    return ia, ie_vn, ie_cn


def ldpc_exit_trajectory(H, ebno_db, n_blocks: int = 50, max_iter: int = 30, rule: str = "bp",
                         rate=None, rng=None):
    """Trajectory of the BP decoder on all-zero codewords: (ia/ie of VNs, ie of CNs) per iteration."""
    from .bp import bp_decode
    H = np.asarray(H) % 2
    rng = np.random.default_rng(rng)
    if rate is None:
        rate = 1.0 - H.shape[0] / H.shape[1]
    s = channel_sigma(ebno_db, rate)
    L = 0.5 * s * s + s * rng.standard_normal((int(n_blocks), H.shape[1]))
    r = bp_decode(L, H, max_iter=max_iter, rule=rule, track_exit=True, early_stop=False)
    return r.exit_vn, r.exit_cn


def bcjr_exit_curve(code, ebno_db, ia=None, k: int = 2000, termination: str = "zero",
                    algorithm: str = "map", rate=None, rng=None):
    """Simulated EXIT curve of a BCJR decoder (the turbo constituent decoder).

    The decoder sees channel LLRs of the code bits at Eb/N0 (dB) for code rate ``rate``
    (default: the turbo rate 1/3 when ``code`` is RSC rate 1/2, else the code rate) and
    Gaussian a-priori LLRs with information ``ia``.  The extrinsic output excludes the a-priori
    and (for systematic codes) the systematic channel LLR, as exchanged in a turbo decoder.
    Returns ``(ia, ie)``.
    """
    from .conv import _bcjr, conv_encode
    rng = np.random.default_rng(rng)
    ia = np.linspace(0.0, 0.999, 11) if ia is None else np.asarray(ia, dtype=np.float64)
    if rate is None:
        rate = 1.0 / 3.0 if (code.rsc and code.n == 2) else code.rate
    u = rng.integers(0, 2, (1, int(k))).astype(np.int8)
    c = conv_encode(u, code, termination)
    s = channel_sigma(ebno_db, rate)
    Lc = (1.0 - 2.0 * c) * (0.5 * s * s) + s * rng.standard_normal(c.shape)
    T = c.shape[1] // code.n
    Lc = Lc.reshape(1, T, code.n)
    ie = []
    for i in ia:
        La = np.zeros((1, T))
        La[:, :k] = gaussian_prior(u, i, rng)
        app = _bcjr(Lc, La, code, termination, algorithm)[:, :k]
        ext = app - La[:, :k] - (Lc[:, :k, 0] if code.rsc else 0.0)
        ie.append(llr_to_mi(ext, u))
    return ia, np.array(ie)


def turbo_exit_trajectory(code, ebno_db, num_iter: int = 10, n_blocks: int = 4, algorithm: str = "map",
                          rng=None):
    """Trajectory of the turbo decoder: MI of the extrinsic output of decoder 1 and 2 per iteration.

    Returns ``(ie1, ie2)`` (num_iter,): plot the steps (ie2[i-1] -> ie1[i]) between
    :func:`bcjr_exit_curve` and its mirror.
    """
    from .conv import _bcjr
    from .turbo import _split, turbo_encode
    rng = np.random.default_rng(rng)
    u = rng.integers(0, 2, (int(n_blocks), code.k)).astype(np.int8)
    c = turbo_encode(u, code)
    s = channel_sigma(ebno_db, code.k / code.n)
    L = (1.0 - 2.0 * c) * (0.5 * s * s) + s * rng.standard_normal(c.shape)
    sys, p1, p2, xt, xt2 = _split(L, code)
    il = code.interleaver
    sys2 = il.interleave(sys)
    Lc1 = np.stack([np.concatenate([sys, xt], 1), p1], -1)
    Lc2 = np.stack([np.concatenate([sys2, xt2], 1), p2], -1)
    k, m = code.k, code.m
    ext2 = np.zeros_like(sys)
    ie1, ie2 = [], []
    for _ in range(int(num_iter)):
        La = np.zeros((u.shape[0], k + m))
        La[:, :k] = ext2
        e1 = _bcjr(Lc1, La, code.rsc, "zero", algorithm)[:, :k] - ext2 - sys
        ie1.append(llr_to_mi(e1, u))
        La = np.zeros((u.shape[0], k + m))
        La[:, :k] = il.interleave(e1)
        e2 = _bcjr(Lc2, La, code.rsc, "zero", algorithm)[:, :k] - La[:, :k] - sys2
        ext2 = il.deinterleave(e2)
        ie2.append(llr_to_mi(ext2, u))
    return np.array(ie1), np.array(ie2)
