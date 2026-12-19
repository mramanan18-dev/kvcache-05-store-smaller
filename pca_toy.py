"""K5 toy: why PCA + bit allocation compresses a KV cache. Synthetic data, not a model.
Error metric: RMS change in attention scores (q.k/sqrt(d)) as % of the scores' own spread."""
import numpy as np
from scipy.linalg import hadamard
D = 128

def make_keys(rng, n, d=D, decay=1.2, n_out=4, out_scale=12.0, A=None):
    if A is None:
        spec = np.arange(1, d+1) ** -decay
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        A = (Q * np.sqrt(spec)) @ Q.T          # correlated channels
        A[:, :n_out] *= out_scale              # a few big channels, like real keys
        A *= np.sqrt(d / np.trace(A @ A.T))
    return rng.standard_normal((n, d)) @ A.T, A

def round_per_token(X, bits):
    if bits == 1:                              # best 1-bit rule: sign x mean |x|
        return np.sign(X) * np.abs(X).mean(1, keepdims=True)
    s = np.abs(X).max(1, keepdims=True) / (2**(bits-1) - 0.5)
    return np.clip(np.round(X/s), -(2**(bits-1)), 2**(bits-1)-1) * s

def q_component(y, sd, b):
    if b == 0: return np.zeros_like(y)
    if b == 1: return np.sign(y) * sd * np.sqrt(2/np.pi)   # best 1-bit rule for a bell curve
    L = 2**b; step = 6*sd/L                                 # uniform grid over +-3 sd
    return (np.clip(np.floor(y/step), -L//2, L//2-1) + 0.5) * step

def allocate(lam, total, max_b=8):
    b = np.zeros(len(lam), int)
    for _ in range(int(total)):                # greedy: next bit to biggest lam * 4^-b
        g = lam * 4.0**(-b); g[b >= max_b] = -1; b[np.argmax(g)] += 1
    return b

def pca(Xcal):
    mu = Xcal.mean(0); lam, V = np.linalg.eigh(np.cov((Xcal-mu).T))
    return mu, lam[::-1], V[:, ::-1]

def pca_codec(Xcal, X, bits, by_importance):
    mu, lam, V = pca(Xcal)
    b = allocate(lam, bits*len(lam)) if by_importance else np.full(len(lam), bits)
    Y = (X-mu) @ V
    Yq = np.column_stack([q_component(Y[:, i], np.sqrt(lam[i]), b[i]) for i in range(len(lam))])
    return Yq @ V.T + mu, b

def run():
    rows = {k: {b: [] for b in (1,2,3,4)} for k in ("plain","rot","pca_eq","pca_imp")}
    energy, dropped = [], {b: [] for b in (1,2,3,4)}
    H = hadamard(D) / np.sqrt(D)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        Kcal, A = make_keys(rng, 2048); K, _ = make_keys(rng, 2048, A=A)
        q = np.random.default_rng(seed+10).standard_normal((256, D)) * 1.5
        spread = (q @ K.T / np.sqrt(D)).std()
        err = lambda Kh: (q @ (Kh-K).T / np.sqrt(D)).std() / spread
        R = H * np.random.default_rng(seed+20).choice([-1, 1], D)
        lam = pca(Kcal)[1]; energy.append(np.cumsum(lam)/lam.sum())
        for bits in (1,2,3,4):
            rows["plain"][bits].append(err(round_per_token(K, bits)))
            rows["rot"][bits].append(err(round_per_token(K @ R.T, bits) @ R))
            rows["pca_eq"][bits].append(err(pca_codec(Kcal, K, bits, False)[0]))
            Kp, b = pca_codec(Kcal, K, bits, True)
            rows["pca_imp"][bits].append(err(Kp)); dropped[bits].append((b == 0).sum())
    return dict(rows=rows, energy_curve=np.mean(energy, 0), dropped=dropped)


if __name__ == "__main__":
    res = run(); rows, dropped = res['rows'], res['dropped']
    e = res['energy_curve']
    print("energy top 4/8/16/32/64:", " ".join(f"{100*e[k-1]:.1f}%" for k in (4,8,16,32,64)))
    names = {"plain":"Plain rounding, per token","rot":"Rotate, then round","pca_eq":"PCA, same bits","pca_imp":"PCA, bits by importance"}
    print(f"{'method':28s}" + "".join(f"{f'{16//b}x' if b!=3 else '5.3x':>16s}" for b in (1,2,3,4)))
    for k, v in rows.items():
        print(f"{names[k]:28s}" + "".join(f"{100*np.mean(v[b]):9.1f}% ±{100*np.ptp(v[b])/2:4.1f}" for b in (1,2,3,4)))
    print("components given 0 bits (importance):", {b: float(np.mean(v)) for b, v in dropped.items()})
