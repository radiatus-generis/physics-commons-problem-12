#!/usr/bin/env python3
"""Targeted structured multi-start + q-continuation campaign for Problem 12."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_eval


def _binom_env(n: int) -> np.ndarray:
    return np.array([
        math.exp(0.5 * (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) - 0.5 * n * math.log(2.0))
        for k in range(n + 1)
    ])


def _qr_rows(V: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(V.T)
    return Q.T


def make_structured_inits(n: int, R: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    env = _binom_env(n)
    ks = np.arange(n + 1, dtype=np.float64)
    inits = []

    # (a) Reflection-symmetric & spin-flip codewords (Stiefel/QR + skewed singular values)
    for idx, skew in enumerate([(1.0, 1.0), (0.86, 0.51), (0.90, 0.44)]):
        base = (rng.normal(size=n + 1) + 1j * rng.normal(size=n + 1)) * (0.5 * env + 0.5 / math.sqrt(n + 1))
        V = np.zeros((R, n + 1), dtype=np.complex128)
        V[0] = base
        V[1] = base[::-1] if idx % 2 == 0 else ((-1.0) ** ks) * base[::-1]
        if R >= 3:
            V[2] = np.exp(1j * 2.0 * math.pi * ks / R) * base
        if R >= 4:
            V[3] = np.exp(-1j * 2.0 * math.pi * ks / R) * base[::-1]
        V = _qr_rows(V)
        for r in range(min(R, len(skew))):
            V[r] *= skew[r]
        inits.append((f"refl_{idx}", V))

    # (b) Concatenated repetition / cat-code Dicke projections (block sizes b in {2, 3, 4, 5, 8})
    for b in (2, 3, 4, 5, 8):
        if b > n:
            continue
        V = np.zeros((R, n + 1), dtype=np.complex128)
        for r in range(R):
            # Support concentrated on k % b == r % b or periodic cos/phase modulation
            for k in range(n + 1):
                if k % b == (r % b):
                    V[r, k] = env[k] * np.exp(1j * (0.5 * r + 0.2 * k))
                elif (n - k) % b == (r % b):
                    V[r, k] = 0.5 * env[k] * np.exp(-1j * (0.3 * r + 0.1 * k))
        # Add edge weight (cat-like)
        V[0, 0] += 0.3
        V[min(1, R - 1), n] += 0.3
        inits.append((f"concat_b{b}", V))

    # (c) Trigonometric / Chebyshev phase profiles + mid/edge peaks (like n=32 optimum)
    for omega in (0.5, 1.0, math.pi / 2, math.pi / 3):
        V = np.zeros((R, n + 1), dtype=np.complex128)
        # Gaussian peak around n/2 + edges
        peak = np.exp(-0.5 * ((ks - n / 2.0) / max(2.0, n / 10.0)) ** 2)
        peak[0] += 0.6
        peak[-1] += 0.6
        for r in range(R):
            V[r] = peak * np.exp(1j * (omega * ks + 2.0 * math.pi * r / R)) * (1.0 if r % 2 == 0 else (-1.0) ** ks)
        V[0] *= 0.86
        if R > 1:
            V[1] *= 0.51
        inits.append((f"trig_{omega:.2f}", V))

    # (d) Binomial-weighted & uniform complex Gaussian multi-starts
    for idx in range(4):
        V = (rng.normal(size=(R, n + 1)) + 1j * rng.normal(size=(R, n + 1))) * env[None, :]
        inits.append((f"binom_{idx}", V))
    for idx in range(2):
        V = rng.normal(size=(R, n + 1)) + 1j * rng.normal(size=(R, n + 1))
        inits.append((f"unif_{idx}", V))

    return inits


def opt_complex(V0: np.ndarray, R_mat: np.ndarray, blocks, maxiter: int = 80):
    R, np1 = V0.shape
    sz = R * np1
    x0 = np.concatenate([V0.real.ravel(), V0.imag.ravel()])
    def obj(x):
        V = x[:sz].reshape(R, np1) + 1j * x[sz:].reshape(R, np1)
        ic, g = fast_eval.eval_ic_and_grad(V, R_mat, blocks, return_grad=True)
        return -ic, -np.concatenate([g.real.ravel(), g.imag.ravel()])
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-9})
    V_opt = res.x[:sz].reshape(R, np1) + 1j * res.x[sz:].reshape(R, np1)
    return -float(res.fun), V_opt


def _worker_init(args):
    channel, n, R, q0, name, V0, maxiter = args
    R_mat = fast_eval.build_rotation_matrix(n)
    blocks = fast_eval.precompute_channel_tensors(n, q0, channel)
    ic, V_opt = opt_complex(V0, R_mat, blocks, maxiter=maxiter)
    return name, ic, V_opt


def run_regime(channel: str, n: int, R: int, q_seeds=(0.1185, 0.1165)):
    scratch = Path(__file__).resolve().parents[2] / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    R_mat = fast_eval.build_rotation_matrix(n)
    inits = make_structured_inits(n, R, seed=500 + 13 * n + R)

    best_q_overall = -1.0
    best_V_overall = None
    best_ic_overall = -1.0

    # Try starting at q0 in q_seeds; keep top-2 distinct basins and run q-continuation
    for q0 in q_seeds:
        t0 = time.time()
        tasks = [(channel, n, R, q0, name, V0, 75) for name, V0 in inits]
        with mp.Pool(processes=6) as pool:
            results = pool.map(_worker_init, tasks)
        results.sort(key=lambda x: x[1], reverse=True)
        top_name, top_ic, top_V = results[0]
        print(f"[{channel} n={n} R={R}] q0={q0:.4f} top='{top_name}' ic={top_ic:.4e} (2nd='{results[1][0]}' {results[1][1]:.4e}) [{time.time()-t0:.1f}s]", flush=True)

        if top_ic <= 2e-6:
            continue

        # Run q-continuation on top-2 seeds
        for rank_idx, (sname, sic, sV) in enumerate(results[:2]):
            if sic <= 2e-6:
                continue
            q = q0
            V = sV
            local_best = (q, V.copy(), sic)
            for step in (0.0005, 0.0002, 0.00005, 0.00001):
                q += step
                while q < (0.146 if channel == "bb84" else 0.166):
                    blocks = fast_eval.precompute_channel_tensors(n, q, channel)
                    ic, V_new = opt_complex(V, R_mat, blocks, maxiter=90)
                    if ic >= 2e-6:
                        local_best = (q, V_new.copy(), ic)
                        V = V_new
                        print(f"  [{channel} n={n} R={R} s{rank_idx}] q={q:.6f} -> ic={ic:.4e}", flush=True)
                        q += step
                    else:
                        q -= step
                        break
            if local_best[0] > best_q_overall:
                best_q_overall, best_V_overall, best_ic_overall = local_best

        if best_q_overall >= 0.1199:
            break  # already beat L2!

    if best_V_overall is not None:
        rows = [[[float(np.real(z)), float(np.imag(z))] for z in row] for row in best_V_overall]
        out_path = scratch / f"camp_{channel}_n{n}_R{R}.json"
        with open(out_path, "w") as f:
            json.dump({"n": n, "q": f"{best_q_overall:.6f}", "rows": rows}, f)
        print(f"==> SAVED {out_path}: q={best_q_overall:.6f}, ic={best_ic_overall:.4e}", flush=True)
    return best_q_overall, best_ic_overall


def main():
    regimes = [
        ("bb84", 40, 3),
        ("2pauli", 40, 3),
        ("bb84", 42, 3),
        ("2pauli", 42, 3),
        ("bb84", 64, 2),
        ("2pauli", 64, 2),
        ("bb84", 32, 4),
        ("2pauli", 32, 4),
    ]
    for ch, n, R in regimes:
        run_regime(ch, n, R)


if __name__ == "__main__":
    main()
