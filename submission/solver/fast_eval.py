#!/usr/bin/env python3
"""Fast vectorized Schur-block coherent information evaluator & gradient for Problem 12."""
import math
import numpy as np


def channel_params(channel: str, q: float):
    if channel == "bb84":
        alpha = (1.0 - q) ** 2 + q ** 2
        beta = 2.0 * q * (1.0 - q)
        gamma = 1.0 - 2.0 * q
    elif channel == "2pauli":
        alpha = 1.0 - 2.0 * q
        beta = 2.0 * q
        gamma = 1.0 - 2.0 * q
    else:
        raise ValueError(f"Unknown channel: {channel}")
    eps = alpha * alpha + beta * beta - gamma * gamma
    return alpha, beta, gamma, eps


def build_rotation_matrix(n: int) -> np.ndarray:
    """
    Returns R_mat of shape (n+1, n+1) complex128 such that
    W = R_mat @ U where U[k] = V[k] / sqrt(C(n,k)) and 2^{-n/2} is included.
    Specifically R_mat[j, k] = 2^{-n/2} * [x^k] (1 - i x)^{n-j} (1 + i x)^j / sqrt(C(n,k)).
    """
    # Compute polynomial coefficients in float64; note max |G[j,k]| <= 2^n,
    # and we divide by sqrt(C(n,k)) * 2^{n/2} to keep everything O(1)!
    # Even better: do it in log/scaled form or directly since 2^64 ~ 1.8e19 fits in float64 easily!
    G = np.zeros((n + 1, n + 1), dtype=np.complex128)
    for j in range(n + 1):
        p = np.array([1.0 + 0j], dtype=np.complex128)
        for factor in ([-1j] * (n - j) + [1j] * j):
            np_ = np.zeros(len(p) + 1, dtype=np.complex128)
            np_[:-1] += p
            np_[1:] += factor * p
            p = np_
        G[j, :] = p
    # Divide by sqrt(C(n, k)) * 2^{n/2}
    scale_k = np.array([math.exp(-0.5 * math.lgamma(n + 1) + 0.5 * math.lgamma(k + 1) + 0.5 * math.lgamma(n - k + 1) - 0.5 * n * math.log(2.0)) for k in range(n + 1)])
    # Wait: 1/sqrt(C(n,k)) = sqrt(k!(n-k)!/n!)
    return G * scale_k[None, :]


def precompute_channel_tensors(n: int, q: float, channel: str):
    """
    Precompute Schur-block transition tensors for fixed (n, q, channel).
    Returns list of (m, d, mult, K_scaled) where K_scaled has shape (d+1, d+1, n+1)
    and includes sqrt(C(d, r) / C(d, c)) so that:
    M[i, r, j, c] = sum_l (W[i, l + r - c] * conj(W[j, l])) * K_scaled[r, c, l].
    Wait: we can even index by s = r - c, l!
    Actually K_scaled[r, c, l] of shape (d+1, d+1, n+1) is tiny: for n=64, sum_m (d+1)^2*(n+1) ~ 46000*65 ~ 3M floats (~24 MB).
    """
    alpha, beta, gamma, eps = channel_params(channel, q)
    # Precompute log factorials for numerical stability up to n=64
    lg = [math.lgamma(k + 1) for k in range(n + 1)]
    def comb_f(a, b):
        if b < 0 or b > a:
            return 0.0
        return math.exp(lg[a] - lg[b] - lg[a - b])

    blocks = []
    det1 = np.array([alpha * beta, eps, alpha * beta], dtype=np.float64)
    p_a = np.array([alpha, beta], dtype=np.float64)
    p_b = np.array([beta, alpha], dtype=np.float64)

    detm = np.array([1.0], dtype=np.float64)
    for m in range(n // 2 + 1):
        d = n - 2 * m
        mult = comb_f(n, m) - (comb_f(n, m - 1) if m > 0 else 0.0)
        # Gp[e][f] for e+f <= d
        Gp = []
        base = detm
        for e in range(d + 1):
            row = [base]
            cur = base
            for _ in range(d - e):
                cur = np.convolve(cur, p_b)
                row.append(cur)
            Gp.append(row)
            base = np.convolve(base, p_a)

        gpow = [gamma ** k for k in range(2 * d + 2)]
        K = np.zeros((d + 1, d + 1, n + 1), dtype=np.float64)
        for r in range(d + 1):
            for c in range(d + 1):
                ratio = math.exp(0.5 * (lg[d] - lg[r] - lg[d - r] - (lg[d] - lg[c] - lg[d - c])))
                for a_ in range(max(0, c - r), min(c, d - r) + 1):
                    coef = comb_f(d - r, a_) * comb_f(r, c - a_) * gpow[r - c + 2 * a_] * ratio
                    g = Gp[d - r - a_][c - a_]
                    K[r, c, a_:a_ + len(g)] += coef * g
        blocks.append((m, d, mult, K))
        if m < n // 2:
            detm = np.convolve(detm, det1)
    return blocks


def _entropy_and_grad(H: np.ndarray):
    """
    For Hermitian PSD matrix H, returns (S, dS_dH) where S = -Tr(H log2 H)
    and dS_dH is the Hermitian matrix such that dS = Re Tr(dS_dH @ dH).
    """
    evals, evecs = np.linalg.eigh(H)
    evals_c = np.clip(evals, 0.0, None)
    mask = evals_c > 1e-300
    inv_ln2 = 1.0 / math.log(2.0)
    S = -np.sum(evals_c[mask] * np.log2(evals_c[mask]))
    # f'(lam) = -(log2(lam) + 1/ln2); for zero eigenvalues, cap safely at 0 (or -log2(1e-300))
    fp = np.zeros_like(evals)
    fp[mask] = -(np.log2(evals_c[mask]) + inv_ln2)
    # dS_dH = V diag(fp) V^dag
    dS = (evecs * fp[None, :]) @ evecs.conj().T
    return float(S), dS


def eval_ic_and_grad(V: np.ndarray, R_mat: np.ndarray, blocks, return_grad: bool = True):
    """
    V: shape (R, n+1) complex128 (need not be normalized).
    Returns (ic, grad_V) where grad_V has shape (R, n+1) complex128 (or just ic if not return_grad).
    """
    R, np1 = V.shape
    n = np1 - 1
    norm2 = float(np.sum(V.real ** 2 + V.imag ** 2))
    inv_norm = 1.0 / math.sqrt(norm2)
    Vn = V * inv_norm  # normalized V

    # W: shape (R, n+1)
    W = Vn @ R_mat.T

    # Build P_sl[i, j, s_idx, l] = W[i, l + s] * conj(W[j, l]) for s in [-n, n]
    # Better: for each s in [-n, n], P_s[i, j, l]
    # Actually, let's build P of shape (2*n+1, R, R, n+1) where index s+n corresponds to s
    P = np.zeros((2 * n + 1, R, R, n + 1), dtype=np.complex128)
    for s in range(-n, n + 1):
        l_min = max(0, -s)
        l_max = min(n, n - s) + 1
        # W[:, l+s] has shape (R, L), conj(W[:, l]) has shape (R, L)
        P[s + n, :, :, l_min:l_max] = W[:, l_min + s:l_max + s][:, None, :] * np.conj(W[:, l_min:l_max])[None, :, :]

    ic = 0.0
    grad_W = np.zeros_like(W) if return_grad else None

    for m, d, mult, K in blocks:
        # We need M[i, r, j, c] = sum_l P[r - c + n, i, j, l] * K[r, c, l]
        # Notice r - c ranges in [-d, d]. Let's gather P_rc of shape (d+1, d+1, R, R, n+1)? No, too big if done naively!
        # Instead, group by s = r - c!
        # For each s in range(-d, d+1):
        #   r goes from max(0, s) to min(d, d+s), c = r - s.
        #   K_s has shape (len_r, n+1), P_s has shape (R, R, n+1).
        #   Then (R, R, n+1) @ (n+1, len_r) -> (R, R, len_r)! Super fast!
        M = np.zeros((R, d + 1, R, d + 1), dtype=np.complex128)
        for s in range(-d, d + 1):
            r0 = max(0, s)
            r1 = min(d, d + s) + 1
            rs = np.arange(r0, r1)
            cs = rs - s
            # K[rs, cs, :] has shape (len_r, n+1)
            # P[s+n] has shape (R, R, n+1)
            blk = P[s + n] @ K[rs, cs, :].T  # (R, R, len_r)
            M[:, rs, :, cs] = blk.transpose(2, 0, 1)

        J_mat = M.reshape(R * (d + 1), R * (d + 1))
        J_mat = 0.5 * (J_mat + J_mat.conj().T)
        O_mat = np.trace(M, axis1=0, axis2=2)  # (d+1, d+1)
        O_mat = 0.5 * (O_mat + O_mat.conj().T)

        if return_grad:
            sj, dSj = _entropy_and_grad(J_mat)
            so, dSo = _entropy_and_grad(O_mat)
            ic += mult * (so - sj)
            # dIc_dM = mult * (delta_ij * dSo - dSj)
            dM = -mult * dSj.reshape(R, d + 1, R, d + 1)
            for i in range(R):
                dM[i, :, i, :] += mult * dSo
            # Backprop through M -> P -> W:
            # M[i, r, j, c] = sum_l W[i, l+r-c] * conj(W[j, l]) * K[r, c, l]
            # So dL/dW[i, k] += sum_{r,c,j} dM[i, r, j, c] * W[j, k - (r-c)] * K[r, c, k - (r-c)]  (wait: check conjugation!)
            # Careful: for real-valued L(M), dL = Re Tr(dM^dag dM_var) = Re sum dM[i,r,j,c]^* dM_var[i,r,j,c]
            # Since dM is Hermitian (dM[i,r,j,c]^* = dM[j,c,i,r]),
            # dL = Re sum_{i,r,j,c,l} dM[j,c,i,r] * K[r,c,l] * (dW[i,l+s] * conj(W[j,l]) + W[i,l+s] * conj(dW[j,l]))
            # Using dM[j,c,i,r] = conj(dM[i,r,j,c]):
            # Term 1 (dW): conj(dM[i,r,j,c]) * K[r,c,l] * conj(W[j,l]) -> conjugate for Wirtinger dL/d(W^*):
            # Actually, for real f(W), df = Re sum (g_W^* dW) => g_W = 2 * df/d(W^*)!
            # Let's just use dL = 2 Re sum g_W^* dW? Wait: scipy expects df/d(Re W) and df/d(Im W).
            # If df = Re sum A * dW = Re sum (conj(A))^* dW, then df/d(Re W) = Re(conj(A)) = Re(A), and df/d(Im W) = Re(i * A) = -Im(A)!
            # So if we compute A[i, k] = coef of dW[i, k] in df = Re sum A * dW, then grad_W = conj(A)!
            # Let's check:
            # df = Re sum_{i,r,j,c,l} dM[j,c,i,r] * K[r,c,l] * (dW[i,l+s] * conj(W[j,l]) + W[i,l+s] * conj(dW[j,l]))
            # For Term 1: A1[i, l+s] += dM[j,c,i,r] * conj(W[j,l]) * K[r,c,l]
            #   => conj(A1[i, l+s]) = dM[i,r,j,c] * W[j,l] * K[r,c,l]
            # For Term 2: Re(dM[j,c,i,r] * W[i,l+s] * conj(dW[j,l])) = Re(conj(dM[j,c,i,r]) * conj(W[i,l+s]) * dW[j,l])
            #   => conj(A2[j, l]) = dM[j,c,i,r] * W[i,l+s] * K[r,c,l]
            # Notice Term 1 and Term 2 are IDENTICAL by swapping (i,r) <-> (j,c) and s <-> -s!
            # So total grad_W[i, k] = 2 * sum_{r,c,j} dM[i, r, j, c] * W[j, k - (r-c)] * K[r, c, k - (r-c)]!
            for s in range(-d, d + 1):
                r0 = max(0, s)
                r1 = min(d, d + s) + 1
                rs = np.arange(r0, r1)
                cs = rs - s
                # dM[:, rs, :, cs] has shape (len_r, R, R) -> transpose to (R, R, len_r)
                dM_s = dM[:, rs, :, cs].transpose(1, 2, 0)
                # Contract over len_r with K[rs, cs, :] (len_r, n+1) -> G_s of shape (R, R, n+1)
                G_s = dM_s @ K[rs, cs, :]  # (R, R, n+1)
                l_min = max(0, -s)
                l_max = min(n, n - s) + 1
                # grad_W[i, l+s] += 2 * sum_j G_s[i, j, l] * W[j, l]
                grad_W[:, l_min + s:l_max + s] += 2.0 * np.einsum("ijl,jl->il", G_s[:, :, l_min:l_max], W[:, l_min:l_max])
        else:
            ej = np.linalg.eigvalsh(J_mat)
            eo = np.linalg.eigvalsh(O_mat)
            ej = ej[ej > 1e-300]
            eo = eo[eo > 1e-300]
            sj = -np.sum(ej * np.log2(ej))
            so = -np.sum(eo * np.log2(eo))
            ic += mult * (so - sj)

    if not return_grad:
        return float(ic)

    # Backprop grad_W -> grad_Vn -> grad_V
    # W = Vn @ R_mat.T => df = Re sum grad_W^* dW = Re sum (grad_W @ R_mat^*)^* dVn
    grad_Vn = grad_W @ np.conj(R_mat)
    # Vn = V / ||V|| => dVn = (dV - Vn * Re<Vn, dV>) / ||V||
    dot = float(np.sum(Vn.real * grad_Vn.real + Vn.imag * grad_Vn.imag))
    grad_V = (grad_Vn - Vn * dot) * inv_norm
    return float(ic), grad_V


if __name__ == "__main__":
    import argparse
    import os
    import sys
    from fractions import Fraction
    from pathlib import Path

    default_checker_dir = Path(
        os.environ.get("P12_CHECKER_DIR", Path(__file__).resolve().parents[2] / "tests")
    )
    parser = argparse.ArgumentParser(description="Standalone fast_eval self-test against task checker.")
    parser.add_argument(
        "--checker-dir",
        type=Path,
        default=default_checker_dir,
        help="Directory containing check.py (or set P12_CHECKER_DIR).",
    )
    args = parser.parse_args()

    checker_dir = args.checker_dir.resolve()
    if not (checker_dir / "check.py").is_file():
        raise FileNotFoundError(
            f"Task checker not found at {checker_dir / 'check.py'}; "
            "pass --checker-dir or set P12_CHECKER_DIR."
        )
    sys.path.insert(0, str(checker_dir))
    import check

    n = 8
    q = 0.111
    c = math.cos(math.pi / 4)
    s = math.sin(math.pi / 4)
    rows = []
    for sign in (1, -1):
        rows.append([[math.sqrt(math.comb(n, k)) * (c ** (n - k)) * ((sign * s) ** k), 0.0] for k in range(n + 1)])

    V = np.array([[complex(x[0], x[1]) for x in row] for row in rows], dtype=np.complex128)
    R_mat = build_rotation_matrix(n)
    for ch in ("bb84", "2pauli"):
        blocks = precompute_channel_tensors(n, q, ch)
        ic_fast, grad = eval_ic_and_grad(V, R_mat, blocks, return_grad=True)
        lo, hi = check.certify(ch, n, Fraction(111, 1000), rows)
        mid = float((lo + hi) / 2)
        print(f"{ch}: fast={ic_fast:.15f}, check_mid={mid:.15f}, diff={abs(ic_fast - mid):.3e}")
        # Finite-difference gradient check
        rng = np.random.default_rng(0)
        dV = rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape)
        eps_fd = 1e-7
        ic_p = eval_ic_and_grad(V + eps_fd * dV, R_mat, blocks, return_grad=False)
        ic_m = eval_ic_and_grad(V - eps_fd * dV, R_mat, blocks, return_grad=False)
        fd = (ic_p - ic_m) / (2 * eps_fd)
        an = float(np.sum(grad.real * dV.real + grad.imag * dV.imag))
        print(f"   grad check: fd={fd:.10f}, an={an:.10f}, rel_err={abs(fd - an) / max(1e-12, abs(an)):.3e}")
