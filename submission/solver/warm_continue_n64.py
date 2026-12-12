#!/usr/bin/env python3
"""Fine-step warm-start q-continuation from n=64, R=2 campaign checkpoints."""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_eval
import campaign_p12


def warm_continue(channel: str, in_file: str, out_file: str):
    with open(in_file) as f:
        d = json.load(f)
    n = int(d["n"])
    q = float(d["q"])
    V = np.array([[z[0] + 1j * z[1] for z in row] for row in d["rows"]], dtype=np.complex128)
    R_mat = fast_eval.build_rotation_matrix(n)
    blocks0 = fast_eval.precompute_channel_tensors(n, q, channel)
    ic0 = fast_eval.eval_ic_and_grad(V, R_mat, blocks0, return_grad=False)

    ic_pol, V_pol = campaign_p12.opt_complex(V, R_mat, blocks0, maxiter=160)
    if ic_pol > ic0:
        V = V_pol
        ic0 = ic_pol

    best_q, best_V, best_ic = q, V.copy(), ic0
    q_cap = 0.146 if channel == "bb84" else 0.166
    for step in (0.0002, 0.00005, 0.00001):
        q += step
        while q < q_cap:
            blocks = fast_eval.precompute_channel_tensors(n, q, channel)
            ic, V_new = campaign_p12.opt_complex(V, R_mat, blocks, maxiter=160)
            if ic >= 2e-6:
                best_q, best_V, best_ic = q, V_new.copy(), ic
                V = V_new
                q += step
            else:
                q -= step
                break

    rows = [[[float(np.real(z)), float(np.imag(z))] for z in row] for row in best_V]
    with open(out_file, "w") as f:
        json.dump({"n": n, "q": f"{best_q:.6f}", "rows": rows}, f)
    print(f"SAVED {out_file}: q={best_q:.6f}, ic={best_ic:.4e}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: warm_continue_n64.py <bb84|2pauli> <in.json> <out.json>")
        sys.exit(1)
    warm_continue(sys.argv[1], sys.argv[2], sys.argv[3])
