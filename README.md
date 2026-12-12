# Physics Commons Problem 12: Certified Positive Quantum Capacity at High Pauli Noise

**Contributor:** Demetrio Belenky | Independent researcher | radiatus-generis | solver

---

## Verified Results & Certificate Summary

Verified locally with `RSI_CHECK_THREADS=8 RSI_CHECK_WORKERS=8 python3 -I tests/check.py submission/`:

- **Valid:** `true`
- **Level:** `A`
- **Milestone:** `L2` (exceeds both fixed published records)
- **Score:** `16.16195059655198` (exact rational `51220234820/3169186449`)
- **Records version:** `59241df312c0`

| Channel | Certificate | $n$ | Rows ($R$) | Certified $q$ | Exact Rational $q$ | Gain Over Record | $I_c$ Lower Bound | $I_c$ Upper Bound | Route | Check Time |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| **BB84** | `submission/bb84.json` | 64 | 2 | `0.122900` | `1229/10000` | `+30197/10000000` (`+0.0030197`) | `2.123925549e-6` | `2.123987967e-6` | `interval` | `502.974 s` |
| **Two-Pauli** | `submission/2pauli.json` | 64 | 2 | `0.121430` | `12143/100000` | `+4177/2000000` (`+0.0020885`) | `2.026912372e-6` | `2.026974766e-6` | `interval` | `470.488 s` |

### Exact Checker Verdict

```json
{"valid": true, "level": "A", "milestone": "L2", "score": 16.16195059655198, "message": "positive coherent information certified; using built-in record ledger", "records_version": "59241df312c0", "channels": {"bb84": {"q": "1229/10000", "gain_over_record": "30197/10000000", "n": 64, "rank_bound": 2, "ic_lower": "0.000002123925549", "ic_upper": "0.000002123987967", "seconds": 502.974, "route": "interval"}, "2pauli": {"q": "12143/100000", "gain_over_record": "4177/2000000", "n": 64, "rank_bound": 2, "ic_lower": "0.000002026912372", "ic_upper": "0.000002026974766", "seconds": 470.488, "route": "interval"}}, "exact_score": "51220234820/3169186449"}
```

---

## Methodology & Code Structure

Both certificates are rank-2 ($R = 2$) permutation-symmetric inputs on $n = 64$ channel uses ($n \times R = 128$, the maximum numerical work budget), represented in the normalized $Z$-basis Dicke basis $\{|D_k\rangle\}_{k=0}^{n}$:

- **Schur-Weyl / Dicke-basis reduction (`submission/solver/fast_eval.py`):** Precomputes the exact Schur-block channel tensors and rotation matrix for the BB84 channel $\big((1-q)^2, q(1-q), q^2, q(1-q)\big)$ and two-Pauli channel $(1-2q, q, 0, q)$, evaluating the coherent information $I_c = S(\mathcal{N}_q^{\otimes n}(\rho)) - S((\mathrm{id}_R \otimes \mathcal{N}_q^{\otimes n})(|\psi\rangle\langle\psi|))$ and its exact analytical gradient with respect to the complex Dicke-basis row amplitudes $V \in \mathbb{C}^{R \times (n+1)}$.
- **Structured multi-start & $q$-continuation (`submission/solver/campaign_p12.py`):** Evaluates structured initializations (reflection-symmetric/spin-flip codewords, concatenated repetition/cat-code Dicke projections, trigonometric phase profiles, and binomial/uniform complex Gaussian seeds) using L-BFGS-B at initial noise levels $q_0 \in \{0.1185, 0.1165\}$, followed by adaptive step-size $q$-continuation (`0.0005`, `0.0002`, `0.00005`, `0.00001`) maintaining $I_c \ge 2 \times 10^{-6}$ for safe interval certification.
- **Fine-step warm-start continuation (`submission/solver/warm_continue_n64.py`):** Polishes the $n = 64, R = 2$ campaign optima with `maxiter=160` and fine step sizes `(0.0002, 0.00005, 0.00001)`, advancing BB84 from `q = 0.122820` to `0.122900` and two-Pauli from `q = 0.121390` to `0.121430`.

---

## Reproducibility & Verification Workflow

```bash
# 1. Run the multi-start + q-continuation campaign (saves checkpoints to scratch/)
python3 submission/solver/campaign_p12.py

# 2. (Optional) Run fine-step warm-start q-continuation on n=64, R=2 checkpoints
python3 submission/solver/warm_continue_n64.py bb84 scratch/camp_bb84_n64_R2.json submission/bb84.json
python3 submission/solver/warm_continue_n64.py 2pauli scratch/camp_2pauli_n64_R2.json submission/2pauli.json

# 3. Certify with the official outward-rounded interval checker
RSI_CHECK_THREADS=8 RSI_CHECK_WORKERS=8 python3 -I tests/check.py submission/
```

---

## Literature Citations & Prior Records

- **DiVincenzo, Shor, and Smolin (1998):** *Quantum-channel capacity of very noisy channels*, Phys. Rev. A **57**, 830 — first demonstration of degenerate quantum codes achieving positive coherent information beyond the hashing bound.
- **Smith and Smolin (2007):** *Degenerate quantum codes for Pauli channels*, Phys. Rev. Lett. **98**, 030501 — structured concatenated repetition/cat-code constructions for Pauli channels.
- **Fern and Whaley (2008):** *Lower bounds on the nonzero capacity of Pauli channels*, Phys. Rev. A **78**, 062335 — systematic finite-block lower bounds on Pauli channel capacity thresholds.
- **Leditzky, Leung, and Smith (2018):** *Dephrasure channel and superadditivity of coherent information*, Phys. Rev. Lett. **121**, 160501; and **Bausch and Leditzky (2021):** *Error thresholds for arbitrary Pauli noise*, SIAM J. Comput. **50**, 1410 — symmetric-subspace and tensor-network methods for Pauli noise thresholds.
- **Benchmark Record References (fixed in `task.md` / `tests/proposal.md`):**
  - `arXiv:2610.24944` (Appendix A.11): `q = 0.1198803` (BB84) and `q = 0.1193415` (two-Pauli) at `n = 40`.
  - `arXiv:2605.09138`: `q = 0.118371` (BB84) and `q = 0.118067` (two-Pauli) at `n = 30`.

---

## AI & Tooling Credits / Provenance

- **Tools used:** Python 3, NumPy, SciPy (`L-BFGS-B`), Google Cloud VM, and Google Antigravity (`agy`) CLI with Gemini models.
- **Provenance:** All solver scripts (`fast_eval.py`, `campaign_p12.py`, `warm_continue_n64.py`) and both submitted input-state certificates (`submission/bb84.json`, `submission/2pauli.json`) were synthesized and verified from scratch using only `task.md` and `tests/check.py`, without downloading published input-state data, answer certificates, or external author repositories.

---

## License & Materials

- **Code (`submission/solver/*.py`):** Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).
- **Text and data artifacts (`README.md`, `submission/bb84.json`, `submission/2pauli.json`):** Licensed under CC BY 4.0.
