# Sharp All-Dimension Resolution of Shchesnovich's Zero-Output-Probability Conjecture

**Author:** Lluis Eriksson

This repository contains the complete LaTeX manuscript, exact rational verification suite, 60-digit numerical cross-checks, adversarial unit tests, figure generators, and standalone `Init`-only Lean 4.36.0 formalization for:

> **Sharp All-Dimension Resolution of Shchesnovich's Zero-Output-Probability Conjecture in Multi-Photon Linear Optics**

## Summary of Main Results

We completely resolve V. S. Shchesnovich's 2015 zero-output-probability conjecture (*Phys. Rev. A* **91**, 013844, 2015; reaffirmed in *New J. Phys.* **25**, 093047, 2023) across every photon number $N \ge 2$ and every internal-state span dimension $r = \dim\operatorname{span}\{|\phi_1\rangle,\dots,|\phi_N\rangle\} \in \{1,\dots,N\}$:

1. **Theorem 3.2 (Universal necessary condition):** For all $N \ge 1$, all $N \times N$ transition submatrices $A = U[\mathbf{m}\mid\mathbf{n}]$ (collision-free or bunched), and all pure or product-mixed internal states, $P = 0 \implies \operatorname{per}(A) = 0$ ($P_{\mathrm{indist}} = 0$).
2. **Theorem 3.3 (Positive regime $r \ge N - 1$ and all $N \le 3$):** Whenever the input states are pairwise linearly independent with span dimension $r \ge N - 1$, $P = 0 \iff P_{\mathrm{dist}}(A) = 0$. In particular, Shchesnovich's conjecture holds unconditionally for all $N \le 3$, all unitaries with arbitrary zero entries, all bunched configurations, and all pure or product-mixed states.
3. **Theorems 4.3 & 4.4 (Complete all-$(N, r)$ refutation for $N \ge 4, 2 \le r \le N - 2$ and collective even-$N$ cancellation):** Both clauses of the conjecture fail for every $(N, r)$ with $N \ge 4$ and $2 \le r \le N - 2$, witnessed by explicit connected square special-orthogonal interferometers $U_N \in \mathrm{SO}(N)$ with strictly partially distinguishable photons ($0 < |\langle\phi_a|\phi_b\rangle| < 1$), $P = 0$, $P_{\mathrm{dist}}(U_N) = \frac{1}{4}(337/625)^{N-3} > 0$, immediate quadratic revival $P(\delta) > 0$, and an anti-HOM revival when two photons are made identical. Moreover, for every even $N = 2m \ge 4$, $U_{2m}(W_m) \in \mathrm{SO}(2m)$ yields genuinely collective $2m$-photon cancellation with all $2^{m-1}$ supported summands strictly nonzero (and exhaustive 62-subset minimality for the dense $N=6$ circulant $C_3$).
4. **Theorem 5.1 (Projective invariance, cross-ratio law, and mixed-state rigidity):** $\mathrm{GL}(r,\mathbb{C})$ invariance of the zero locus, exact cross-ratio law $\kappa = \tan^2\alpha$ and balanced-splitter Plucker obstruction at $N = 4$, and a sharp mixed-state rigidity dichotomy between $N = 4$ (pure-only for disjoint supports) and $N \ge 5$ ($N - 4$ strictly mixed photons).

## Verification Layers & Reproduction

```bash
# 1. Exact rational verification (zero float literals/coercions/imports)
python verify/ast_audit.py verify/verify_zero_float.py
python verify/verify_zero_float.py

# 2. 60-digit high-precision cross-check
python verify/hp_check.py

# 3. Adversarial pytest suite (warnings as errors)
pytest -W error -v tests/test_suite.py

# 4. LaTeX table/constant parity and branding audit
python verify/check_tex_parity.py

# 5. Standalone Init-only Lean 4.36.0 build and axiom audit
cd lean
lean -DwarningAsError=true -o ShchesnovichZeroProb.olean ShchesnovichZeroProb.lean
LEAN_PATH=. lean -DwarningAsError=true AuditAxioms.lean
```

All 12 Lean 4.36.0 theorems depend strictly on standard constructive axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$ (zero `Classical.choice`, zero `sorry`, zero `admit`, zero `native_decide`).

## License

MIT License (2026 Lluis Eriksson).
