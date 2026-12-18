import os
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

mp.mp.dps = 50

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def make_fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    N_vals = list(range(2, 11))
    for N in N_vals:
        for r in range(1, N + 1):
            if r == 1:
                color = "#8c8c8c"
                marker = "s"
                size = 85
            elif r >= N - 1:
                color = "#1f77b4"
                marker = "o"
                size = 105
            else:
                color = "#d62728"
                marker = "D"
                size = 105
            ax.scatter([N], [r], c=color, marker=marker, s=size, edgecolors="black", linewidths=0.7, zorder=4)

    # Highlight special points
    ax.scatter([4], [2], s=260, facecolors="none", edgecolors="#111111", linewidths=1.8, zorder=5)
    ax.annotate("Threshold (4,2)\nPure-only rigidity (Thm. 5.1(c))",
                xy=(4, 2), xytext=(4.55, 1.05),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"),
                fontsize=8.5, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8dc", ec="#666666", lw=0.7))

    ax.scatter([5], [3], s=240, facecolors="none", edgecolors="#006400", linewidths=1.6, zorder=5)
    ax.annotate("(5,3): First mixed-state\ndisjoint-support zero",
                xy=(5, 3), xytext=(6.0, 2.05),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#006400"),
                fontsize=8.5, ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef9ee", ec="#006400", lw=0.7))

    # Boundary line r = N - 1.5
    xs = [3.5, 10.3]
    ys = [2.0, 8.8]
    ax.plot(xs, ys, linestyle="--", color="#333333", linewidth=1.2, zorder=2)
    ax.text(8.1, 7.25, r"$r = N - 1$ boundary", rotation=40, fontsize=9, color="#333333", ha="center")

    # Legend
    h_ind = plt.Line2D([], [], marker="s", color="w", markerfacecolor="#8c8c8c",
                       markeredgecolor="black", markersize=8, label=r"$r = 1$: Completely indistinguishable")
    h_pos = plt.Line2D([], [], marker="o", color="w", markerfacecolor="#1f77b4",
                       markeredgecolor="black", markersize=8.5, label=r"$r \geq N - 1$: Conjecture holds (Theorem 3.3)")
    h_neg = plt.Line2D([], [], marker="D", color="w", markerfacecolor="#d62728",
                       markeredgecolor="black", markersize=8, label=r"$2 \leq r \leq N - 2$: Refuted (Theorem 4.3)")
    ax.legend(handles=[h_pos, h_neg, h_ind], loc="upper left", frameon=True, framealpha=0.95)

    ax.set_xlim(1.5, 10.6)
    ax.set_ylim(0.4, 10.6)
    ax.set_xticks(range(2, 11))
    ax.set_yticks(range(1, 11))
    ax.set_xlabel(r"Number of input photons $N$")
    ax.set_ylabel(r"Internal-state span dimension $r = \dim \mathrm{span}\{|\phi_1\rangle, \dots, |\phi_N\rangle\}$")
    ax.set_title(r"Sharp $(N, r)$ Phase Diagram of Shchesnovich's Zero-Output-Probability Conjecture")
    ax.grid(True, linestyle=":", alpha=0.45, zorder=1)
    fig.tight_layout()
    out_p = os.path.join(OUT_DIR, "fig1_phase_diagram.pdf")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("Saved", out_p)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # Panel (a): Exact mpmath fragility curve P_4(delta) and P_5(delta) on log-log scale for delta in [1e-4, 20]
    exps = [mp.mpf(-4) + mp.mpf(i) * mp.mpf("5.3") / 200 for i in range(201)]
    deltas = [mp.power(10, e) for e in exps]
    p4_vals = [float((d * d) / (mp.mpf(6250) * (d * d + 18 * d + 82))) for d in deltas]
    p5_vals = [float((mp.mpf(2267) * d * d) / (mp.mpf(42968750) * (d * d + 18 * d + 82))) for d in deltas]
    d_floats = [float(d) for d in deltas]

    ax1.loglog(d_floats, p4_vals, color="#d62728", lw=2.0, label=r"$P_4(\delta)$ on $U_4$ ($N=4, r=2$)")
    ax1.loglog(d_floats, p5_vals, color="#1f77b4", lw=2.0, linestyle="--", label=r"$P_5(\delta)$ on $U_5$ ($N=5, r=3$)")

    # Reference horizontal lines
    p_antihom = float(mp.mpf(3969) / 256250)
    p_dist4 = float(mp.mpf(337) / 2500)
    ax1.axhline(p_antihom, color="#2ca02c", linestyle=":", lw=1.5,
                label=r"Anti-HOM $P_4(\phi_4{=}\phi_1) = 3969/256250$")
    ax1.axhline(p_dist4, color="#555555", linestyle="-.", lw=1.3,
                label=r"$P_{\mathrm{dist}}(U_4) = 337/2500$")

    ax1.set_xlabel(r"Partial-distinguishability perturbation $\delta > 0$")
    ax1.set_ylabel(r"Collision-free output probability $P(\delta)$")
    ax1.set_title(r"(a) Exact Fragility $P(\delta) \propto \delta^2$ and Anti-HOM Revival")
    ax1.set_xlim(1e-4, 20.0)
    ax1.set_ylim(1e-15, 0.5)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel (b): N=6 genuinely collective W_3 circulant 6 permutation amplitudes (exact rational * 3773)
    labels = [r"$(1,2,3)$", r"$(1,3,2)$", r"$(2,1,3)$", r"$(2,3,1)$", r"$(3,1,2)$", r"$(3,2,1)$"]
    # Exact numerators over 3773:
    nums = [-2511, -1053, 2790, -684, 3510, -2052]
    vals = [float(mp.mpf(n) / 3773) for n in nums]
    colors = ["#1f77b4" if v > 0 else "#d62728" for v in vals]
    bars = ax2.bar(range(6), vals, color=colors, edgecolor="black", linewidth=0.8, width=0.62, zorder=3)
    ax2.axhline(0, color="black", lw=1.0, zorder=4)
    for idx, (bar, num, val) in enumerate(zip(bars, nums, vals)):
        va = "bottom" if val > 0 else "top"
        offset = 0.03 if val > 0 else -0.03
        ax2.text(idx, val + offset, f"{num:+d}", ha="center", va=va, fontsize=8.3, fontweight="bold")
    ax2.set_xticks(range(6))
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(-0.95, 1.15)
    ax2.set_xlabel(r"Permutation $\sigma \in S_3$ (numerators over $3773$)")
    ax2.set_ylabel(r"Unnormalized term $\widehat{T}_\sigma = \prod_{k=1}^3 (C_3)_{k,\sigma(k)} \widehat{D}_{k,\sigma(k)}$")
    ax2.set_title(r"(b) $N=6$ Circulant $C_3$ Cancellation ($\sum_{\sigma \in S_3} \widehat{T}_\sigma = 0$)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.text(2.5, 0.98, r"All $6$ terms & all $62$ proper subsets nonzero; $P_{\mathrm{dist}} = 51337/941192$",
             ha="center", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.25", fc="#f4f4f4", ec="#888888", lw=0.7))

    fig.tight_layout()
    out_p = os.path.join(OUT_DIR, "fig2_fragility_and_antihom.pdf")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    make_fig1()
    make_fig2()