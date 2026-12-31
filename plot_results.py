"""
plot_results.py — Steps 5 & 6 Figures for heavyhex-dag-router

Reads results/ablation_metrics.csv and results/hardware_validation.csv
and generates four 300-DPI, colorblind-safe Matplotlib figures formatted
for a single-column Springer LNNS manuscript:
  - results/fig1_cz_ablation.png         (Grouped CZ ablation bars)
  - results/fig2_scaling.png             (CZ & 2Q depth scaling, n = 6..16)
  - results/fig3_fidelity_and_time.png   (Estimated fidelity & compile time)
  - results/fig4_hardware_validation.png (Live ibm_fez 156Q Heron r2 validation)
"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt

INPUT_CSV = os.path.join("results", "ablation_metrics.csv")
HW_CSV = os.path.join("results", "hardware_validation.csv")
OUT_DIR = "results"

BACKENDS = ["fake_torino", "fake_marrakesh"]
BACKEND_TITLES = {
    "fake_torino": "IBM FakeTorino (133Q Heron)",
    "fake_marrakesh": "IBM FakeMarrakesh (156Q Heron)",
}

PIPELINES = ["Baseline", "Layout_Only", "Full_HeavyHex_Router"]
PIPE_LABELS = {
    "Baseline": "Baseline (opt=3)",
    "Layout_Only": "Layout Only (Stage 1)",
    "Full_HeavyHex_Router": "Full Router (Stage 1+2)",
}

# Colorblind-safe palette + distinct markers for grayscale readability
PIPE_COLORS = {
    "Baseline": "#4C72B0",
    "Layout_Only": "#DD8452",
    "Full_HeavyHex_Router": "#2A9D8F",
}
PIPE_MARKERS = {
    "Baseline": "o",
    "Layout_Only": "s",
    "Full_HeavyHex_Router": "^",
}
PIPE_LINESTYLES = {
    "Baseline": "--",
    "Layout_Only": ":",
    "Full_HeavyHex_Router": "-",
}


def load_rows(filepath):
    """Load ablation_metrics.csv into a plain list of typed dicts."""
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "circuit_name": r["circuit_name"],
                "graph_type": r["graph_type"],
                "num_qubits": int(r["num_qubits"]),
                "p": int(r["p"]),
                "backend": r["backend"],
                "pipeline": r["pipeline"],
                "cz_count": int(r["cz_count"]),
                "total_depth": int(r["total_depth"]),
                "depth_2q": int(r["depth_2q"]),
                "est_fidelity": float(r["est_fidelity"]),
                "compile_time_ms": float(r["compile_time_ms"]),
            })
    return rows


def load_hw_rows(filepath):
    """Load hardware_validation.csv into a plain list of typed dicts."""
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "backend": r["backend"],
                "circuit_name": r["circuit_name"],
                "pipeline": r["pipeline"],
                "cz_count": int(r["cz_count"]),
                "depth_2q": int(r["depth_2q"]),
                "mean_cut": float(r["mean_cut"]),
                "c_max": int(r["c_max"]),
                "ideal_ratio": float(r["ideal_ratio"]),
                "approx_ratio": float(r["approx_ratio"]),
                "p_opt": float(r["p_opt"]),
                "tvd": float(r["tvd"]),
            })
    return rows


def mean(values):
    """Return arithmetic mean of a non-empty list of numbers."""
    return sum(values) / len(values)


def setup_springer_style():
    """Apply clean, crisp publication defaults for Springer LNNS."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def plot_fig1_cz_ablation(rows):
    """Figure 1: Grouped bar chart comparing mean CZ count across 3 ablation tiers."""
    categories = [
        ("3-Regular\n(12 circuits)", lambda r: r["graph_type"] == "3-regular"),
        ("Erdős–Rényi\n(8 circuits)", lambda r: r["graph_type"] == "erdos-renyi"),
        ("Overall Mean\n(20 circuits)", lambda r: True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    x = np.arange(len(categories))
    width = 0.25

    for ax, backend in zip(axes, BACKENDS):
        b_rows = [r for r in rows if r["backend"] == backend]

        for idx, pipe in enumerate(PIPELINES):
            vals = [
                mean([r["cz_count"] for r in b_rows if r["pipeline"] == pipe and filt(r)])
                for _, filt in categories
            ]
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                label=PIPE_LABELS[pipe],
                color=PIPE_COLORS[pipe],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 2.5,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

        ax.set_title(BACKEND_TITLES[backend], fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in categories])
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Mean Native CZ Gate Count")
    axes[0].set_ylim(0, 215)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = os.path.join(OUT_DIR, "fig1_cz_ablation.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig2_scaling(rows):
    """Figure 2: 2x2 scaling curves across n = 6..16 for CZ count and 2Q depth."""
    qubit_sizes = sorted(set(r["num_qubits"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True)

    panel_titles = [
        ["(a) FakeTorino (133Q) — CZ Count", "(b) FakeTorino (133Q) — 2Q Depth"],
        ["(c) FakeMarrakesh (156Q) — CZ Count", "(d) FakeMarrakesh (156Q) — 2Q Depth"],
    ]

    for row_idx, backend in enumerate(BACKENDS):
        b_rows = [r for r in rows if r["backend"] == backend]

        for col_idx, (metric, ylabel) in enumerate([
            ("cz_count", "Mean Native CZ Count"),
            ("depth_2q", "Mean 2Q Circuit Depth"),
        ]):
            ax = axes[row_idx][col_idx]

            for pipe in PIPELINES:
                y_vals = [
                    mean([r[metric] for r in b_rows if r["pipeline"] == pipe and r["num_qubits"] == n])
                    for n in qubit_sizes
                ]
                ax.plot(
                    qubit_sizes,
                    y_vals,
                    label=PIPE_LABELS[pipe],
                    color=PIPE_COLORS[pipe],
                    marker=PIPE_MARKERS[pipe],
                    linestyle=PIPE_LINESTYLES[pipe],
                    linewidth=1.8,
                    markersize=5.2,
                    zorder=3,
                )

            ax.set_ylabel(ylabel)
            ax.set_xticks(qubit_sizes)
            ax.set_axisbelow(True)
            ax.set_title(panel_titles[row_idx][col_idx], fontweight="bold", fontsize=9.5, pad=6)

            if row_idx == 1:
                ax.set_xlabel("Circuit Width (Number of Logical Qubits $n$)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.2, h_pad=1.6)

    out_path = os.path.join(OUT_DIR, "fig2_scaling.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig3_fidelity_and_time(rows):
    """Figure 3: Estimated circuit fidelity and wall-clock compile time (ms)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    x = np.arange(len(BACKENDS))
    x_labels = ["FakeTorino\n(133Q)", "FakeMarrakesh\n(156Q)"]
    width = 0.25

    ax_fid = axes[0]
    for idx, pipe in enumerate(PIPELINES):
        vals = [
            mean([r["est_fidelity"] for r in rows if r["backend"] == b and r["pipeline"] == pipe])
            for b in BACKENDS
        ]
        bars = ax_fid.bar(
            x + (idx - 1) * width, vals, width=width,
            label=PIPE_LABELS[pipe], color=PIPE_COLORS[pipe],
            edgecolor="black", linewidth=0.5, zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax_fid.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=7.5)

    ax_fid.set_title("(a) Mean Estimated Circuit Fidelity", fontweight="bold")
    ax_fid.set_ylabel(r"Estimated Fidelity $\Pi_g(1 - \epsilon_g)$")
    ax_fid.set_xticks(x)
    ax_fid.set_xticklabels(x_labels)
    ax_fid.set_ylim(0, 0.90)
    ax_fid.set_axisbelow(True)

    ax_time = axes[1]
    for idx, pipe in enumerate(PIPELINES):
        vals = [
            mean([r["compile_time_ms"] for r in rows if r["backend"] == b and r["pipeline"] == pipe])
            for b in BACKENDS
        ]
        bars = ax_time.bar(
            x + (idx - 1) * width, vals, width=width,
            label=PIPE_LABELS[pipe], color=PIPE_COLORS[pipe],
            edgecolor="black", linewidth=0.5, zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax_time.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.1f}",
                         ha="center", va="bottom", fontsize=7.5)

    ax_time.set_title("(b) Mean Wall-Clock Compile Time", fontweight="bold")
    ax_time.set_ylabel("Compile Time (ms)")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(x_labels)
    ax_time.set_ylim(0, 125)
    ax_time.set_axisbelow(True)

    handles, labels = ax_fid.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92])

    out_path = os.path.join(OUT_DIR, "fig3_fidelity_and_time.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig4_hardware(hw_rows):
    """
    Figure 4: 3-panel live physical QPU validation on ibm_fez (156Q Heron r2,
    4,096 shots), ordered by circuit width (12Q -> 14Q -> 16Q):
      (a) Live physical CZ gate count
      (b) Live 2Q critical-path depth
      (c) Measured MaxCut approximation ratio vs. ideal noiseless p=1 ceiling,
          highlighting the marginal single-circuit lead at n=16.
    """
    circuit_order = ["er35_n12_p1", "reg3_n14_p1", "reg3_n16_p1"]
    x_labels = ["er35_n12\n(12Q)", "reg3_n14\n(14Q)", "reg3_n16\n(16Q)"]
    hw_pipes = ["Baseline", "Full_HeavyHex_Router"]

    lookup = {(r["circuit_name"], r["pipeline"]): r for r in hw_rows}
    backend_name = hw_rows[0]["backend"]

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2))
    x = np.arange(len(circuit_order))
    width = 0.34

    # Panel (a): Live Physical CZ Gate Count
    ax_cz = axes[0]
    for idx, pipe in enumerate(hw_pipes):
        vals = [lookup[(c, pipe)]["cz_count"] for c in circuit_order]
        bars = ax_cz.bar(
            x + (idx - 0.5) * width, vals, width=width,
            label=PIPE_LABELS[pipe], color=PIPE_COLORS[pipe],
            edgecolor="black", linewidth=0.5, zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax_cz.text(bar.get_x() + bar.get_width() / 2.0, val + 2.5, f"{val}",
                       ha="center", va="bottom", fontsize=7.5)

    ax_cz.set_title("(a) Live Physical CZ Count", fontweight="bold", fontsize=9.2)
    ax_cz.set_ylabel(f"Native CZ Gates ({backend_name})")
    ax_cz.set_xticks(x)
    ax_cz.set_xticklabels(x_labels, fontsize=8)
    ax_cz.set_ylim(0, 142)
    ax_cz.set_axisbelow(True)

    # Panel (b): Live 2Q Critical-Path Depth
    ax_2q = axes[1]
    for idx, pipe in enumerate(hw_pipes):
        vals = [lookup[(c, pipe)]["depth_2q"] for c in circuit_order]
        bars = ax_2q.bar(
            x + (idx - 0.5) * width, vals, width=width,
            color=PIPE_COLORS[pipe], edgecolor="black", linewidth=0.5, zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax_2q.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val}",
                       ha="center", va="bottom", fontsize=7.5)

    ax_2q.set_title("(b) Live 2Q Circuit Depth", fontweight="bold", fontsize=9.2)
    ax_2q.set_ylabel("2Q Critical-Path Depth")
    ax_2q.set_xticks(x)
    ax_2q.set_xticklabels(x_labels, fontsize=8)
    ax_2q.set_ylim(0, 64)
    ax_2q.set_axisbelow(True)

    # Panel (c): Live MaxCut Approximation Ratio vs. Ideal Noiseless Ceiling
    ax_r = axes[2]
    for idx, pipe in enumerate(hw_pipes):
        vals = [lookup[(c, pipe)]["approx_ratio"] for c in circuit_order]
        bars = ax_r.bar(
            x + (idx - 0.5) * width, vals, width=width,
            color=PIPE_COLORS[pipe], edgecolor="black", linewidth=0.5, zorder=3,
        )
        for c_idx, (bar, val) in enumerate(zip(bars, vals)):
            # Vertical white labels fit cleanly inside narrow bars with zero border clipping
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.008,
                f"{val:.3f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=7.3,
                color="white",
                fontweight="bold",
                zorder=4,
            )
            if c_idx == 2 and pipe == "Full_HeavyHex_Router":
                bar.set_linewidth(1.3)

    # Plot ideal noiseless p=1 ceiling bar for each circuit
    ideal_line_handle = None
    for c_idx, c_name in enumerate(circuit_order):
        ideal_r = lookup[(c_name, "Baseline")]["ideal_ratio"]
        line = ax_r.plot(
            [c_idx - width * 1.0, c_idx + width * 1.0],
            [ideal_r, ideal_r],
            color="#C44E52",
            linestyle="--",
            linewidth=1.6,
            zorder=5,
            label="Ideal Noiseless $p=1$" if c_idx == 0 else None,
        )[0]
        if c_idx == 0:
            ideal_line_handle = line
        # Nudge the 16Q ceiling label slightly left so the curved arrow clears it completely
        label_x = c_idx - 0.10 if c_idx == 2 else c_idx
        ax_r.text(
            label_x,
            ideal_r + 0.006,
            f"Ideal {ideal_r:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#9E2A2B",
            fontweight="bold",
        )

    # Annotate the marginal n=16 lead without touching "Ideal 0.784"
    ax_r.annotate(
        "16Q Marginal Lead\n(+1.6 to +2.0 SE)",
        xy=(2 + 0.5 * width + 0.15, 0.733),
        xytext=(1.88, 0.862),
        ha="center",
        fontsize=6.8,
        fontweight="bold",
        color="#1D6F66",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EAF7F5", edgecolor="#2A9D8F", lw=0.8),
        arrowprops=dict(
            arrowstyle="->",
            color="#2A9D8F",
            lw=1.1,
            connectionstyle="arc3,rad=-0.40",
        ),
        zorder=6,
    )

    ax_r.set_title("(c) MaxCut Approx. Ratio $r$", fontweight="bold", fontsize=9.2)
    ax_r.set_ylabel(r"Approx. Ratio $\langle C \rangle / C_{\max}$")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(x_labels, fontsize=8)
    ax_r.set_xlim(-0.55, 2.80)
    ax_r.set_ylim(0.58, 0.905)
    ax_r.set_axisbelow(True)

    handles, labels = ax_cz.get_legend_handles_labels()
    handles.append(ideal_line_handle)
    labels.append("Ideal Noiseless $p=1$ Ceiling")

    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.5)

    out_path = os.path.join(OUT_DIR, "fig4_hardware_validation.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_rows(INPUT_CSV)
    setup_springer_style()

    plot_fig1_cz_ablation(rows)
    plot_fig2_scaling(rows)
    plot_fig3_fidelity_and_time(rows)

    if os.path.exists(HW_CSV):
        hw_rows = load_hw_rows(HW_CSV)
        plot_fig4_hardware(hw_rows)
    else:
        print(f"Skipped Figure 4 ({HW_CSV} not found).")


if __name__ == "__main__":
    main()