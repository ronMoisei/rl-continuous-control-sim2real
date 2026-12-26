"""Generate Part 2 Sim2Real comparison, OOD mass-sweep, and ADR curriculum plots."""
import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Part 2 PandaPush-v3 results")
    parser.add_argument("--results-dir", type=str, default=os.path.join("..", "results"))
    parser.add_argument("--assets-dir", type=str, default=os.path.join("..", "assets"))
    args = parser.parse_args()
    os.makedirs(args.assets_dir, exist_ok=True)

    # 1. Sim2Real Comparison Bar Chart
    eval_csv = os.path.join(args.results_dir, "part2_evaluation.csv")
    if os.path.exists(eval_csv):
        data = defaultdict(list)
        configs_order = []
        with open(eval_csv, "r") as f:
            for row in csv.DictReader(f):
                key = (row["Algorithm"], row["Configuration"])
                data[key].append(float(row["Success_Rate"]) * 100.0)
                if row["Configuration"] not in configs_order:
                    configs_order.append(row["Configuration"])

        x = np.arange(len(configs_order))
        width = 0.36
        fig, ax = plt.subplots(figsize=(12, 5.5))

        for idx, (algo, color) in enumerate([("SAC", "tab:blue"), ("PPO", "tab:orange")]):
            means = [float(np.mean(data[(algo, c)])) if data[(algo, c)] else 0.0 for c in configs_order]
            stds = [float(np.std(data[(algo, c)])) if data[(algo, c)] else 0.0 for c in configs_order]
            offset = (idx - 0.5) * width
            bars = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=algo, color=color, alpha=0.88, edgecolor="black")
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(configs_order, rotation=20, ha="right", fontsize=9.5)
        ax.set_ylabel("Success Rate (%)", fontsize=11)
        ax.set_ylim(0, 114)
        ax.set_title("PandaPush-v3 Sim2Real Transfer: SAC vs. PPO", fontsize=13, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=10, framealpha=0.92)
        fig.tight_layout()
        out1 = os.path.join(args.assets_dir, "part2_sim2real_comparison.png")
        fig.savefig(out1, dpi=220)
        plt.close(fig)
        print(f"Saved {out1}")

    # 2. OOD Mass Sweep Curve
    sweep_csv = os.path.join(args.results_dir, "part2_mass_sweep.csv")
    if os.path.exists(sweep_csv):
        sweep = defaultdict(list)
        masses = set()
        with open(sweep_csv, "r") as f:
            for row in csv.DictReader(f):
                m = float(row["Mass_kg"])
                masses.add(m)
                sweep[(row["Algorithm"], row["Strategy"], m)].append(float(row["Success_Rate"]) * 100.0)

        sorted_masses = sorted(masses)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
        styles = [
            ("Baseline (Source)", "tab:gray", "--", "o"),
            ("UDR [0.5, 6.0]", "tab:blue", "-", "s"),
            ("ADR [0.5, 8.0]", "tab:green", "-", "^"),
        ]
        for ax, algo in zip(axes, ["SAC", "PPO"]):
            for strat, color, ls, marker in styles:
                means = [float(np.mean(sweep[(algo, strat, m)])) for m in sorted_masses]
                stds = [float(np.std(sweep[(algo, strat, m)])) for m in sorted_masses]
                ax.plot(sorted_masses, means, color=color, linestyle=ls, marker=marker, linewidth=2.0, label=strat)
                ax.fill_between(
                    sorted_masses,
                    np.clip(np.array(means) - np.array(stds), 0, 100),
                    np.clip(np.array(means) + np.array(stds), 0, 100),
                    color=color,
                    alpha=0.14,
                )
            ax.axvline(1.0, color="black", linestyle=":", alpha=0.5, label="Source (1.0 kg)")
            ax.axvline(5.0, color="red", linestyle=":", alpha=0.5, label="Target (5.0 kg)")
            ax.set_title(f"{algo} Generalization Across Cube Mass", fontsize=12, fontweight="bold")
            ax.set_xlabel("Cube Mass (kg)", fontsize=11)
            ax.set_ylim(-2, 108)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

        axes[0].set_ylabel("Success Rate (%)", fontsize=11)
        fig.suptitle(f"Out-of-Distribution Mass Sweep ({sorted_masses[0]:.1f} kg to {sorted_masses[-1]:.1f} kg)", fontsize=13.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        out2 = os.path.join(args.assets_dir, "part2_mass_sweep.png")
        fig.savefig(out2, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out2}")

    # 3. ADR Boundary Progression Curve (3 Seeds)
    adr_files = sorted(glob.glob(os.path.join(args.results_dir, "part2", "adr_history_*.csv")))
    if adr_files:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        for algo_key, algo_label, color in [("sac", "SAC", "tab:blue"), ("ppo", "PPO", "tab:orange")]:
            algo_paths = [p for p in adr_files if f"_{algo_key}_" in os.path.basename(p).lower()]
            seed_series = []
            for path in algo_paths:
                eps, mins, maxs = [], [], []
                with open(path, "r") as f:
                    for row in csv.DictReader(f):
                        if int(row["env_idx"]) == 0:
                            eps.append(int(row["episode"]))
                            mins.append(float(row["mass_min"]))
                            maxs.append(float(row["mass_max"]))
                if eps:
                    seed_series.append((np.array(eps, dtype=float), np.array(mins), np.array(maxs)))
                    ax.plot(eps, maxs, color=color, linewidth=1.0, alpha=0.30)
                    ax.plot(eps, mins, color=color, linewidth=1.0, linestyle="--", alpha=0.30)

            if seed_series:
                max_ep = max(s[0][-1] for s in seed_series)
                grid = np.linspace(0, max_ep, 200)
                interp_mins = np.array([np.interp(grid, s[0], s[1]) for s in seed_series])
                interp_maxs = np.array([np.interp(grid, s[0], s[2]) for s in seed_series])
                mean_min = interp_mins.mean(axis=0)
                mean_max = interp_maxs.mean(axis=0)
                ax.plot(grid, mean_max, color=color, linewidth=2.4, label=f"{algo_label} Mean Upper Bound (kg)")
                ax.plot(grid, mean_min, color=color, linewidth=2.4, linestyle="--", label=f"{algo_label} Mean Lower Bound (kg)")
                ax.fill_between(grid, mean_min, mean_max, color=color, alpha=0.14)

        ax.axhline(1.0, color="gray", linestyle=":", alpha=0.6, label="Initial Source Mass (1.0 kg)")
        ax.axhline(5.0, color="red", linestyle=":", alpha=0.6, label="Target Mass (5.0 kg)")
        ax.set_title("Automatic Domain Randomization (ADR) Mass Curriculum (3 Seeds)", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Episode (Env 0)", fontsize=11)
        ax.set_ylabel("Cube Mass Range (kg)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
        fig.tight_layout()
        out3 = os.path.join(args.assets_dir, "part2_adr_curriculum.png")
        fig.savefig(out3, dpi=220)
        plt.close(fig)
        print(f"Saved {out3}")


if __name__ == "__main__":
    main()
