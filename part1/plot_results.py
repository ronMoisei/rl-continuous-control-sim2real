"""Generate Part 1 learning-curve and training-time comparison plots."""
import argparse
import csv
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rewards(path: str) -> Tuple[List[int], List[float]]:
    episodes, rewards = [], []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            episodes.append(int(row[0]))
            rewards.append(float(row[1]))
    return episodes, rewards


def moving_average(values: List[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    idx = np.arange(1, len(arr) + 1)
    starts = np.maximum(0, idx - window)
    return (cumsum[idx] - cumsum[starts]) / (idx - starts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Part 1 Hopper-v4 results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join("..", "results", "part1"),
        help="Directory containing rewards_*.csv and training_times.csv",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=os.path.join("..", "assets"),
        help="Directory to save output PNGs",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.assets_dir, exist_ok=True)

    episodic_runs = [
        ("reinforce_nobaseline", "REINFORCE (No Baseline)", "tab:blue"),
        ("reinforce_baseline20", "REINFORCE (Baseline = 20)", "tab:orange"),
        ("actor_critic", "GAE Actor-Critic", "tab:green"),
    ]
    all_runs = episodic_runs + [("ppo", "PPO (Clipped GAE)", "tab:red")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Panel 1: Episodic Algorithms (per-episode curves)
    for base_tag, label, color in episodic_runs:
        curves = []
        ep_axis = None
        for seed in args.seeds:
            csv_path = os.path.join(args.results_dir, f"rewards_{base_tag}_seed{seed}.csv")
            if not os.path.exists(csv_path):
                continue
            eps, rews = load_rewards(csv_path)
            curves.append(moving_average(rews, args.window))
            ep_axis = eps
        if not curves or ep_axis is None:
            continue
        min_len = min(len(c) for c in curves)
        mat = np.vstack([c[:min_len] for c in curves])
        mean, std = mat.mean(axis=0), mat.std(axis=0)
        x = ep_axis[:min_len]
        ax1.plot(x, mean, color=color, linewidth=2.2, label=label)
        ax1.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)

    ax1.set_title("Episodic Policy Gradients (4,000 Episodes)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Episode", fontsize=11)
    ax1.set_ylabel(f"Episode Return ({args.window}-ep Moving Avg)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

    # Panel 2: From-Scratch PPO Learning Curve
    ppo_curves = []
    ppo_axis = None
    for seed in args.seeds:
        csv_path = os.path.join(args.results_dir, f"rewards_ppo_seed{seed}.csv")
        if not os.path.exists(csv_path):
            continue
        eps, rews = load_rewards(csv_path)
        ppo_curves.append(moving_average(rews, min(args.window, max(10, len(rews) // 5))))
        ppo_axis = eps
    if ppo_curves and ppo_axis is not None:
        min_len = min(len(c) for c in ppo_curves)
        mat = np.vstack([c[:min_len] for c in ppo_curves])
        mean, std = mat.mean(axis=0), mat.std(axis=0)
        x = ppo_axis[:min_len]
        ax2.plot(x, mean, color="tab:red", linewidth=2.2, label="PPO (Clipped GAE, 400k steps)")
        ax2.fill_between(x, mean - std, mean + std, color="tab:red", alpha=0.18)

    ax2.set_title("From-Scratch Clipped PPO (400k Env Steps)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Completed Episode", fontsize=11)
    ax2.set_ylabel("Episode Return (Moving Avg)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

    fig.suptitle(
        f"Hopper-v4 Multi-Seed Benchmarks (Mean ± Std, {len(args.seeds)} Seeds)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    curves_out = os.path.join(args.assets_dir, "part1_learning_curves.png")
    fig.savefig(curves_out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {curves_out}")

    # Wall-clock training time chart
    times_csv = os.path.join(args.results_dir, "training_times.csv")
    if os.path.exists(times_csv):
        grouped: Dict[str, List[float]] = {r[0]: [] for r in all_runs}
        with open(times_csv, "r") as f:
            for row in csv.DictReader(f):
                if row["algorithm"] in grouped:
                    grouped[row["algorithm"]].append(float(row["time_min"]))

        short_labels = {
            "reinforce_nobaseline": "REINFORCE\n(No Baseline)",
            "reinforce_baseline20": "REINFORCE\n(Baseline = 20)",
            "actor_critic": "GAE\nActor-Critic",
            "ppo": "PPO\n(Clipped GAE)",
        }
        labels = [short_labels[r[0]] for r in all_runs if grouped[r[0]]]
        colors = [r[2] for r in all_runs if grouped[r[0]]]
        means = [float(np.mean(grouped[r[0]])) for r in all_runs if grouped[r[0]]]
        stds = [float(np.std(grouped[r[0]])) for r in all_runs if grouped[r[0]]]

        fig2, ax3 = plt.subplots(figsize=(8.5, 5.2))
        bars = ax3.bar(labels, means, yerr=stds, color=colors, capsize=6, alpha=0.85, edgecolor="black")
        for bar, s_val in zip(bars, stds):
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + s_val + 0.35,
                f"{h:.2f} min",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )
        ax3.set_ylabel("Training Time per Seed (Minutes)", fontsize=11)
        ax3.set_title(
            f"Hopper-v4 Wall-Clock Runtime ({len(args.seeds)} Seeds)",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax3.grid(axis="y", linestyle="--", alpha=0.45)
        ax3.set_ylim(0, (max(means) + (max(stds) if stds else 0)) * 1.25 + 0.2)
        fig2.tight_layout()
        time_out = os.path.join(args.assets_dir, "part1_training_time.png")
        fig2.savefig(time_out, dpi=220)
        plt.close(fig2)
        print(f"Saved {time_out}")


if __name__ == "__main__":
    main()
