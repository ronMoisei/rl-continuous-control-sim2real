"""Unified Sim2Real evaluation and OOD mass-sweep script for PandaPush-v3."""
import argparse
import csv
import os
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rand_wrapper import RandomizationWrapper


def load_model_and_env(
    algo: str,
    model_path: str,
    env_type: str,
    fixed_mass: Optional[float],
    seed: int,
):
    def _make():
        env = gym.make(
            "PandaPush-v3",
            render_mode="rgb_array",
            type=env_type,
            reward_type="dense",
        )
        if fixed_mass is not None:
            env = RandomizationWrapper(
                env,
                mass_range=(fixed_mass, fixed_mass),
                mode="fixed",
                fixed_mass=fixed_mass,
            )
        env.reset(seed=seed)
        return env

    vec_env = DummyVecEnv([_make])
    vec_pkl = os.path.join(os.path.dirname(model_path), "vecnormalize.pkl")
    if algo == "ppo" and os.path.exists(vec_pkl):
        vec_env = VecNormalize.load(vec_pkl, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

    cls = PPO if algo == "ppo" else SAC
    model = cls.load(model_path, env=vec_env)
    return model, vec_env


def evaluate_policy(
    algo: str,
    model_path: str,
    env_type: str,
    n_episodes: int = 50,
    fixed_mass: Optional[float] = None,
    seed: int = 42,
    deterministic: bool = True,
) -> Tuple[float, float, float]:
    model, vec_env = load_model_and_env(algo, model_path, env_type, fixed_mass, seed)
    returns = []
    successes = []

    for _ in range(n_episodes):
        obs = vec_env.reset()
        done = False
        ep_ret = 0.0
        last_info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = vec_env.step(action)
            ep_ret += float(reward[0])
            done = bool(dones[0])
            last_info = infos[0] if infos else {}
        returns.append(ep_ret)
        if "is_success" in last_info:
            successes.append(float(last_info["is_success"]))

    vec_env.close()
    ret_arr = np.asarray(returns, dtype=np.float32)
    succ = float(np.mean(successes)) if successes else 0.0
    return float(ret_arr.mean()), float(ret_arr.std()), succ


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SAC & PPO Sim2Real transfer on PandaPush-v3")
    parser.add_argument("--algo", type=str, default="both", choices=["sac", "ppo", "both"])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument(
        "--checkpoints-dir", type=str, default=os.path.join("..", "checkpoints", "part2")
    )
    parser.add_argument("--results-dir", type=str, default=os.path.join("..", "results"))
    parser.add_argument("--skip-sweep", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    algos = ["sac", "ppo"] if args.algo == "both" else [args.algo]

    eval_matrix = [
        ("Source -> Source", "logs_source_none", "source", "best_model.zip"),
        ("Source -> Target (Zero-Shot)", "logs_source_none", "target", "best_model.zip"),
        ("Target -> Target (Oracle)", "logs_target_none", "target", "best_model.zip"),
        ("UDR -> Source", "logs_source_udr", "source", "final_model.zip"),
        ("UDR -> Target", "logs_source_udr", "target", "final_model.zip"),
        ("ADR -> Source", "logs_source_adr", "source", "final_model.zip"),
        ("ADR -> Target", "logs_source_adr", "target", "final_model.zip"),
    ]

    eval_csv = os.path.join(args.results_dir, "part2_evaluation.csv")
    with open(eval_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Configuration", "Seed", "Mean_Return", "Std_Return", "Success_Rate"])
        for algo in algos:
            for cfg_label, log_prefix, eval_env_type, ckpt_name in eval_matrix:
                for seed in args.seeds:
                    model_path = os.path.join(
                        args.checkpoints_dir, algo.upper(), f"{log_prefix}_seed{seed}", ckpt_name
                    )
                    if not os.path.exists(model_path):
                        model_path = os.path.join(
                            args.checkpoints_dir, algo.upper(), f"{log_prefix}_seed{seed}", "best_model.zip"
                        )
                    if not os.path.exists(model_path):
                        print(f"[!] Missing {model_path}, skipping.")
                        continue
                    mean_r, std_r, succ = evaluate_policy(
                        algo=algo,
                        model_path=model_path,
                        env_type=eval_env_type,
                        n_episodes=args.episodes,
                        seed=args.eval_seed,
                    )
                    writer.writerow([algo.upper(), cfg_label, seed, f"{mean_r:.3f}", f"{std_r:.3f}", f"{succ:.4f}"])
                    print(f"[{algo.upper()}] {cfg_label:<30} | seed={seed} | ret={mean_r:6.3f} | succ={succ:.1%}")

    print(f"[+] Saved Sim2Real matrix to {eval_csv}")

    if args.skip_sweep:
        return

    masses = [0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 10.0, 12.0, 15.0]
    sweep_configs = [
        ("Baseline (Source)", "logs_source_none", "best_model.zip"),
        ("UDR [0.5, 6.0]", "logs_source_udr", "final_model.zip"),
        ("ADR [0.5, 8.0]", "logs_source_adr", "final_model.zip"),
    ]
    sweep_csv = os.path.join(args.results_dir, "part2_mass_sweep.csv")
    with open(sweep_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Strategy", "Mass_kg", "Seed", "Mean_Return", "Std_Return", "Success_Rate"])
        for algo in algos:
            for strat_label, log_prefix, ckpt_name in sweep_configs:
                for seed in args.seeds:
                    model_path = os.path.join(
                        args.checkpoints_dir, algo.upper(), f"{log_prefix}_seed{seed}", ckpt_name
                    )
                    if not os.path.exists(model_path):
                        model_path = os.path.join(
                            args.checkpoints_dir, algo.upper(), f"{log_prefix}_seed{seed}", "best_model.zip"
                        )
                    if not os.path.exists(model_path):
                        continue
                    for mass in masses:
                        mean_r, std_r, succ = evaluate_policy(
                            algo=algo,
                            model_path=model_path,
                            env_type="source",
                            n_episodes=30,
                            fixed_mass=mass,
                            seed=args.eval_seed,
                        )
                        writer.writerow(
                            [algo.upper(), strat_label, mass, seed, f"{mean_r:.3f}", f"{std_r:.3f}", f"{succ:.4f}"]
                        )
                    print(f"[{algo.upper()}] Mass sweep complete for {strat_label} seed={seed}")

    print(f"[+] Saved OOD mass sweep to {sweep_csv}")


if __name__ == "__main__":
    main()
