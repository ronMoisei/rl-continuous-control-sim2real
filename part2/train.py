"""Unified multi-seed training script for SAC and PPO on PandaPush-v3."""
import argparse
import csv
import os
import random
import time
from typing import List, Tuple

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401 - registers PandaPush-v3
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rand_wrapper import RandomizationWrapper


class VecNormalizeEvalCallback(EvalCallback):
    """EvalCallback that also persists VecNormalize statistics alongside best_model.zip."""

    def _on_step(self) -> bool:
        prev_best = self.best_mean_reward
        continue_training = super()._on_step()
        if (
            self.best_mean_reward > prev_best
            and self.best_model_save_path is not None
            and isinstance(self.training_env, VecNormalize)
        ):
            vec_path = os.path.join(self.best_model_save_path, "vecnormalize.pkl")
            self.training_env.save(vec_path)
        return continue_training


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def make_env(
    env_type: str,
    strategy: str,
    mass_range: Tuple[float, float],
    seed: int,
    rank: int = 0,
    adr_perf_high: float = -1.2,
    adr_perf_low: float = -3.5,
):
    def _init():
        env = gym.make(
            "PandaPush-v3",
            render_mode="rgb_array",
            type=env_type,
            reward_type="dense",
        )
        if strategy != "none":
            env = RandomizationWrapper(
                env,
                mass_range=mass_range,
                mode=strategy,
                adr_perf_high=adr_perf_high,
                adr_perf_low=adr_perf_low,
            )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def save_adr_history(vec_env, out_csv: str) -> None:
    if isinstance(vec_env, VecNormalize):
        base_envs = vec_env.venv.envs
    else:
        base_envs = vec_env.envs

    # Unwrap Monitor -> RandomizationWrapper
    rows = []
    for env_idx, env in enumerate(base_envs):
        curr = env
        while curr is not None:
            if isinstance(curr, RandomizationWrapper):
                for entry in curr.adr_history:
                    rows.append([env_idx, entry["episode"], entry["mass_min"], entry["mass_max"]])
                break
            curr = getattr(curr, "env", None)

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["env_idx", "episode", "mass_min", "mass_max"])
            writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC / PPO on PandaPush-v3")
    parser.add_argument(
        "--algo", type=str, default="both", choices=["sac", "ppo", "both"], help="RL algorithm"
    )
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=["source_none", "target_none", "source_udr", "source_adr"],
        choices=["source_none", "target_none", "source_udr", "source_adr"],
        help="Training configurations to run",
    )
    parser.add_argument("--sac-timesteps", type=int, default=200_000)
    parser.add_argument("--ppo-timesteps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--ppo-n-envs", type=int, default=4)
    parser.add_argument("--adr-perf-high", type=float, default=None)
    parser.add_argument("--adr-perf-low", type=float, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for SAC ('auto', 'cuda', 'cpu'; PPO always uses 'cpu')",
    )
    parser.add_argument(
        "--output-dir", type=str, default=os.path.join("..", "checkpoints", "part2")
    )
    parser.add_argument(
        "--results-dir", type=str, default=os.path.join("..", "results", "part2")
    )
    return parser.parse_args()


CONFIG_MAP = {
    "source_none": ("source", "none", (1.0, 1.0)),
    "target_none": ("target", "none", (5.0, 5.0)),
    "source_udr": ("source", "udr", (0.5, 6.0)),
    "source_adr": ("source", "adr", (0.5, 8.0)),
}


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    algos = ["sac", "ppo"] if args.algo == "both" else [args.algo]
    sac_device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    global_start = time.time()

    for algo in algos:
        timesteps = args.sac_timesteps if algo == "sac" else args.ppo_timesteps
        n_envs = 1 if algo == "sac" else args.ppo_n_envs
        perf_high = (
            args.adr_perf_high
            if args.adr_perf_high is not None
            else (-1.2 if algo == "sac" else -3.0)
        )
        perf_low = (
            args.adr_perf_low
            if args.adr_perf_low is not None
            else (-3.5 if algo == "sac" else -5.5)
        )

        for cfg_name in args.configs:
            env_type, strategy, mass_range = CONFIG_MAP[cfg_name]
            for seed in args.seeds:
                tag = f"{algo}_{cfg_name}_seed{seed}"
                print(
                    f"\n[{tag.upper()}] Training {algo.upper()} | cfg={cfg_name} | "
                    f"steps={timesteps} | n_envs={n_envs} | seed={seed}"
                )
                set_global_seed(seed)

                train_vec = DummyVecEnv(
                    [
                        make_env(env_type, strategy, mass_range, seed, i, perf_high, perf_low)
                        for i in range(n_envs)
                    ]
                )
                eval_vec = DummyVecEnv([make_env(env_type, "none", mass_range, seed + 1000, 0)])

                log_dir = os.path.join(args.output_dir, algo.upper(), f"logs_{cfg_name}_seed{seed}")
                os.makedirs(log_dir, exist_ok=True)

                eval_freq = max(1000, 10_000 // n_envs)
                eval_cb = EvalCallback(
                    eval_vec,
                    best_model_save_path=log_dir,
                    log_path=log_dir,
                    eval_freq=eval_freq,
                    n_eval_episodes=10,
                    deterministic=True,
                    render=False,
                    verbose=0,
                )

                if algo == "sac":
                    model = SAC(
                        "MultiInputPolicy",
                        train_vec,
                        learning_rate=1e-3,
                        learning_starts=5000,
                        ent_coef="auto",
                        gamma=0.95,
                        tau=0.005,
                        batch_size=256,
                        buffer_size=500_000,
                        train_freq=1,
                        gradient_steps=1,
                        device=sac_device,
                        seed=seed,
                        verbose=0,
                    )
                else:
                    model = PPO(
                        "MultiInputPolicy",
                        train_vec,
                        learning_rate=3e-4,
                        n_steps=512,
                        batch_size=256,
                        n_epochs=10,
                        gamma=0.95,
                        gae_lambda=0.95,
                        clip_range=0.2,
                        ent_coef=0.01,
                        device="cpu",
                        policy_kwargs=dict(net_arch=[256, 256, 256]),
                        seed=seed,
                        verbose=0,
                    )

                t0 = time.time()
                model.learn(total_timesteps=timesteps, callback=eval_cb)
                elapsed = (time.time() - t0) / 60.0

                final_path = os.path.join(log_dir, "final_model.zip")
                model.save(final_path)

                if strategy == "adr":
                    adr_csv = os.path.join(
                        args.results_dir, f"adr_history_{algo}_seed{seed}.csv"
                    )
                    save_adr_history(train_vec, adr_csv)

                print(
                    f"[{tag.upper()}] Done in {elapsed:.2f} min | Best Eval Return: {eval_cb.best_mean_reward:.3f}"
                )
                train_vec.close()
                eval_vec.close()

    total_min = (time.time() - global_start) / 60.0
    print(f"\n[+] All Part 2 training runs finished in {total_min:.2f} min.")


if __name__ == "__main__":
    main()
