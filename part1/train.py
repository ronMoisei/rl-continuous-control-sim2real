"""Multi-seed training script for Hopper-v4 (REINFORCE, GAE Actor-Critic, Clipped PPO)."""
import argparse
import csv
import os
import random
import time
from typing import List, Tuple

import gymnasium as gym
import numpy as np
import torch

from agent import Agent, Policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train REINFORCE, GAE Actor-Critic, and Clipped PPO on Hopper-v4"
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="all",
        choices=["reinforce_nobaseline", "reinforce_baseline20", "actor_critic", "ppo", "all"],
        help="Algorithm configuration to train",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=4000,
        help="Training episodes per seed for episodic algorithms",
    )
    parser.add_argument(
        "--ppo-timesteps",
        type=int,
        default=400_000,
        help="Total environment timesteps per seed for from-scratch PPO",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=2048,
        help="Rollout buffer size for PPO updates",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[10, 20, 30], help="Random seeds"
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--print-every", type=int, default=500, help="Logging interval in episodes"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("..", "checkpoints", "part1"),
        help="Directory for saved model checkpoints",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=os.path.join("..", "results", "part1"),
        help="Directory for reward and timing CSVs",
    )
    return parser.parse_args()


def set_seed(env: gym.Env, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    env.action_space.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_episodic(
    env: gym.Env,
    agent: Agent,
    episodes: int,
    seed: int,
    best_path: str,
    prefix: str,
    print_every: int,
) -> Tuple[List[float], float]:
    reward_history: List[float] = []
    best_avg = float("-inf")

    for episode in range(episodes):
        state, _ = env.reset(seed=seed) if episode == 0 else env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            action, log_prob, entropy = agent.get_action(state)
            clipped_action = np.clip(
                action.detach().cpu().numpy(),
                env.action_space.low,
                env.action_space.high,
            )
            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated

            agent.store_outcome(
                state=state,
                next_state=next_state,
                action_log_prob=log_prob,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                entropy=entropy,
            )
            state = next_state
            ep_reward += float(reward)

        agent.update_policy()
        reward_history.append(ep_reward)

        if len(reward_history) >= 100:
            avg100 = sum(reward_history[-100:]) / 100.0
            if avg100 > best_avg:
                best_avg = avg100
                agent.save_checkpoint(best_path)

        if (episode + 1) % print_every == 0:
            recent = sum(reward_history[-print_every:]) / print_every
            print(
                f"{prefix} Ep {episode + 1:5d} | Avg({print_every}): {recent:7.2f} | Best100: {best_avg:7.2f}"
            )

    return reward_history, best_avg


def train_ppo(
    env: gym.Env,
    agent: Agent,
    total_timesteps: int,
    rollout_steps: int,
    seed: int,
    best_path: str,
    prefix: str,
) -> Tuple[List[float], float]:
    reward_history: List[float] = []
    best_avg = float("-inf")

    state, _ = env.reset(seed=seed)
    ep_reward = 0.0
    steps = 0
    next_log_step = 50_000

    while steps < total_timesteps:
        action, log_prob, entropy = agent.get_action(state)
        clipped_action = np.clip(
            action.detach().cpu().numpy(),
            env.action_space.low,
            env.action_space.high,
        )
        next_state, reward, terminated, truncated, _ = env.step(clipped_action)
        done = terminated or truncated

        agent.store_outcome(
            state=state,
            next_state=next_state,
            action_log_prob=log_prob,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            entropy=entropy,
            action=action,
        )
        ep_reward += float(reward)
        steps += 1
        state = next_state

        if done:
            reward_history.append(ep_reward)
            if len(reward_history) >= 100:
                avg100 = sum(reward_history[-100:]) / 100.0
                if avg100 > best_avg:
                    best_avg = avg100
                    agent.save_checkpoint(best_path)
            elif len(reward_history) >= 10 and ep_reward > best_avg:
                best_avg = max(best_avg, sum(reward_history[-10:]) / 10.0)
                agent.save_checkpoint(best_path)
            ep_reward = 0.0
            state, _ = env.reset()

        if len(agent.rewards) >= rollout_steps or steps >= total_timesteps:
            progress_remaining = max(0.0, 1.0 - steps / float(total_timesteps))
            agent.update_policy(progress_remaining=progress_remaining)

        if steps >= next_log_step:
            recent = (
                sum(reward_history[-50:]) / min(50, len(reward_history))
                if reward_history
                else 0.0
            )
            print(
                f"{prefix} Step {steps:6d}/{total_timesteps} | Eps: {len(reward_history):4d} | Recent50: {recent:7.2f} | Best100: {best_avg:7.2f}"
            )
            next_log_step += 50_000

    return reward_history, best_avg


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    all_algorithms = [
        {
            "algorithm": "reinforce",
            "baseline": None,
            "obs_norm": False,
            "base_tag": "reinforce_nobaseline",
        },
        {
            "algorithm": "reinforce",
            "baseline": 20.0,
            "obs_norm": False,
            "base_tag": "reinforce_baseline20",
        },
        {
            "algorithm": "actor_critic",
            "baseline": None,
            "obs_norm": True,
            "base_tag": "actor_critic",
        },
        {
            "algorithm": "ppo",
            "baseline": None,
            "obs_norm": True,
            "base_tag": "ppo",
        },
    ]

    if args.algo != "all":
        selected = [a for a in all_algorithms if a["base_tag"] == args.algo]
    else:
        selected = all_algorithms

    global_start = time.time()
    times_rows: List[List[object]] = []
    summary_rows: List[List[object]] = []

    for alg in selected:
        last100_list = []
        peak100_list = []

        for seed in args.seeds:
            tag = f"{alg['base_tag']}_seed{seed}"
            prefix = f"[{tag.upper():<28}]"
            print(f"\n{prefix} Starting | algo={alg['algorithm']} | seed={seed}")

            run_start = time.time()
            env = gym.make("Hopper-v4")
            set_seed(env, seed)

            obs_dim = env.observation_space.shape[-1]
            act_dim = env.action_space.shape[-1]
            policy = Policy(obs_dim, act_dim)
            agent = Agent(
                policy=policy,
                device=args.device,
                baseline=alg["baseline"],
                algorithm=alg["algorithm"],
                obs_norm=alg["obs_norm"],
            )

            best_path = os.path.join(args.output_dir, f"{tag}_best.mdl")
            if alg["algorithm"] == "ppo":
                reward_history, best_avg = train_ppo(
                    env=env,
                    agent=agent,
                    total_timesteps=args.ppo_timesteps,
                    rollout_steps=args.rollout_steps,
                    seed=seed,
                    best_path=best_path,
                    prefix=prefix,
                )
            else:
                reward_history, best_avg = train_episodic(
                    env=env,
                    agent=agent,
                    episodes=args.episodes,
                    seed=seed,
                    best_path=best_path,
                    prefix=prefix,
                    print_every=args.print_every,
                )

            final_path = os.path.join(args.output_dir, f"{tag}.mdl")
            agent.save_checkpoint(final_path)

            csv_path = os.path.join(args.results_dir, f"rewards_{tag}.csv")
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "reward"])
                for idx, r in enumerate(reward_history, start=1):
                    writer.writerow([idx, f"{r:.4f}"])

            run_min = (time.time() - run_start) / 60.0
            final_avg100 = (
                sum(reward_history[-100:]) / min(100, len(reward_history))
                if reward_history
                else 0.0
            )
            last100_list.append(final_avg100)
            peak100_list.append(best_avg)
            times_rows.append([tag, alg["base_tag"], seed, f"{run_min:.4f}"])

            print(
                f"{prefix} Done in {run_min:.2f} min | Last100: {final_avg100:.2f} | Peak100: {best_avg:.2f}"
            )
            env.close()

        summary_rows.append(
            [
                alg["base_tag"],
                len(args.seeds),
                f"{np.mean(last100_list):.2f}",
                f"{np.std(last100_list):.2f}",
                f"{np.mean(peak100_list):.2f}",
                f"{np.std(peak100_list):.2f}",
            ]
        )

    times_csv = os.path.join(args.results_dir, "training_times.csv")
    with open(times_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "algorithm", "seed", "time_min"])
        writer.writerows(times_rows)

    summary_csv = os.path.join(os.path.dirname(args.results_dir), "part1_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["algorithm", "seeds", "last100_mean", "last100_std", "peak100_mean", "peak100_std"]
        )
        writer.writerows(summary_rows)

    total_sec = time.time() - global_start
    hours, rem = divmod(int(total_sec), 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"\n[+] Saved summary to {summary_csv}")
    print(f"[+] Total benchmark runtime: {hours:02d}h {minutes:02d}m {seconds:02d}s")


if __name__ == "__main__":
    main()
