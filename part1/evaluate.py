"""Deterministic evaluation script for trained Hopper-v4 checkpoints."""
import argparse

import gymnasium as gym
import numpy as np

from agent import Agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Hopper-v4 agent")
    parser.add_argument("--model-path", type=str, required=True, help="Path to .mdl checkpoint")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--render", action="store_true", help="Render with human window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agent = Agent.load_checkpoint(args.model_path, device=args.device)
    render_mode = "human" if args.render else None
    env = gym.make("Hopper-v4", render_mode=render_mode)

    returns = []
    lengths = []
    for ep in range(args.episodes):
        state, _ = env.reset(seed=args.seed + ep)
        done = False
        ep_ret = 0.0
        ep_len = 0
        while not done:
            action, _, _ = agent.get_action(state, evaluation=True)
            clipped = np.clip(
                action.detach().cpu().numpy(),
                env.action_space.low,
                env.action_space.high,
            )
            state, reward, terminated, truncated, _ = env.step(clipped)
            done = terminated or truncated
            ep_ret += float(reward)
            ep_len += 1
        returns.append(ep_ret)
        lengths.append(ep_len)

    env.close()
    print(f"Evaluated {args.model_path} over {args.episodes} episodes:")
    print(f"  Mean Return: {np.mean(returns):.2f} +- {np.std(returns):.2f}")
    print(f"  Mean Length: {np.mean(lengths):.1f} +- {np.std(lengths):.1f}")


if __name__ == "__main__":
    main()
