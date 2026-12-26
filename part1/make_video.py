"""Render a GIF demo of a trained Hopper-v4 policy."""
import argparse
import os

import gymnasium as gym
import imageio
import numpy as np

from agent import Agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Hopper-v4 policy GIF")
    parser.add_argument("--model-path", type=str, required=True, help="Path to .mdl checkpoint")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("..", "assets", "part1_hopper_demo.gif"),
        help="Output GIF path",
    )
    parser.add_argument("--episodes", type=int, default=2, help="Episodes to record")
    parser.add_argument("--max-steps", type=int, default=400, help="Max steps per episode")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    agent = Agent.load_checkpoint(args.model_path, device="cpu")
    env = gym.make("Hopper-v4", render_mode="rgb_array")

    frames = []
    for ep in range(args.episodes):
        state, _ = env.reset(seed=args.seed + ep)
        done = False
        steps = 0
        ep_ret = 0.0
        while not done and steps < args.max_steps:
            if steps % 2 == 0:
                frames.append(env.render())
            action, _, _ = agent.get_action(state, evaluation=True)
            clipped = np.clip(
                action.detach().cpu().numpy(),
                env.action_space.low,
                env.action_space.high,
            )
            state, reward, terminated, truncated, _ = env.step(clipped)
            done = terminated or truncated
            ep_ret += float(reward)
            steps += 1
        print(f"Recorded episode {ep + 1}: steps={steps}, return={ep_ret:.2f}")

    env.close()
    imageio.mimsave(args.output, frames, fps=25, loop=0)
    print(f"Saved Hopper demo GIF to {args.output}")


if __name__ == "__main__":
    main()
