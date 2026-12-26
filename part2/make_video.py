"""Render a GIF demo of a trained PandaPush-v3 policy."""
import argparse
import os

import imageio

from evaluate import load_model_and_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render PandaPush-v3 policy GIF")
    parser.add_argument("--model-path", type=str, required=True, help="Path to best_model.zip")
    parser.add_argument("--algo", type=str, default="sac", choices=["sac", "ppo"])
    parser.add_argument("--env-type", type=str, default="target", choices=["source", "target"])
    parser.add_argument("--mass", type=float, default=None, help="Optional fixed cube mass (kg)")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("..", "assets", "part2_push_demo.gif"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    model, vec_env = load_model_and_env(
        algo=args.algo,
        model_path=args.model_path,
        env_type=args.env_type,
        fixed_mass=args.mass,
        seed=args.seed,
    )

    frames = []
    for ep in range(args.episodes):
        obs = vec_env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            frames.append(vec_env.render())
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, _ = vec_env.step(action)
            ep_ret += float(reward[0])
            done = bool(dones[0])
        frames.append(vec_env.render())
        print(f"Recorded episode {ep + 1}: return={ep_ret:.3f}")

    vec_env.close()
    imageio.mimsave(args.output, frames, fps=18, loop=0)
    print(f"Saved PandaPush demo GIF to {args.output}")


if __name__ == "__main__":
    main()
