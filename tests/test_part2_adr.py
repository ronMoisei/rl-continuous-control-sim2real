"""Unit tests for Part 2 RandomizationWrapper (UDR, ADR, and Fixed)."""
import os
import sys
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "part2")))

from rand_wrapper import RandomizationWrapper


class _DummyPhysicsClient:
    def __init__(self):
        self.last_mass = None

    def changeDynamics(self, bodyUniqueId, linkIndex, mass):
        self.last_mass = mass


class _DummySim:
    def __init__(self):
        self._bodies_idx = {"object": 1}
        self.physics_client = _DummyPhysicsClient()


class _DummyTask:
    def __init__(self):
        self.sim = _DummySim()


class _DummyEnv(gym.Env):
    def __init__(self, step_reward=-0.2):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.task = _DummyTask()
        self.step_reward = step_reward

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(4, dtype=np.float32), self.step_reward, True, False, {}


class TestPart2RandomizationWrapper(unittest.TestCase):
    def test_udr_bounds(self):
        env = RandomizationWrapper(_DummyEnv(), mass_range=(0.5, 6.0), mode="udr")
        env.reset(seed=123)
        masses = []
        for _ in range(30):
            env.reset()
            m = env.unwrapped.task.sim.physics_client.last_mass
            masses.append(m)
            self.assertGreaterEqual(m, 0.5)
            self.assertLessEqual(m, 6.0)
        self.assertGreater(max(masses) - min(masses), 0.5)

    def test_fixed_mode(self):
        env = RandomizationWrapper(_DummyEnv(), mass_range=(0.5, 8.0), mode="fixed", fixed_mass=7.5)
        env.reset(seed=1)
        self.assertEqual(env.unwrapped.task.sim.physics_client.last_mass, 7.5)

    def test_adr_expansion_and_contraction(self):
        base = _DummyEnv(step_reward=-0.5)
        env = RandomizationWrapper(
            base,
            mass_range=(0.5, 8.0),
            mode="adr",
            source_mass=1.0,
            adr_step=0.25,
            adr_perf_high=-1.0,
            adr_perf_low=-3.0,
            adr_buffer_size=3,
            boundary_prob=1.0,
        )
        env.reset(seed=42)
        self.assertEqual(env.mass_min, 1.0)
        self.assertEqual(env.mass_max, 1.0)

        # Run enough episodes with good reward (-0.5 > -1.0) to expand both bounds
        for _ in range(25):
            env.reset()
            env.step(np.zeros(2, dtype=np.float32))

        self.assertLess(env.mass_min, 1.0)
        self.assertGreater(env.mass_max, 1.0)

        # Interior samples must NOT trigger boundary expansion
        prev_min, prev_max = env.mass_min, env.mass_max
        env.boundary_prob = 0.0
        for _ in range(10):
            env.reset()
            env.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(env.mass_min, prev_min)
        self.assertEqual(env.mass_max, prev_max)

        # Poor reward (-5.0 < -3.0) on boundary must contract bounds back toward source_mass
        env.boundary_prob = 1.0
        base.step_reward = -5.0
        for _ in range(25):
            env.reset()
            env.step(np.zeros(2, dtype=np.float32))
        self.assertGreater(env.mass_min, prev_min)
        self.assertLess(env.mass_max, prev_max)


if __name__ == "__main__":
    unittest.main()
