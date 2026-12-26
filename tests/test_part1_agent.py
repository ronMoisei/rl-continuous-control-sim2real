"""Unit tests for Part 1 Policy, GAE, RunningMeanStd, and Agent."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "part1")))

from agent import Agent, Policy, RunningMeanStd, compute_gae, discount_rewards


class TestPart1Agent(unittest.TestCase):
    def test_discount_rewards(self):
        rewards = torch.tensor([1.0, 2.0, 3.0])
        out = discount_rewards(rewards, gamma=0.5)
        expected = torch.tensor([1.0 + 0.5 * 2.0 + 0.25 * 3.0, 2.0 + 0.5 * 3.0, 3.0])
        self.assertTrue(torch.allclose(out, expected))

    def test_compute_gae_distinguishes_terminated_vs_truncated(self):
        rewards = torch.tensor([1.0, 1.0])
        values = torch.tensor([0.5, 0.5])
        next_values = torch.tensor([0.5, 10.0])

        # Step 1 is truncated (terminated=0, done=1) -> must bootstrap next_values[1] = 10.0
        terminateds_trunc = torch.tensor([0.0, 0.0])
        dones_trunc = torch.tensor([0.0, 1.0])
        adv_trunc, _ = compute_gae(
            rewards, values, next_values, terminateds_trunc, dones_trunc, gamma=0.99, gae_lambda=0.95
        )
        self.assertAlmostEqual(float(adv_trunc[1]), 1.0 + 0.99 * 10.0 - 0.5, places=4)

        # Step 1 is terminated (terminated=1, done=1) -> must NOT bootstrap next_values[1]
        terminateds_term = torch.tensor([0.0, 1.0])
        adv_term, _ = compute_gae(
            rewards, values, next_values, terminateds_term, dones_trunc, gamma=0.99, gae_lambda=0.95
        )
        self.assertAlmostEqual(float(adv_term[1]), 1.0 - 0.5, places=4)

    def test_orthogonal_init_and_checkpoint_roundtrip(self):
        policy = Policy(state_space=11, action_space=3, hidden_dim=64)
        self.assertLess(float(policy.fc3_actor_mean.weight.std()), 0.1)

        agent = Agent(policy=policy, algorithm="actor_critic", obs_norm=True)
        for i in range(5):
            agent.get_action(np.ones(11, dtype=np.float32) * (i + 1), evaluation=False)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "test.mdl")
            agent.save_checkpoint(ckpt)
            loaded = Agent.load_checkpoint(ckpt, device="cpu")
            self.assertTrue(loaded.obs_norm)
            self.assertIsNotNone(loaded.obs_rms)
            self.assertTrue(np.allclose(agent.obs_rms.mean, loaded.obs_rms.mean))
            self.assertTrue(np.allclose(agent.obs_rms.var, loaded.obs_rms.var))

            s = np.ones(11, dtype=np.float32) * 3.0
            a1, _, _ = agent.get_action(s, evaluation=True)
            a2, _, _ = loaded.get_action(s, evaluation=True)
            self.assertTrue(torch.allclose(a1, a2))

    def test_running_mean_std(self):
        rms = RunningMeanStd((3,))
        x = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float64)
        rms.update(x)
        normed = rms.normalize(np.array([2.0, 3.0, 4.0], dtype=np.float32))
        self.assertTrue(np.allclose(normed, np.zeros(3), atol=1e-3))

    def test_ppo_update_modifies_weights_and_stays_finite(self):
        policy = Policy(state_space=11, action_space=3, hidden_dim=64)
        agent = Agent(policy=policy, algorithm="ppo", obs_norm=True)
        before = policy.fc1_actor.weight.detach().clone()
        for t in range(128):
            s = np.random.randn(11).astype(np.float32)
            ns = np.random.randn(11).astype(np.float32)
            a, lp, ent = agent.get_action(s)
            agent.store_outcome(s, ns, lp, 1.0, terminated=(t == 63), truncated=(t == 127), entropy=ent, action=a)
        agent.update_policy(progress_remaining=0.5)
        after = policy.fc1_actor.weight.detach()
        self.assertFalse(torch.allclose(before, after))
        self.assertTrue(torch.isfinite(after).all())


if __name__ == "__main__":
    unittest.main()
