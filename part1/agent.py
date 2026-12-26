"""Policy network, GAE computation, and RL agents (REINFORCE, GAE Actor-Critic, Clipped PPO)."""
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal


class RunningMeanStd:
    """Tracks running mean and variance using Welford's online algorithm."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float32) - self.mean.astype(np.float32)) / np.sqrt(
            self.var.astype(np.float32) + 1e-8
        )
        return np.clip(normed, -clip, clip)

    def state_dict(self) -> Dict[str, object]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.mean = np.array(state["mean"], dtype=np.float64)
        self.var = np.array(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def discount_rewards(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute Monte Carlo discounted returns for a single episode."""
    discounted_r = torch.zeros_like(rewards)
    running_add = 0.0
    for t in reversed(range(rewards.size(-1))):
        running_add = running_add * gamma + rewards[t]
        discounted_r[t] = running_add
    return discounted_r


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminateds: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) with true termination masking.

    `terminateds` (0 or 1) controls bootstrapping of `next_values` so truncated
    episodes (time-limit timeouts) still bootstrap V(s_T).
    `dones` (`terminated | truncated`) resets GAE accumulation across episode boundaries.
    """
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(rewards.size(0))):
        non_terminal = 1.0 - terminateds[t]
        non_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * non_terminal - values[t]
        gae = delta + gamma * gae_lambda * non_done * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


class Policy(torch.nn.Module):
    """Separate Actor-Critic MLP with orthogonal weight initialization."""

    def __init__(self, state_space: int, action_space: int, hidden_dim: int = 64):
        super().__init__()
        self.state_space = state_space
        self.action_space = action_space
        self.hidden = hidden_dim
        self.tanh = torch.nn.Tanh()

        # Actor network
        self.fc1_actor = torch.nn.Linear(state_space, self.hidden)
        self.fc2_actor = torch.nn.Linear(self.hidden, self.hidden)
        self.fc3_actor_mean = torch.nn.Linear(self.hidden, action_space)
        self.log_std = torch.nn.Parameter(torch.full((action_space,), -0.5))

        # Critic network
        self.fc1_critic = torch.nn.Linear(state_space, self.hidden)
        self.fc2_critic = torch.nn.Linear(self.hidden, self.hidden)
        self.fc3_critic_value = torch.nn.Linear(self.hidden, 1)

        self.init_weights()

    def init_weights(self) -> None:
        sqrt2 = float(np.sqrt(2.0))
        for layer in (self.fc1_actor, self.fc2_actor, self.fc1_critic, self.fc2_critic):
            torch.nn.init.orthogonal_(layer.weight, gain=sqrt2)
            torch.nn.init.zeros_(layer.bias)
        torch.nn.init.orthogonal_(self.fc3_actor_mean.weight, gain=0.01)
        torch.nn.init.zeros_(self.fc3_actor_mean.bias)
        torch.nn.init.orthogonal_(self.fc3_critic_value.weight, gain=1.0)
        torch.nn.init.zeros_(self.fc3_critic_value.bias)

    def forward(self, x: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        x_actor = self.tanh(self.fc1_actor(x))
        x_actor = self.tanh(self.fc2_actor(x_actor))
        action_mean = self.fc3_actor_mean(x_actor)

        log_std = torch.clamp(self.log_std, min=-4.6, max=0.7)
        sigma = torch.exp(log_std)
        normal_dist = Normal(action_mean, sigma)

        x_critic = self.tanh(self.fc1_critic(x))
        x_critic = self.tanh(self.fc2_critic(x_critic))
        state_value = self.fc3_critic_value(x_critic)

        return normal_dist, state_value


class Agent:
    """REINFORCE, episodic GAE Actor-Critic, and from-scratch Clipped PPO agent."""

    def __init__(
        self,
        policy: Policy,
        device: str = "cpu",
        baseline: Optional[float] = None,
        algorithm: str = "reinforce",
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        lr_actor: float = 1e-3,
        lr_critic: float = 2e-3,
        ppo_lr: float = 3e-4,
        ppo_epochs: int = 10,
        minibatch_size: int = 64,
        clip_eps: float = 0.2,
        entropy_coef: float = 1e-3,
        critic_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        obs_norm: bool = False,
    ):
        self.train_device = device
        self.policy = policy.to(self.train_device)
        self.algorithm = algorithm
        self.baseline = baseline
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ppo_lr = ppo_lr
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.critic_coef = critic_coef
        self.max_grad_norm = max_grad_norm
        self.obs_norm = obs_norm
        self.obs_rms = RunningMeanStd((policy.state_space,)) if obs_norm else None

        self.actor_params = [
            *self.policy.fc1_actor.parameters(),
            *self.policy.fc2_actor.parameters(),
            *self.policy.fc3_actor_mean.parameters(),
            self.policy.log_std,
        ]
        self.critic_params = [
            *self.policy.fc1_critic.parameters(),
            *self.policy.fc2_critic.parameters(),
            *self.policy.fc3_critic_value.parameters(),
        ]

        if self.algorithm == "ppo":
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.ppo_lr, eps=1e-5)
            self.critic_optimizer = None
        else:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.actor_params, "lr": lr_actor},
                    {"params": self.critic_params, "lr": lr_critic},
                ]
            )
            self.critic_optimizer = torch.optim.Adam(self.critic_params, lr=lr_critic)

        self.states = []
        self.next_states = []
        self.actions = []
        self.action_log_probs = []
        self.entropies = []
        self.rewards = []
        self.terminateds = []
        self.dones = []

    def _preprocess_state(self, state: np.ndarray, update_stats: bool = False) -> np.ndarray:
        if not self.obs_norm or self.obs_rms is None:
            return np.asarray(state, dtype=np.float32)
        if update_stats:
            self.obs_rms.update(state)
        return self.obs_rms.normalize(state)

    def get_action(
        self, state: np.ndarray, evaluation: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        norm_state = self._preprocess_state(state, update_stats=not evaluation)
        x = torch.from_numpy(norm_state).float().to(self.train_device)
        normal_dist, _ = self.policy(x)

        if evaluation:
            return normal_dist.mean, None, None

        if self.algorithm == "ppo":
            with torch.no_grad():
                action = normal_dist.sample()
                action_log_prob = normal_dist.log_prob(action).sum()
                entropy = normal_dist.entropy().sum()
            return action, action_log_prob, entropy

        action = normal_dist.sample()
        action_log_prob = normal_dist.log_prob(action).sum()
        entropy = normal_dist.entropy().sum()
        return action, action_log_prob, entropy

    def store_outcome(
        self,
        state: np.ndarray,
        next_state: np.ndarray,
        action_log_prob: torch.Tensor,
        reward: float,
        terminated: bool,
        truncated: bool,
        entropy: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
    ) -> None:
        norm_s = self._preprocess_state(state, update_stats=False)
        norm_ns = self._preprocess_state(next_state, update_stats=False)
        self.states.append(torch.from_numpy(norm_s).float())
        self.next_states.append(torch.from_numpy(norm_ns).float())
        if action is not None:
            self.actions.append(action.detach().cpu())
        self.action_log_probs.append(action_log_prob)
        if entropy is not None:
            self.entropies.append(entropy)
        self.rewards.append(float(reward))
        self.terminateds.append(float(terminated))
        self.dones.append(float(terminated or truncated))

    def _clear_buffer(self) -> None:
        self.states.clear()
        self.next_states.clear()
        self.actions.clear()
        self.action_log_probs.clear()
        self.entropies.clear()
        self.rewards.clear()
        self.terminateds.clear()
        self.dones.clear()

    def update_policy(self, progress_remaining: float = 1.0) -> None:
        if not self.rewards:
            return

        states = torch.stack(self.states, dim=0).to(self.train_device)
        next_states = torch.stack(self.next_states, dim=0).to(self.train_device)
        action_log_probs = torch.stack(self.action_log_probs, dim=0).to(self.train_device)
        rewards = torch.tensor(self.rewards, dtype=torch.float32, device=self.train_device)
        terminateds = torch.tensor(self.terminateds, dtype=torch.float32, device=self.train_device)
        dones = torch.tensor(self.dones, dtype=torch.float32, device=self.train_device)
        entropies = (
            torch.stack(self.entropies, dim=0).to(self.train_device)
            if self.entropies
            else torch.zeros_like(action_log_probs)
        )
        actions = (
            torch.stack(self.actions, dim=0).to(self.train_device)
            if self.actions
            else None
        )

        self._clear_buffer()

        if self.algorithm == "reinforce":
            returns = discount_rewards(rewards, self.gamma)
            if self.baseline is not None:
                returns = returns - self.baseline
            loss = -(action_log_probs * returns).mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            return

        if self.algorithm == "actor_critic":
            _, state_values = self.policy(states)
            state_values = state_values.squeeze(-1)
            with torch.no_grad():
                _, next_state_values = self.policy(next_states)
                next_state_values = next_state_values.squeeze(-1)

            advantages, returns = compute_gae(
                rewards=rewards,
                values=state_values.detach(),
                next_values=next_state_values,
                terminateds=terminateds,
                dones=dones,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            actor_loss = -(action_log_probs * advantages).mean()
            critic_loss = F.mse_loss(state_values, returns)
            entropy_loss = -entropies.mean()
            loss = actor_loss + self.critic_coef * critic_loss + self.entropy_coef * entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # Extra critic-only regression steps per episode so V(s) tracks returns sharply
            if self.critic_optimizer is not None:
                for _ in range(3):
                    _, v_pred = self.policy(states)
                    c_loss = F.mse_loss(v_pred.squeeze(-1), returns)
                    self.critic_optimizer.zero_grad()
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
                    self.critic_optimizer.step()
            return

        if self.algorithm == "ppo":
            if actions is None:
                raise RuntimeError("PPO requires stored actions.")
            for pg in self.optimizer.param_groups:
                pg["lr"] = max(1e-5, self.ppo_lr * progress_remaining)

            with torch.no_grad():
                _, state_values = self.policy(states)
                _, next_state_values = self.policy(next_states)
                state_values = state_values.squeeze(-1)
                next_state_values = next_state_values.squeeze(-1)
                advantages, returns = compute_gae(
                    rewards=rewards,
                    values=state_values,
                    next_values=next_state_values,
                    terminateds=terminateds,
                    dones=dones,
                    gamma=self.gamma,
                    gae_lambda=self.gae_lambda,
                )

            n_samples = states.size(0)
            old_log_probs = action_log_probs.detach()
            batch_size = min(self.minibatch_size, n_samples)

            for _ in range(self.ppo_epochs):
                perm = torch.randperm(n_samples, device=self.train_device)
                for start in range(0, n_samples, batch_size):
                    idx = perm[start : start + batch_size]
                    dist, v_pred = self.policy(states[idx])
                    v_pred = v_pred.squeeze(-1)
                    new_log_probs = dist.log_prob(actions[idx]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                    mb_adv = advantages[idx]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    ratio = torch.exp(new_log_probs - old_log_probs[idx])
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = F.mse_loss(v_pred, returns[idx])
                    loss = actor_loss + self.critic_coef * critic_loss - 0.0 * entropy

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.optimizer.step()
            return

        raise ValueError(f"Unsupported algorithm: {self.algorithm}")

    def save_checkpoint(self, path: str) -> None:
        payload = {
            "policy_state_dict": self.policy.state_dict(),
            "obs_rms": self.obs_rms.state_dict() if self.obs_rms is not None else None,
            "config": {
                "state_space": self.policy.state_space,
                "action_space": self.policy.action_space,
                "hidden_dim": self.policy.hidden,
                "algorithm": self.algorithm,
                "baseline": self.baseline,
                "obs_norm": self.obs_norm,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cpu") -> "Agent":
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg = payload["config"]
        policy = Policy(
            state_space=cfg["state_space"],
            action_space=cfg["action_space"],
            hidden_dim=cfg["hidden_dim"],
        )
        policy.load_state_dict(payload["policy_state_dict"])
        agent = cls(
            policy=policy,
            device=device,
            baseline=cfg.get("baseline"),
            algorithm=cfg.get("algorithm", "reinforce"),
            obs_norm=cfg.get("obs_norm", False),
        )
        if payload.get("obs_rms") is not None and agent.obs_rms is not None:
            agent.obs_rms.load_state_dict(payload["obs_rms"])
        return agent
