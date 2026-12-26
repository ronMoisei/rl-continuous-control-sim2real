"""Domain Randomization wrapper for PandaPush-v3 supporting None, Fixed, UDR, and ADR."""
from typing import Dict, List, Optional, Tuple

import gymnasium as gym


class RandomizationWrapper(gym.Wrapper):
    """Applies cube-mass Domain Randomization (`none`, `fixed`, `udr`, `adr`).

    In `adr` (Automatic Domain Randomization, Akkaya et al. 2019), the sampling
    interval [mass_min, mass_max] starts at [source_mass, source_mass] and expands
    each boundary independently when a rolling window of boundary-sampled episodes
    exceeds `adr_perf_high`, or contracts if performance drops below `adr_perf_low`.
    """

    def __init__(
        self,
        env: gym.Env,
        mass_range: Tuple[float, float] = (0.5, 8.0),
        mode: str = "none",
        source_mass: float = 1.0,
        fixed_mass: Optional[float] = None,
        adr_step: float = 0.25,
        adr_perf_high: float = -1.0,
        adr_perf_low: float = -3.5,
        adr_buffer_size: int = 10,
        boundary_prob: float = 0.5,
        verbose: bool = False,
    ):
        super().__init__(env)
        if mode not in {"none", "fixed", "udr", "adr"}:
            raise ValueError(f"Unsupported randomization mode: '{mode}'")

        self.mode = mode
        self.mass_range = mass_range
        self.mass_min_limit, self.mass_max_limit = float(mass_range[0]), float(mass_range[1])
        self.source_mass = float(source_mass)
        self.fixed_mass = float(fixed_mass) if fixed_mass is not None else self.source_mass

        if self.mode == "adr":
            self.mass_min = self.source_mass
            self.mass_max = self.source_mass
        elif self.mode == "fixed":
            self.mass_min = self.fixed_mass
            self.mass_max = self.fixed_mass
        else:
            self.mass_min = self.mass_min_limit
            self.mass_max = self.mass_max_limit

        self.adr_step = float(adr_step)
        self.adr_perf_high = float(adr_perf_high)
        self.adr_perf_low = float(adr_perf_low)
        self.adr_buffer_size = int(adr_buffer_size)
        self.boundary_prob = float(boundary_prob)
        self.verbose = verbose

        self.lower_buffer: List[float] = []
        self.upper_buffer: List[float] = []
        self.last_sample_type: str = "none"
        self.last_sampled_mass: Optional[float] = None
        self.episode_return: float = 0.0
        self.episode_count: int = 0
        self.adr_history: List[Dict[str, float]] = [
            {"episode": 0, "mass_min": self.mass_min, "mass_max": self.mass_max}
        ]

    def _sample_mass(self) -> Optional[float]:
        if self.mode == "none":
            self.last_sample_type = "none"
            return None

        if self.mode == "fixed":
            self.last_sample_type = "fixed"
            return self.fixed_mass

        if self.mode == "udr":
            self.last_sample_type = "uniform"
            return float(self.np_random.uniform(self.mass_min, self.mass_max))

        # ADR: sample boundary with probability `boundary_prob`, else uniform interior
        if self.np_random.random() < self.boundary_prob:
            if self.np_random.random() < 0.5:
                self.last_sample_type = "lower_boundary"
                return float(self.mass_min)
            self.last_sample_type = "upper_boundary"
            return float(self.mass_max)

        self.last_sample_type = "uniform"
        return float(self.np_random.uniform(self.mass_min, self.mass_max))

    def _update_adr(self) -> None:
        if self.last_sample_type == "lower_boundary":
            self.lower_buffer.append(self.episode_return)
            if len(self.lower_buffer) >= self.adr_buffer_size:
                mean_ret = sum(self.lower_buffer) / len(self.lower_buffer)
                self.lower_buffer.clear()
                if mean_ret >= self.adr_perf_high:
                    self.mass_min = max(self.mass_min_limit, self.mass_min - self.adr_step)
                elif mean_ret <= self.adr_perf_low:
                    self.mass_min = min(self.source_mass, self.mass_min + self.adr_step)
                self.adr_history.append(
                    {
                        "episode": self.episode_count,
                        "mass_min": self.mass_min,
                        "mass_max": self.mass_max,
                    }
                )

        elif self.last_sample_type == "upper_boundary":
            self.upper_buffer.append(self.episode_return)
            if len(self.upper_buffer) >= self.adr_buffer_size:
                mean_ret = sum(self.upper_buffer) / len(self.upper_buffer)
                self.upper_buffer.clear()
                if mean_ret >= self.adr_perf_high:
                    self.mass_max = min(self.mass_max_limit, self.mass_max + self.adr_step)
                elif mean_ret <= self.adr_perf_low:
                    self.mass_max = max(self.source_mass, self.mass_max - self.adr_step)
                self.adr_history.append(
                    {
                        "episode": self.episode_count,
                        "mass_min": self.mass_min,
                        "mass_max": self.mass_max,
                    }
                )

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += float(reward)

        if terminated or truncated:
            self.episode_count += 1
            if self.mode == "adr":
                self._update_adr()

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.episode_return = 0.0

        new_mass = self._sample_mass()
        self.last_sampled_mass = new_mass

        if new_mass is not None:
            sim = self.env.unwrapped.task.sim
            object_body_id = sim._bodies_idx["object"]
            sim.physics_client.changeDynamics(
                bodyUniqueId=object_body_id,
                linkIndex=-1,
                mass=float(new_mass),
            )
            if self.verbose:
                print(
                    f"[{self.mode}] mass={new_mass:.2f} "
                    f"range=[{self.mass_min:.2f}, {self.mass_max:.2f}] "
                    f"type={self.last_sample_type}"
                )

        return obs, info
