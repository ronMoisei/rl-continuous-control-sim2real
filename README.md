# Continuous Control & Sim2Real Transfer in Reinforcement Learning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.3-0081a7.svg)](https://gymnasium.farama.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.9-2a9d8f.svg)](https://mujoco.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.8-5e60ce.svg)](https://stable-baselines3.readthedocs.io/)

A two-part reinforcement learning benchmark and engineering refactor covering:
1. **Part 1 (`Hopper-v4`):** Custom PyTorch policy-gradient implementations (**REINFORCE**, **REINFORCE with Baseline**, **GAE Actor-Critic**, and **Clipped PPO**) trained from scratch in MuJoCo.
2. **Part 2 (`PandaPush-v3`):** **Sim2Real transfer** across a 5× cube-mass shift (`1.0 kg` source → `5.0 kg` target) using **Uniform Domain Randomization (UDR)** and **Automatic Domain Randomization (ADR)** with **SAC** and **PPO** in PyBullet.

| Part 1: `Hopper-v4` (GAE Actor-Critic) | Part 2: `PandaPush-v3` Target `5.0 kg` (SAC + ADR) |
| :---: | :---: |
| ![Hopper-v4 Demo](assets/part1_hopper_demo.gif) | ![PandaPush-v3 Demo](assets/part2_push_demo.gif) |

---

## Part 1: Policy Gradients & PPO from Scratch (`Hopper-v4`)

### Key Engineering Fixes & Improvements
- **Orthogonal Weight Initialization:** Replaced `normal_(std=1.0)` initialization (which saturated `Tanh` activations and caused early policy collapse) with orthogonal initialization (`gain=sqrt(2)` hidden, `0.01` policy output, `1.0` value head).
- **Correct Bootstrapping Mask:** Fixed episode-end bootstrapping so only true `terminated` states zero out future value estimates, preserving value bootstrapping on `truncated` (time-limit) episodes in `compute_gae`.
- **Online Observation Normalization:** Added `RunningMeanStd` state normalization persisted inside checkpoints (`agent.py`) so evaluation uses the exact training normalization statistics.
- **Stabilized Actor-Critic:** Replaced slow, unstable 1-step TD updates with episodic **GAE**, 3 extra critic regression steps per episode, action clipping to `[-1, 1]`, and gradient norm clipping (`0.5`).
- **From-Scratch Clipped PPO:** Implemented multi-epoch minibatch Clipped PPO (`ppo`, 400k steps, rollout 2048, 10 epochs, minibatch 64, linear LR decay).

### Before vs. After Benchmark (`Hopper-v4`)
> Baseline numbers from the original 5-seed (`10k` episodes) implementation vs. the refactored 3-seed (`seeds 10, 20, 30`) suite in [`results/part1_summary.csv`](results/part1_summary.csv).

| Algorithm | Original Final (Last 100) | Refactored Final (Last 100) | Original Peak (100-ep) | Refactored Peak (100-ep) | Time / Seed (Orig → Ref) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `reinforce_nobaseline` | `209.0 ± 63.6` | `112.28 ± 93.55` | `315.1 ± 87.2` | `490.59 ± 63.47` | `~8.1 → 5.12 min` |
| `reinforce_baseline20` | `272.5 ± 59.7` | `279.49 ± 87.79` | `392.6 ± 106.0` | `454.87 ± 129.76` | `~9.3 → 7.34 min` |
| **`actor_critic` (GAE + ObsNorm)** | `210.6 ± 46.4` | **`1651.31 ± 66.78`** (**~7.8×**) | `490.9 ± 52.2` | **`1696.12 ± 78.32`** (**~3.5×**) | `~34.6 → 12.41 min` (**~2.8× faster**) |
| **`ppo` (From Scratch, Clipped GAE)** | *—* | **`1424.15 ± 113.49`** | *—* | **`1453.72 ± 131.70`** | *—* → **`6.30 min`** |

| Learning Curves (3 Seeds) | Training Wall-Clock Time |
| :---: | :---: |
| ![Part 1 Learning Curves](assets/part1_learning_curves.png) | ![Part 1 Training Time](assets/part1_training_time.png) |

---

## Part 2: Sim2Real Domain Randomization (`PandaPush-v3`)

### Key Engineering Fixes & Improvements
- **True Per-Boundary ADR ([`part2/rand_wrapper.py`](part2/rand_wrapper.py)):** Replaced the naive implementation (which expanded both bounds on every episode regardless of sample origin and degenerated into UDR) with **Automatic Domain Randomization (Akkaya et al., 2019)**: `50%` boundary sampling (`mass_min` / `mass_max`), independent rolling performance buffers, and per-algorithm calibrated thresholds (`SAC: [-3.5, -1.2]`, `PPO: [-5.5, -3.0]`).
- **OOD Mass-Sweep Support:** Added `mode="fixed"` in `RandomizationWrapper` to evaluate policies deterministically across `[0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 10.0, 12.0, 15.0]` kg.
- **Evaluation & GoalEnv Fixes:** Fixed the checkpoint path bug that previously skipped seeds `20` and `30`, removed `VecNormalize` on `PandaPush-v3` (which distorted `Dict` GoalEnv `achieved_goal`/`desired_goal` alignment), and evaluated `final_model.zip` for UDR/ADR so ADR checkpoints reflect the full expanded curriculum.

### Sim2Real Transfer Results (3 Seeds × 50 Episodes)
Source environment uses a `1.0 kg` cube (`type="source"`); target environment uses a `5.0 kg` cube (`type="target"`). Full per-seed results are in [`results/part2_evaluation.csv`](results/part2_evaluation.csv) and [`results/part2_mass_sweep.csv`](results/part2_mass_sweep.csv).

| Configuration | SAC Mean Return | SAC Success Rate | PPO Mean Return | PPO Success Rate |
| :--- | :---: | :---: | :---: | :---: |
| `Source -> Source` | `-0.430 ± 0.063` | `99.3% ± 1.2%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `Source -> Target (Zero-Shot)` | `-0.587 ± 0.101` | `96.0% ± 2.0%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `Target -> Target (Oracle)` | `-0.406 ± 0.031` | `100.0% ± 0.0%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `UDR -> Source` | `-0.380 ± 0.035` | `100.0% ± 0.0%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `UDR -> Target` | `-0.417 ± 0.042` | `100.0% ± 0.0%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `ADR -> Source` | `-0.585 ± 0.048` | `96.7% ± 1.2%` | `-3.523 ± 0.254` | `19.3% ± 4.2%` |
| `ADR -> Target` | `-0.615 ± 0.110` | **`97.3% ± 4.6%`** | `-3.523 ± 0.254` | `19.3% ± 4.2%` |

- **OOD Mass Sweep (`0.5 kg` → `15.0 kg`):** SAC maintains **`97.8%` (UDR)** and **`90.0%` (ADR)** success even at **`15.0 kg`** (3× target mass, 15× source mass), whereas on-policy PPO without Hindsight Experience Replay (HER) plateaus at `18.9%` on `PandaPush-v3`.
- **ADR Curriculum Expansion:** Starting from `[1.0, 1.0]` kg, SAC ADR automatically expands to `[0.5, 6.75–8.0]` kg across all 3 seeds, and PPO ADR expands to `[0.5, 2.75–3.5]` kg.

| Sim2Real Comparison | Out-of-Distribution Mass Sweep (`0.5–15.0 kg`) |
| :---: | :---: |
| ![Part 2 Sim2Real](assets/part2_sim2real_comparison.png) | ![Part 2 Mass Sweep](assets/part2_mass_sweep.png) |

<p align="center">
  <img src="assets/part2_adr_curriculum.png" alt="Part 2 ADR Curriculum" width="760">
</p>

---

## Quickstart

### 1. Local Setup
```bash
python -m venv .venv
# Activate the virtual environment, then install dependencies:
pip install -r requirements.txt
pip install -e part2/panda-gym
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce Training & Evaluation
```bash
# Part 1: Hopper-v4
cd part1
python train.py --algo all --seeds 10 20 30
python evaluate.py
python plot_results.py

# Part 2: PandaPush-v3 (set PYTHONPATH=part2/panda-gym if not installed editable)
cd ../part2
python train.py --algo both --seeds 10 20 30
python evaluate.py --algo both --seeds 10 20 30 --episodes 50
python plot_results.py
```

### 4. Docker
```bash
docker build -t rl-sim2real .
docker run --rm rl-sim2real python -m unittest discover -s tests -v
```

---

## Repository Structure
```text
.
├── assets/                 # Benchmark plots and rollout GIFs
├── part1/                  # Hopper-v4: REINFORCE, GAE Actor-Critic, Clipped PPO
│   ├── agent.py
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_results.py
│   └── make_video.py
├── part2/                  # PandaPush-v3: Sim2Real UDR & ADR (SAC / PPO)
│   ├── panda-gym/          # Customized PandaPush-v3 (source=1.0 kg, target=5.0 kg)
│   ├── rand_wrapper.py     # RandomizationWrapper (none, fixed, udr, adr)
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_results.py
│   └── make_video.py
├── results/                # Aggregated CSVs and per-seed learning/ADR logs
├── tests/                  # Unit tests (unittest) for Part 1 agents & Part 2 ADR
├── Dockerfile
└── requirements.txt
```

---

## Attribution
Originally developed as a graduate Reinforcement Learning course project at **Politecnico di Torino** (Fundamentals of AI and Machine Learning / Deep Learning), then refactored, debugged, and extended with GAE, Clipped PPO, true per-boundary ADR, OOD evaluation, automated tests, and reproducible multi-seed benchmarks.
