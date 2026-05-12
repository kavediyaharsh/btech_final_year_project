# Intelligent Resource Allocation Framework for 5G Networks Using Deep Reinforcement Learning

<p align="center">
  <img src="https://img.shields.io/badge/MATLAB-R2025b-blue?logo=mathworks&logoColor=white" />
  <img src="https://img.shields.io/badge/Algorithm-Double%20DQN-orange" />
  <img src="https://img.shields.io/badge/Domain-5G%20Networks-green" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen" />
</p>

> **B.Tech Final Year Capstone Project**
> Electronics & Telecommunication Engineering
> Bharati Vidyapeeth Deemed University, College of Engineering, Pune – 411043
> Academic Year 2025–26

---

## Authors

| Name | PRN | Role |
|---|---|---|
| **Harsh Kavediya** | 2214110377 | Testing, Visualization, Baseline Implementation (Step 3–5) |
| **Shravani Warale** | 2214110372 | Research, Literature Survey, Documentation |
| **Achintya Tej** | 2214110733 | AI/ML Architecture, DDQN Training Pipeline (Step 1–2) |

**Project Guide:** Prof. Dr. Deepak K. Ray
**Department:** Electronics & Telecommunication Engineering

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [System Architecture](#system-architecture)
- [Prerequisites](#prerequisites)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
  - [Step 1 — Generate Network Data](#step-1--generate-network-data)
  - [Step 2 — Train the DDQN Agent](#step-2--train-the-ddqn-agent)
  - [Step 3 — Evaluate Against Baselines](#step-3--evaluate-against-baselines)
  - [Step 4 — Generate All Result Figures](#step-4--generate-all-result-figures)
  - [Step 5 — Scaling Study](#step-5--scaling-study)
- [Algorithm Details](#algorithm-details)
  - [Double DQN Architecture](#double-dqn-architecture)
  - [State Space](#state-space)
  - [Action Space](#action-space)
  - [Reward Function](#reward-function)
  - [Baseline Schedulers](#baseline-schedulers)
- [Results](#results)
  - [Performance Comparison](#performance-comparison)
  - [Output Figures](#output-figures)
- [Hyperparameters](#hyperparameters)
- [Technical Notes](#technical-notes)
- [Citation](#citation)
- [License](#license)

---

## Overview

This project presents a **Double Deep Q-Network (DDQN)** based intelligent resource allocation framework for 5G wireless networks. The system learns to dynamically allocate bandwidth and transmission power across discrete action levels, optimizing a five-component reward function covering throughput, fairness, latency, bit error rate, and packet loss rate simultaneously.

The entire pipeline is implemented from scratch in **MATLAB R2025b** — including the neural network forward pass, He weight initialization, Adam optimizer, experience replay buffer, and the DDQN dual-network (online + target) architecture — without dependency on the MATLAB Reinforcement Learning Toolbox. Network data is generated using a custom AR(1)-based 5G simulation function (`sim5G_network`) that produces realistic per-user SINR traces from path-loss and interference physics.

**The core contribution** is a unified framework that pairs adaptive macro-level DDQN action selection (4 discrete resource allocation levels) with a max-min fair resource block (RB) micro-allocation layer, achieving simultaneous improvements in throughput, latency, and fairness — a balance that static schedulers (Round-Robin, Proportional Fair) cannot achieve.

---

## Key Results

Evaluated over **N = 500 test slots** with **U = 10 users**:

| Metric | DDQN (Proposed) | Round-Robin | Proportional Fair |
|---|---|---|---|
| Average Throughput (Mbps) | **85.82** | 50.59 | 51.77 |
| Average Latency (ms) | **14.23** | 268.55 | 409.31 |
| Jain's Fairness Index | **0.992** | 0.987 | 0.872 |
| Spectral Efficiency (bps/Hz) | **1.328** | 1.236 | 1.264 |
| BER (BPSK, packet-weighted) | **3 × 10⁻⁶** | 7 × 10⁻⁶ | 4 × 10⁻⁶ |
| PLR (Erlang-B M/M/1/K) | **0.207** | 0.334 | 0.334 |

DDQN outperforms Round-Robin by **+69.6% throughput** and **−94.7% latency**, and Proportional Fair by **+65.8% throughput** and **−96.5% latency**.

---

## System Architecture

```
5G Network Simulation  [sim5G_network — AR(1) model]
         │
         ▼
  Raw Parameters per slot:
  [BW (MHz), Power (W), UserDensity, Latency (ms), Interference (dBm)]
  + Per-user SINR matrix [N × U] — physics-based path loss model
         │
         ▼
  Feature Extraction  [extract6()]
  Z-score normalized 5-D state vector:
  [SE, Network Load, Delay Factor, SNR_std, SNR_min]
         │
         ▼
┌─────────────────────────────────────────────┐
│           DDQN Agent                        │
│  Online Network:  5 → 256 → 128 → 4        │
│  Target Network:  5 → 256 → 128 → 4        │
│  He initialization  |  ReLU activations     │
│  Adam optimizer (LR = 2e-4)                 │
│  Experience Replay (buffer = 12,000)        │
│  Target update every 150 steps              │
│  ε-greedy: 1.00 → 0.03 over 10,000 eps     │
└─────────────────────────────────────────────┘
         │
         ▼
  Action: LOW / MEDIUM / HIGH / FULL
  (BW fractions: 33%, 60%, 90%, 100%)
  (Pwr fractions: 25%, 55%, 90%, 100%)
         │
         ▼
  Max-Min Fair RB Allocation
  (extra RBs assigned to weakest-SINR users)
         │
         ▼
  Energy-Aware SLA-Constrained Inference
  [select_action_energy_aware()]
         │
         ▼
  Reward: Rₜ = 0.36·r_thr + 0.28·r_fair + 0.16·r_lat + 0.12·r_ber + 0.08·r_plr
         │
         ▼
  Comparison: DDQN vs Round-Robin vs Proportional Fair
  Scaling:    U = 5, 10, 20, 50 users
```

---

## Prerequisites

### Required Software

| Requirement | Version | Notes |
|---|---|---|
| MATLAB | R2022b or later (tested on R2025b) | Core runtime |
| Signal Processing Toolbox | Any | Used for `erfc()` in BER calculation |
| Statistics and Machine Learning Toolbox | Any | Used for `std()`, `mean()` operations |

> **No additional toolboxes required.** The Reinforcement Learning Toolbox, Deep Learning Toolbox, and GPU Coder are **not** dependencies. The entire DDQN is custom-implemented in base MATLAB.

### Hardware

| Requirement | Minimum | Recommended |
|---|---|---|
| RAM | 4 GB | 8 GB+ |
| CPU | Any modern multi-core | Apple Silicon / Intel i5+ |
| GPU | Not required | Not required |
| Disk space | ~50 MB (for generated .mat files) | — |

> **Training time estimate:** Step 2 (10,000 episodes) takes approximately **5–15 minutes** on a standard laptop CPU depending on hardware. No GPU is required or used.

---

## Repository Structure

```
btech_final_year_project/
│
├── step1.m                  # Data generation — AR(1) 5G network simulation
├── step2.m                  # DDQN training — 10,000 episodes, Adam optimizer
├── step3.m                  # Evaluation — DDQN vs Round-Robin vs Prop. Fair
├── step4.m                  # Figure generation — 8 result plots at 300 DPI
├── step5.m                  # Scaling study — U = 5, 10, 20, 50 users
│
├── results_table.txt        # Human-readable results (auto-generated by step3)
├── scaling_table.txt        # Scaling study results (auto-generated by step5)
│
└── README.md
```

### Generated Files (not tracked by git — see `.gitignore`)

After running all steps, the following files will be created locally:

```
network_data.mat             # Training and test datasets (Step 1 output)
trained_agent.mat            # Trained DDQN weights (Step 2 output)
training_log.mat             # Per-episode metrics log (Step 2 output)
results.mat                  # Test evaluation results (Step 3 output)
scaling_results.mat          # Scaling study results (Step 5 output)
training_curves.png          # 8-panel training convergence figure (Step 2)
Fig1_throughput.png          # Throughput bar chart (Step 4)
Fig2_fairness.png            # Fairness bar chart (Step 4)
Fig3_latency.png             # Latency bar chart (Step 4)
Fig4_ber.png                 # BER bar chart (Step 4)
Fig5_plr.png                 # PLR bar chart (Step 4)
Fig6_cdf.png                 # CDF panels — Throughput, Fairness, Latency (Step 4)
Fig7_radar_summary.png       # Radar chart — 6 metrics (Step 4)
Fig8_training_convergence.png # Convergence curves (Step 4)
Fig_Scale_Thr.png            # Throughput vs user count (Step 5)
Fig_Scale_Lat.png            # Latency vs user count (Step 5)
Fig_Scale_Fair.png           # Fairness vs user count (Step 5)
Fig_Scale_BER.png            # BER vs user count (Step 5)
Fig_Scale_PLR.png            # PLR vs user count (Step 5)
```

---

## How to Run

**Important:** The steps must be run **in order** (1 → 2 → 3 → 4 → 5). Each step depends on the `.mat` output of the previous one.

---

### Step 1 — Generate Network Data

```matlab
run('step1.m')
```

**What it does:**
- Runs `sim5G_network()` to generate AR(1)-based synthetic 5G traces
- Produces 2,000 training slots and 500 test slots for U = 10 users
- Computes per-user SINR using a physics-based path-loss model (noise floor: −100 dBm, SINR clipped to [1, 35] dB)
- Extracts and Z-score normalizes 5 state features via `extract6()`
- Saves normalization statistics (`norm_params`) for reuse in Steps 3 and 5

**Output file:** `network_data.mat`

**Console output:** Training feature means (should all be ~0.0000 — sanity check passes automatically)

**Expected runtime:** < 5 seconds

---

### Step 2 — Train the DDQN Agent

```matlab
run('step2.m')
```

**What it does:**
- Loads `network_data.mat`
- Initializes online and target networks with He initialization
- Trains for **10,000 episodes** using ε-greedy exploration (ε: 1.00 → 0.03)
- Updates online network weights via vectorized Adam optimizer every episode (once buffer ≥ 128)
- Syncs target network every 150 gradient steps
- Logs per-episode: reward, throughput, fairness (JFI), latency, BER, PLR, Q-values, action distribution
- Generates and saves `training_curves.png` (8-panel convergence figure)
- Prints a training summary for the last 300 episodes

**Output files:** `trained_agent.mat`, `training_log.mat`, `training_curves.png`

**Expected runtime:** 5–15 minutes (CPU, varies by hardware)

**Training progress is printed every 500 episodes:**
```
Ep      Reward    Thr(Mbps)  Fair      BER       Loss      ETA(m)
-----------------------------------------------------------------
500     0.7823    78.42      0.9812    0.000004  0.000821  12.3
1000    0.8104    82.17      0.9884    0.000003  0.000612  10.1
...
```

---

### Step 3 — Evaluate Against Baselines

```matlab
run('step3.m')
```

**What it does:**
- Loads `trained_agent.mat` and `network_data.mat`
- Evaluates DDQN (with energy-aware SLA inference via `select_action_energy_aware()`), Round-Robin, and Proportional Fair on all 500 test slots
- Both baselines use a fixed MEDIUM budget (Action 2: 60% BW, 55% Power) — ensuring any DDQN advantage comes from adaptive decisions, not a larger resource envelope
- Proportional Fair models practical constraints: 3 dB CQI quantization and slow EMA throughput tracking (α = 0.03)
- Saves all per-slot arrays and aggregate statistics
- Writes `results_table.txt` with the full comparison table

**Output files:** `results.mat`, `results_table.txt`

**Expected runtime:** < 10 seconds

**Console output (example):**
```
RESULTS  (N=500 test slots, U=10 users)
Metric                         DDQN         RR           PF
Throughput (Mbps)              85.8217      50.5901      51.7665
Jain's Fairness Index          0.9922       0.9867       0.8723
Latency (ms)                   14.2266      268.5488     409.3088
Spectral Efficiency (bps/Hz)   1.3276       1.2355       1.2640
BER (BPSK avg.)                0.000003     0.000007     0.000004
PLR (Erlang-B M/M/1/K)        0.2074       0.3337       0.3337

DDQN vs RR: Thr+69.6%  Fair+0.5%  Lat-94.7%  BER-57.1%  PLR-37.9%
DDQN vs PF: Thr+65.8%  Fair+13.8% Lat-96.5%  BER-25.0%  PLR-37.9%
```

---

### Step 4 — Generate All Result Figures

```matlab
run('step4.m')
```

**What it does:**
- Loads `results.mat` and `training_log.mat`
- Generates 8 publication-quality figures at 300 DPI:

| File | Description |
|---|---|
| `Fig1_throughput.png` | Bar chart: Average throughput (Mbps) — DDQN vs RR vs PF |
| `Fig2_fairness.png` | Bar chart: Jain's Fairness Index with target ≥ 0.75 reference line |
| `Fig3_latency.png` | Bar chart: Average latency (ms), lower is better |
| `Fig4_ber.png` | Bar chart: BER (packet-aware BPSK) |
| `Fig5_plr.png` | Bar chart: PLR (Erlang-B M/M/1/K model) |
| `Fig6_cdf.png` | CDF panels: Throughput, Fairness, and Latency distributions |
| `Fig7_radar_summary.png` | Radar/spider chart: 6 normalized metrics in one view |
| `Fig8_training_convergence.png` | DDQN training curves: Reward, Loss, Throughput, Q-values |

**Expected runtime:** < 30 seconds

---

### Step 5 — Scaling Study

```matlab
run('step5.m')
```

**What it does:**
- Loads `trained_agent.mat`
- Tests the trained DDQN (no retraining) against RR and PF across U = **5, 10, 20, 50** users
- Each scenario uses a fresh AR(1) trace with a deterministic per-U seed for reproducibility
- Applies training normalization statistics (`norm_params`) to avoid data leakage
- Generates 5 scaling plots (throughput, latency, fairness, BER, PLR vs user count)
- Writes `scaling_table.txt`

**Output files:** `scaling_results.mat`, `scaling_table.txt`, `Fig_Scale_Thr.png`, `Fig_Scale_Lat.png`, `Fig_Scale_Fair.png`, `Fig_Scale_BER.png`, `Fig_Scale_PLR.png`

**Expected runtime:** 1–2 minutes

---

## Algorithm Details

### Double DQN Architecture

This project uses **Double DQN (DDQN)** — a variant of Deep Q-Networks that addresses the overestimation bias of standard DQN by decoupling action *selection* from action *evaluation*:

- **Online network** selects the best next action: `a* = argmax Q_online(s', a)`
- **Target network** evaluates the Q-value of that action: `y = r + γ · Q_target(s', a*)`

This produces more conservative, stable Q-value estimates compared to standard DQN, which uses the same network for both operations. The target network parameters are held fixed and synced from the online network every **150 gradient steps** (`TGT_UPD = 150`), preventing the target from moving too fast and causing training instability.

The neural network uses **ReLU activations** throughout and **He initialization** (`W ~ N(0, √(2/fan_in))`), which is the standard initialization for ReLU networks. All weights are updated using the **Adam optimizer** with learning rate 2×10⁻⁴, β₁ = 0.9, β₂ = 0.999.

Experience replay uses a circular **replay buffer** of capacity 12,000 transitions. Mini-batches of 128 transitions are sampled uniformly at each gradient step, breaking temporal correlations in the training data.

### State Space

The agent observes a **5-dimensional Z-score normalized state vector** at each time slot:

| Feature | Formula | Physical Meaning |
|---|---|---|
| Spectral Efficiency (SE) | log₂(1 + mean(SINR_linear)) | Average channel quality across all users |
| Network Load (NL) | UserDensity / (BW + ε) | Traffic demand relative to available bandwidth |
| Delay Factor (DF) | Latency × \|Interference\| | Combined latency-interference stress indicator |
| SNR Standard Deviation | std(SINR_dB, U users) | Spread of channel quality — high = heterogeneous users |
| SNR Minimum | min(SINR_dB, U users) | Weakest user's signal quality — cell-edge indicator |

Features are computed by `extract6()` and normalized using training-set mean and standard deviation stored in `norm_params`. The same statistics are applied at test time without re-fitting.

### Action Space

The agent selects from 4 discrete resource allocation actions:

| Action | Label | BW Fraction | Power Fraction | Intended Use |
|---|---|---|---|---|
| 1 | LOW | 33% | 25% | Light load — energy-saving mode |
| 2 | MEDIUM | 60% | 55% | Baseline — matches RR/PF fixed budget |
| 3 | HIGH | 90% | 90% | Heavy load — high QoS requirement |
| 4 | FULL | 100% | 100% | Peak capacity — maximum demand |

The selected macro action determines the total available bandwidth fraction and power fraction for the slot. Within that budget, a **max-min fair RB allocation** distributes resource blocks among users, giving extra RBs to users with the weakest SINR — protecting cell-edge users from starvation.

During deployment (Step 3), an **energy-aware SLA constraint layer** (`select_action_energy_aware`) further refines the action:
- Under **low-risk** conditions (low load, low latency, good SNR): constrains candidate actions to {LOW, MEDIUM}
- Under **high-risk** conditions (heavy load, high latency, poor SNR): constrains candidate actions to {MEDIUM, HIGH, FULL}
- Otherwise: candidate actions are {LOW, MEDIUM, HIGH}

This prevents the agent from wasting energy on FULL allocation under light traffic or under-allocating during congestion.

### Reward Function

The reward at each time step is a weighted sum of five normalized components:

```
Rₜ = 0.36 · r_thr + 0.28 · r_fair + 0.16 · r_lat + 0.12 · r_ber + 0.08 · r_plr
```

| Component | Symbol | Weight | Normalization |
|---|---|---|---|
| Throughput reward | r_thr | 0.36 | tanh(thr / 150) |
| Jain's Fairness Index | r_fair | 0.28 | JFI ∈ [0, 1] |
| Latency penalty | r_lat | 0.16 | max(0, 1 − lat/50) |
| BER penalty | r_ber | 0.12 | max(0, 1 − BER/0.5) |
| PLR penalty | r_plr | 0.08 | max(0, 1 − PLR) |

BER uses a packet-aware BPSK model: per-user bit BER is computed from Eb/N0, mapped to 1024-bit packet error rate (PER), and then weighted by RB allocation. PLR uses the Erlang-B M/M/1/K model consistent with 3GPP TR 36.843 traffic modelling.

### Baseline Schedulers

Both baselines operate on a **fixed MEDIUM resource budget** (Action 2: 60% BW, 55% Power), ensuring that any performance difference reflects decision quality rather than resource quantity.

**Round-Robin (RR):** Channel-blind. Distributes resource blocks equally among all U users. Power is divided uniformly. No channel state information is used. Simple, fair, but inflexible.

**Proportional Fair (PF):** Channel-aware. Allocates RBs proportional to `r_inst / R̄` where r_inst is instantaneous spectral efficiency and R̄ is a slow EMA of historical throughput (α = 0.03). CQI is quantized at 3 dB steps (modelling practical CQI feedback granularity). PF optimizes throughput-fairness trade-off but has no latency awareness and no adaptive macro resource control.

---

## Results

### Performance Comparison

Full results from `results_table.txt` (N = 500 test slots, U = 10 users):

```
Metric                               | DDQN           | RR             | PF
------------------------------------------------------------------------------------------------------
Throughput (Mbps)                    | 85.821704      | 50.590060      | 51.766534
Jain's Fairness Index                | 0.992166       | 0.986720       | 0.872326
Latency (ms)                         | 14.226613      | 268.548759     | 409.308817
Spectral Efficiency (bps/Hz)         | 1.327635       | 1.235526       | 1.264016
BER (BPSK avg.)                      | 0.000003       | 0.000007       | 0.000004
PLR (Erlang-B M/M/1/K)               | 0.207357       | 0.333749       | 0.333749
```

### Output Figures

| Figure | Description |
|---|---|
| `training_curves.png` | 8-panel training convergence: reward, TD loss, throughput, JFI, latency, BER, Q-value diagnostics, action distribution |
| `Fig1_throughput.png` | Mean throughput comparison with error bars |
| `Fig2_fairness.png` | JFI comparison with target ≥ 0.75 reference |
| `Fig3_latency.png` | Mean latency comparison |
| `Fig4_ber.png` | BER comparison |
| `Fig5_plr.png` | PLR comparison |
| `Fig6_cdf.png` | CDF of throughput, fairness, and latency |
| `Fig7_radar_summary.png` | Radar chart — 6 normalized metrics |
| `Fig8_training_convergence.png` | Reward, loss, throughput, Q-value convergence curves |
| `Fig_Scale_Thr.png` | Throughput vs U = 5/10/20/50 |
| `Fig_Scale_Lat.png` | Latency vs U = 5/10/20/50 |
| `Fig_Scale_Fair.png` | Fairness vs U = 5/10/20/50 |
| `Fig_Scale_BER.png` | BER vs U = 5/10/20/50 |
| `Fig_Scale_PLR.png` | PLR vs U = 5/10/20/50 |

---

## Hyperparameters

| Parameter | Value | Location in Code |
|---|---|---|
| State dimension (S_DIM) | 5 | `step2.m` |
| Action dimension (A_DIM) | 4 | `step2.m` |
| Hidden layer 1 (H1) | 256 neurons | `step2.m` |
| Hidden layer 2 (H2) | 128 neurons | `step2.m` |
| Training episodes | 10,000 | `EPISODES` |
| Discount factor γ | 0.93 | `GAMMA` |
| Learning rate | 2 × 10⁻⁴ | `LR` |
| Batch size | 128 | `BATCH` |
| Replay buffer capacity | 12,000 | `BUF_CAP` |
| Target network update | every 150 steps | `TGT_UPD` |
| ε start / ε end | 1.00 / 0.03 | `EPS_START`, `EPS_END` |
| ε decay | exponential over 10,000 eps | `EPS_DECAY` |
| Adam β₁ / β₂ | 0.9 / 0.999 | `B1`, `B2` |
| Reward weight — throughput | 0.36 | `W_THR` |
| Reward weight — fairness | 0.28 | `W_FAIR` |
| Reward weight — latency | 0.16 | `W_LAT` |
| Reward weight — BER | 0.12 | `W_BER` |
| Reward weight — PLR | 0.08 | `W_PLR` |
| Training slots (N_train) | 2,000 | `step1.m` |
| Test slots (N_test) | 500 | `step1.m` |
| Users (U) | 10 | `step1.m` |
| Resource blocks (num_RBs) | 50 | `step1.m` |
| RB bandwidth (delta_f) | 180 kHz | `step2.m` |
| SINR clip range | [1, 35] dB | `step1.m` |
| Noise floor | −100 dBm | `step1.m` |
| AR(1) macro correlation α | 0.25 | `sim5G_network()` |
| AR(1) channel correlation α_chan | 0.35 | `sim5G_network()` |

---

## Technical Notes

**Reproducibility:** Step 1 uses `rng(42)`, Step 2 uses `rng(0)`, Step 3 uses `rng(99)`, Step 5 uses `rng(77)` plus a per-U seed (`rng(42 + 13*U)`). Running the scripts with the same MATLAB version on the same platform will reproduce identical results.

**Data leakage prevention:** Z-score normalization statistics (`norm_params.mu`, `norm_params.sig`) are computed **exclusively** on training data in Step 1 and stored in `network_data.mat`. Steps 3 and 5 load and apply these statistics to test data without refitting — consistent with standard ML evaluation practice.

**DDQN vs DQN:** The key implementation difference is in the update target computation inside `step2.m`. Standard DQN computes `y = r + γ · max_a Q_target(s', a)`. DDQN decouples this: the online network selects `a* = argmax Q_online(s', a)`, then the target network evaluates `y = r + γ · Q_target(s', a*)`. This prevents the systematic overestimation that degrades standard DQN performance in stochastic environments.

**Baseline fairness:** Both RR and PF baselines are constrained to Action 2 (MEDIUM: 60% BW, 55% Power) — the same resource envelope. This ensures that DDQN's advantage is attributable to decision quality (adaptive action selection) rather than access to a larger total resource budget.

**PLR interpretation:** The Erlang-B PLR values (0.207–0.334) are physically expected under moderate-to-heavy traffic loading (UserDensity: 100–500 users). DDQN's 37.9% PLR reduction is achieved by adaptively selecting HIGH and FULL allocation actions under congested conditions, reducing the effective traffic intensity offered to the Erlang-B model.

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@project{kavediya2026ddqn5g,
  title     = {Intelligent Resource Allocation Framework for 5G Networks Using Deep Reinforcement Learning},
  author    = {Kavediya, Harsh and Warale, Shravani and Tej, Achintya},
  institution = {Bharati Vidyapeeth Deemed University, College of Engineering, Pune},
  year      = {2026},
  type      = {B.Tech Capstone Project},
  department = {Electronics and Telecommunication Engineering}
}
```

**Key references this project builds on:**

- V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, pp. 529–533, 2015.
- H. van Hasselt, A. Guez, and D. Silver, "Deep Reinforcement Learning with Double Q-learning," *AAAI*, pp. 2094–2100, 2016.
- 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz," Release 16, 2019.
- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.

---

## License

```
MIT License

Copyright (c) 2026 Harsh Kavediya, Shravani Warale, Achintya Tej
Bharati Vidyapeeth Deemed University, College of Engineering, Pune

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
