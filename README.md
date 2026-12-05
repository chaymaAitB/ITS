# Secure Cloud-Based Intelligent Traffic Management System for Traffic Signal Optimization
 
Reinforcement-learning traffic signal control (**Fixed Timing vs. Q-Learning vs. DQN**) on a synthetic 7-node network, trained in **CityFlow** with the network and flows adapted from **SUMO**, plus a reference **AWS IoT Core** cloud architecture for monitoring, alerting and security.

---

## Project presentation

[![Watch the Project Demonstration](YOUR-THUMBNAIL-URL)](https://github.com/user-attachments/assets/f146cfe8-cdbd-4eb6-af49-0d81916d9b4b)

---
 
## Contents
 
1. [Study case](#1-study-case)
2. [Repository structure](#2-repository-structure)
3. [Results](#3-results)
4. [Run it on your machine (Docker)](#4-run-it-on-your-machine-docker)
5. [Run the experiments](#5-run-the-experiments)
6. [SUMO simulation (reference environment)](#7-sumo-simulation-reference-environment)
7. [Hyperparameters](#8-hyperparameters)
8. [Cloud integration (AWS IoT Core)](#9-cloud-integration-aws-iot-core)
9. [Limitations and next steps](#10-limitations-and-next-steps)

---
 
## 1. Study case
 
Traffic congestion is one of the most acute smart-city problems. In Casablanca it is estimated to cost around \$300M per year, and the city ranks 8th most congested in Africa (2025). This project studies adaptive signal control at **Node 2**, the central intersection of a 7-node network.
 
![Network](figures/archroads.png)
 
Signalized movements at Node 2:
 
| Approach | Direction |
|----------|-----------|
| Node 1 → 2 | Eastbound (EB) / Westbound (WB) |
| Node 2 → 3 | Eastbound (EB) / Westbound (WB) |
| Node 2 → 5 | Southbound (SB) / Northbound (NB) |
| Node 2 → 7 | Southbound (SB) / Northbound (NB) |
 
- **Traffic:** three flows of 1800 vehicles each, default vehicle type.
- **Detectors:** lane-area detectors play the role of cameras (queue length, vehicle count, speed, occupancy).
- **Baseline signal plan:** 4 phases, 90 s cycle (42 s green + 3 s yellow per direction).
 
### Agent design (Q-Learning and DQN)
 
| Element | Definition |
|---|---|
| **State** | `(queue_EW, queue_NS, current_phase)` |
| **Actions** | `0` keep the phase · `1` switch the phase (subject to a minimum green time) |
| **Reward** | negative queue length (see the note in [Results](#3-results) about which reward each script uses) |
| **Policy** | ε-greedy |
 
![Agent workflow](figures/agent.png)
 
### Why two simulators?
 
| | SUMO | CityFlow |
|---|---|---|
| Speed | Slow | Fast |
| RL training | Harder (TraCI) | Easier (direct Python API) |
| Realism | Very high | Moderate |
| Used here for | Network design, detectors, reference demo | RL training |

---

## 2. Repository structure
 
```
ITS/
├── Dockerfile              # TensorFlow 2.10 (GPU) + SUMO + CityFlow
├── config.json             # CityFlow engine config (points to demo/)
├── run_FT.py               # Fixed-timing baseline
├── run_QL.py               # Tabular Q-Learning
├── run_DQN.py              # Deep Q-Network (TensorFlow/Keras)
├── Environment_SUMO/       # SUMO files: network, routes, detectors, .sumocfg
├── demo/                   # CityFlow equivalent: flow.json (+ roadnet.json, generated, see §4)
├── figures/                # Images used in this README
└── docs/                   # Slides (Traffic-Management-Deck.pdf)
```
 
---
 
## 3. Results
 
Single intersection, CityFlow, deliberately small training budgets (limited Colab/cloud resources).
 
> **Read the rewards carefully.** `run_FT.py` and `run_DQN.py` use `reward = -log(1 + queue_EW + queue_NS)`, while `run_QL.py` uses `reward = -(queue_EW + queue_NS)`. Cumulative rewards therefore live on different scales and are **not directly comparable** across scripts. Compare the **queue-length curves**, or switch all three scripts to the same reward function before drawing conclusions.
 
### 3.1 Fixed timing (baseline)
 
No adaptation: the signal follows the fixed 90 s plan.
 
- Steps: 16,000
- Running time: 19.14 s (0.32 min)
- Final cumulative reward: ≈ −34,000
- Queue length: mostly 20–60, peak ≈ 85 (around step 5,500), drops to ≈ 5–15 after step 7,500
 
![Fixed timing results](figures/FT_results.png)
 
### 3.2 Q-Learning
 
At each step the agent keeps or switches the phase of Node 2, using the state `(queue_EW, queue_NS, current_phase)`.
 
![Q-Learning agent workflow](figures/ql.png)
 
- Episodes: 50 × 16,000 steps = 800,000 decisions
- Training time: 8.17 min
- Parameters: α = 0.1, γ = 0.9, ε 0.3 → 0.05 (decay 0.995)
- Final cumulative reward: ≈ −320,000 (reward = −queue, see the note above)
- Queue length: baseline ≈ 25 with frequent spikes to 40–70, drops to ≈ 16 after step 7,500
 
![Q-Learning results](figures/QL_results.png)
 
### 3.3 Deep Q-Network (DQN)
 
The Q-table is replaced by a small neural network: two hidden layers of 24 neurons (ReLU), MSE loss, Adam (learning rate 0.001), experience replay and a target network.
 
![DQN](figures/dqn.png)
 
![DQN architecture](figures/dqn_arch.jpeg)
 
- Episodes: 3 × 12,000 steps = 36,000 steps
- Training time: 2,562.48 s (42.71 min)
- Final cumulative reward (best episode): ≈ −32,000
- Queue length: fluctuates between 10 and 60, peak ≈ 77 (around step 4,000), falls below 10 after step 8,000
 
![DQN results](figures/DQN_results.png)
 
Training budgets are far below the usual literature ranges (Q-Learning ≈ 1,000–20,000 episodes, DQN ≈ 5,000–50,000 episodes), so these results are a proof of concept rather than converged policies.

https://github.com/user-attachments/assets/14b0bd3d-3663-4b67-a9f0-150ef08a185e

---
## 4. Run it on your machine (Docker)
 
### 4.1 Build the environment from the Dockerfile
 
The [`Dockerfile`](Dockerfile) defines the whole environment (TensorFlow 2.10, SUMO, CityFlow). Build the image once from the repo root:
 
```bash
git clone https://github.com/chaymaAitB/ITS.git
cd ITS
docker build -t rl-cityflow-tf -f Dockerfile .
```
 
Then start a container with the project folder mounted at `/workspace` (drop `--gpus all` if you have no NVIDIA GPU):
 
```bash
docker run -it --gpus all -v "$(pwd)":/workspace -w /workspace --name rl_env rl-cityflow-tf
```
 
The image only contains the environment; your code is not copied into it. The mounted folder is what you run, so any edit on your machine is immediately visible in the container, and the plots and models the scripts write come back to your machine.
 
```bash
docker start -ai rl_env       # reopen the container later
docker exec -it rl_env bash   # open a second terminal in it
```
 
### 4.2 CityFlow simulation files (`demo/`)
 
The CityFlow version of the study area lives in `demo/`, and [`config.json`](config.json) tells CityFlow to use it:
 
| File | Role |
|---|---|
| `demo/demo.net.xml` | SUMO road network (source of the CityFlow road network) |
| `demo/roadnet.json` | CityFlow road network, **generated** from `demo.net.xml` (not committed) |
| `demo/flow.json` | CityFlow traffic flows: the same vehicles and routes for every run |
| `config.json` | Engine settings: `dir: "demo/"`, `seed: 0`, step interval 0.5 s |
 
Generate the road network once, inside the container, and create the output folders:
 
```bash
python3 /CityFlow/tools/converter/converter.py \
  --sumonet demo/demo.net.xml \
  --cityflownet demo/roadnet.json
 
mkdir -p plots models
```
 
Because `flow.json` and the seed are fixed, every run replays the same traffic, so results from different controllers are measured on the same simulation. To use another scenario, change `"dir"` in `config.json` to a folder containing its own `roadnet.json` and `flow.json`.
 
### 4.3 Run the three models
 
Each model is implemented in its own script and reads `config.json`. Run them from `/workspace`:
 
| Script | Model | Command | Outputs |
|---|---|---|---|
| [`run_FT.py`](run_FT.py) | Fixed-timing baseline (no learning) | `python3 run_FT.py` | `plots/FT_results.png` |
| [`run_QL.py`](run_QL.py) | Tabular Q-Learning | `python3 run_QL.py` | `plots/QL_results.png`, `plots/QL_episode_rewards.png` |
| [`run_DQN.py`](run_DQN.py) | Deep Q-Network (TensorFlow/Keras) | `python3 run_DQN.py` | `models/cityflow_dqn.keras`, `plots/episode_rewards.png`, `plots/best_episode.png` |
 
Typical running times: about 19 s (FT), 8 min (QL), 43 min (DQN). To train longer, increase `EPISODES` / `STEPS_PER_EPISODE` at the top of a script.

---
 
## 5. Run the experiments
 
Each script is self-contained and reads `config.json`. Run them from the repo root (`/workspace`):
 
| Mode | Command | What it does | Outputs |
|---|---|---|---|
| **Fixed timing** | `python3 run_FT.py` | 16,000 steps with the built-in fixed plan (baseline) | `plots/FT_results.png` |
| **Q-Learning** | `python3 run_QL.py` | 50 episodes × 16,000 steps, ε decays 0.3 → 0.05 | `plots/QL_results.png`, `plots/QL_episode_rewards.png` |
| **DQN** | `python3 run_DQN.py` | 3 episodes × 12,000 steps, replay buffer + target network | `models/cityflow_dqn.keras`, `plots/episode_rewards.png`, `plots/best_episode.png` |
 
Expected runtimes on the hardware used for the slides: ≈ 19 s (FT), ≈ 8 min (QL), ≈ 43 min (DQN). To train longer, increase `EPISODES` / `STEPS_PER_EPISODE` at the top of the script.
 
---
 
## 6. SUMO simulation (reference environment)
 
`Environment_SUMO/` holds the SUMO version of the study area: network (`demo.net.xml`), routes (`demo.rou.xml`), six lane-area detectors (`e2_0.xml` … `e2_5.xml`, declared in `demo.add.xml`), and `demo.sumocfg`.
 
Headless run (works in the container):
 
```bash
cd /workspace/Environment_SUMO
sumo -c demo.sumocfg
```
 
With the GUI (best run on a host that has SUMO installed, since containers have no display by default):
 
```bash
sumo-gui -c demo.sumocfg
```
 
> The SUMO files were generated with a recent SUMO release (1.26). The SUMO shipped in the Ubuntu-based base image may be older; if `sumo` complains about the network file version, install a newer SUMO on your host or via `pip install eclipse-sumo`.
 
---
 
## 7. Hyperparameters
 
| Parameter | Q-Learning | DQN |
|---|---|---|
| Learning rate (α) | 0.1 | 0.001 (Adam) |
| Discount (γ) | 0.9 | 0.9 |
| Exploration (ε) | 0.3 → 0.05, decay 0.995 | 0.1 → 0.05, decay 0.995 |
| Minimum green (steps) | 100 | 10 |
| Network | Q-table | 3 → 24 → 24 → 2, ReLU, MSE loss |
| Replay / target update | none | buffer 20,000, batch 64, target sync every 1,000 steps |
 
---
 
## 8. Cloud integration (AWS IoT Core)

![ITS HLD v4](<figures/ITS HLD v4.png>)

The figure describe a cloud architecture in which the simulated intersection ("Node2") publishes telemetry over MQTT to **AWS IoT Core**:
 
- **Real-time alerts:** Amazon SNS e-mail when the congestion index exceeds 0.8 (Low < 0.3 · Moderate 0.3–0.6 · High 0.6–0.8 · Critical > 0.8).
- **Near-real-time monitoring:** live dashboard hosted on Amazon S3, refreshed every 5 s.
- **Analytics:** Lambda → PostgreSQL → Metabase dashboard.
- **Security:** X.509 certificates with mutual TLS, per-node IoT policies and least-privilege IAM roles, AWS IoT Device Defender (Audit + Detect) with SNS alerts.
 
> This repository contains the simulation and RL code only; the AWS resources are documented in the slides and are not part of the Docker setup.
 
---
 
## 9. Limitations and next steps
 
- Single intersection and short training budgets; results are indicative, not converged.
- Reward functions differ between scripts (see §3).
- Planned directions: multi-intersection MARL, smart parking, an enhanced cloud stack (Kinesis, DynamoDB, IoT Greengrass), and incident management with emergency-vehicle priority.
