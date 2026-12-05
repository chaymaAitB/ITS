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
6. [Jupyter: train in scripts, analyze in notebooks](#6-jupyter-train-in-scripts-analyze-in-notebooks)
7. [SUMO simulation (reference environment)](#7-sumo-simulation-reference-environment)
8. [Hyperparameters](#8-hyperparameters)
9. [Cloud integration (AWS IoT Core)](#9-cloud-integration-aws-iot-core)
10. [Limitations and next steps](#10-limitations-and-next-steps)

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
 
Single intersection, CityFlow, deliberately small training budgets (limited Colab/cloud resources):
 
| Strategy | Budget | Training time | Final cumulative reward* | Queue length |
|---|---|---|---|---|
| Fixed timing | 1 run × 16,000 steps | 19 s | ≈ −34,000 | mostly 20–60, peak ≈ 85 |
| Q-Learning | 50 episodes × 16,000 steps | 8.2 min | ≈ −320,000 | baseline ≈ 25, spikes to 40–70 |
| DQN (best episode) | 3 episodes × 12,000 steps | 42.7 min | ≈ −32,000 | 10–60, peak ≈ 77, below 10 after step 8,000 |
 
| Fixed timing | Q-Learning | DQN |
|:---:|:---:|:---:|
| ![FT](figures/FT_results.png) | ![QL](figures/QL_results.png) | ![DQN](figures/DQN_results.png) |
 
> **\*Read the reward column carefully.** `run_FT.py` and `run_DQN.py` use `reward = -log(1 + queue_EW + queue_NS)`, while `run_QL.py` uses `reward = -(queue_EW + queue_NS)`. Cumulative rewards therefore live on different scales and are **not directly comparable** across scripts. Compare the **queue-length curves** instead, or switch all three scripts to the same reward function before drawing conclusions.
 
Training budgets are far below the usual literature ranges (Q-Learning ≈ 1,000–20,000 episodes, DQN ≈ 5,000–50,000 episodes), so these results are a proof of concept rather than converged policies.
 
---
## 4. Run it on your machine (Docker)
 
### Requirements
 
- Docker
- *(Optional, for GPU)* an NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Without a GPU, simply drop `--gpus all` below; the scripts also run on CPU.
 
### Build the image
 
```bash
git clone https://github.com/chaymaAitB/ITS.git
cd ITS
docker build -t rl-cityflow-tf .
```
 
The image contains TensorFlow 2.10, SUMO (`SUMO_HOME=/usr/share/sumo`), and CityFlow (built from source at `/CityFlow`).
 
### Start a container with live code sync
 
Mounting the repo at `/workspace` lets you edit the code on your host (for example in VS Code) and run it inside the container:
 
```bash
docker run -it --gpus all \
  -v "$(pwd)":/workspace \
  --name rl_env \
  rl-cityflow-tf
```
 
Handy container commands:
 
```bash
docker start -ai rl_env      # restart a stopped container
docker exec -it rl_env bash  # open a second shell in a running container
```
 
### One-time setup inside the container
 
CityFlow needs a `roadnet.json`, which is not committed (it is generated from the SUMO network). Convert it once, and create the output folders the scripts write to:
 
```bash
cd /workspace
python3 /CityFlow/tools/converter/converter.py \
  --sumonet demo/demo.net.xml \
  --cityflownet demo/roadnet.json
 
mkdir -p plots models
```
 
`config.json` already points CityFlow to `demo/` (`roadnet.json` + `flow.json`).
 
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
 
## 6. Jupyter: train in scripts, analyze in notebooks
 
Run the training scripts as above, then explore the results interactively.
 
Start a container that exposes port 8888:
 
```bash
docker run -it --gpus all \
  -p 8888:8888 \
  -v "$(pwd)":/workspace \
  rl-cityflow-tf
```
 
Inside the container:
 
```bash
pip install notebook --no-cache-dir --timeout 1000
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```
 
Open the `http://127.0.0.1:8888/?token=...` URL printed in the terminal. Because `/workspace` is mounted, anything saved under `plots/` and `models/` is available to your notebooks.
 
---
 
## 7. SUMO simulation (reference environment)
 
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
 
## 8. Hyperparameters
 
| Parameter | Q-Learning | DQN |
|---|---|---|
| Learning rate (α) | 0.1 | 0.001 (Adam) |
| Discount (γ) | 0.9 | 0.9 |
| Exploration (ε) | 0.3 → 0.05, decay 0.995 | 0.1 → 0.05, decay 0.995 |
| Minimum green (steps) | 100 | 10 |
| Network | Q-table | 3 → 24 → 24 → 2, ReLU, MSE loss |
| Replay / target update | none | buffer 20,000, batch 64, target sync every 1,000 steps |
 
---
 
## 9. Cloud integration (AWS IoT Core)
 
The slides describe a cloud architecture in which the simulated intersection ("Node2") publishes telemetry over MQTT to **AWS IoT Core**:
 
- **Real-time alerts:** Amazon SNS e-mail when the congestion index exceeds 0.8 (Low < 0.3 · Moderate 0.3–0.6 · High 0.6–0.8 · Critical > 0.8).
- **Near-real-time monitoring:** live dashboard hosted on Amazon S3, refreshed every 5 s.
- **Analytics:** Lambda → PostgreSQL → Metabase dashboard.
- **Security:** X.509 certificates with mutual TLS, per-node IoT policies and least-privilege IAM roles, AWS IoT Device Defender (Audit + Detect) with SNS alerts.
 
> This repository contains the simulation and RL code only; the AWS resources are documented in the slides and are not part of the Docker setup.
 
---
 
## 10. Limitations and next steps
 
- Single intersection and short training budgets; results are indicative, not converged.
- Reward functions differ between scripts (see §3).
- Planned directions: multi-intersection MARL, smart parking, an enhanced cloud stack (Kinesis, DynamoDB, IoT Greengrass), and incident management with emergency-vehicle priority.
---

# 1. Study Case: Node 2 Traffic Control

![Description](figures/archroads.png)

This project implements and compares **DQN**, **QL (Q-Learning)**, and **Fixed Timing (FT)** for traffic signal control at **Node 2** in a synthetic traffic network.

### Network & Flow Configuration

The traffic network consists of **6 nodes** with the following signalized movements at **Node 2**:

| Movement | Direction |
|----------|-----------|
| Node 1→2 | Westbound (WB) |
| Node 1→2 | Eastbound (EB) |
| Node 2→5 | Southbound (SB) |
| Node 2→5 | Northbound (NB) |
| Node 2→3 | Westbound (WB) |
| Node 2→3 | Eastbound (EB) |

### Training Environment

- **Simulator**: CityFlow
- **Training Logic**: SUMO-compatible flow configuration
- **Objective**: Minimize queue length and maximize cumulative reward

> Training was conducted using CityFlow as the microscopic traffic simulator, with network and flow definitions adapted from SUMO test cases.

## 2. Fixing Timing
 ![Description](figures/FT_results.png)

- Steps: 16,000
- Training time: 19.14 sec (0.32 min)
- Episode reward: **-32,953.57**

Fixed policy, no adaptation → low reward, high queue length.

---
## 3. Q-learning
### Agent Workflow

- **State** → Detected vehicles + current traffic light phase  
- **Action** → Switch traffic light  
- **Reward** → Maximize cumulative reward  
- **Goal** → Learn optimal policy via AI algorithm (DQN / QL)
  
![Description](figures/agent.png)

![Description](figures/ql.png)

## QL Performance

![Description](figures/QL_results.png)

 === TRAINING SUMMARY QL ===

- Episodes: 50
- Steps per episode: 16,000
- Total interaction steps: 800,000
- Training time: 8.17 min

Cumulative reward reaches -15,000 to -20,000. Queue length fluctuates between 30–50.


## 3. DQN
### DQN Neural Network Architecture

![Description](figures/dqn.png)

- **Input Layer** → North-South queue length, East-West queue length, Signal phase
- **Hidden Layers** → 2 hidden layers
- **Activation** → ReLU (Rectified Linear Unit)
- **Loss Function** → MSE (Mean Squared Error)
- **Optimizer** → Adam (learning_rate = 0.001)
- **Output Layer** → Action (switch traffic light)

> **Note**: Simple 3-input architecture processes traffic state and outputs optimal signal switching decisions.

![Description](figures/dqn_arch.jpeg)

###  DQN Performance
![Description](figures/DQN_results.png)

- Episodes: 3
- Steps per episode: 12,000
- Total steps: 36,000
- Training time: 2,562.48 sec (42.71 min)

Learns effective policy with cumulative reward stabilizing around -5,000 to -10,000 after convergence. Queue length kept mostly below 20.

