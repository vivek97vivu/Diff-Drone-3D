# Diff-Drone-3D: Differentiable 3D Quadrotor Physics & Vision Simulation

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)](#)
[![PyTorch3D](https://img.shields.io/badge/PyTorch3D-0.7.8-green?logo=facebook&logoColor=white)](#)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%20%2F%2012.1-green?logo=nvidia&logoColor=white)](#)
[![License](https://img.shields.io/badge/License-GPL%203.0-orange?logo=gnu&logoColor=white)](#)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20CUDA-76B900?logo=nvidia&logoColor=white)](#)

---

![Diff-Drone-3D Hero](./assets/hero_banner.png)

> **Gradient descent instead of reinforcement learning.** A quadrotor drone learns vision-guided 3D obstacle avoidance from a single front-facing depth camera — the entire simulation pipeline (rendering, physics, and control) is end-to-end differentiable, learning directly from task objectives with zero human demonstrations.

---

## 🎬 Demonstrations & Visualizations

### End-to-End Flight Navigation

![Flight Demonstration](./assets/demo_combined.gif)

*Autonomous vision-guided navigation across three flight scenarios (RGB + Depth view). Left to right: gradient-clipped policy threading tight corridors, baseline policy avoiding scattered obstacles, and CMA-ES decay policy navigating dense clusters.*

### Multi-Agent Swarm Simulation

![Multi-Agent Swarm Visualization](./assets/multi_agent_viz.png)

*Multi-agent quadrotor fleet navigating procedurally generated 3D environments with dynamic obstacles, real-time depth FOV vision frustums, and color-coded trajectory planning.*

---

## 📊 Key Evaluation Benchmark

| Metric | Value | Description |
|--------|-------|-------------|
| **SR (Strict Success Rate)** | **83.13%** | Reached target without any collision |
| **RR (Arrival Rate)** | **93.75%** | Reached target destination |
| **CFR (Collision-Free Rate)** | **88.13%** | Entire trajectory maintained zero obstacle contact |
| **Avg Speed** | **1.09 m/s** | Average flight velocity across successful episodes |

*Evaluated across 5 random seeds using `exp21_grad_clip_goal` model.*

---

## 📋 Table of Contents

- [Overview & Core Concept](#overview--core-concept)
- [Quick Start](#quick-start)
- [System Architecture](#system-architecture)
  - [Differentiable Pipeline Flow](#differentiable-pipeline-flow)
  - [System Module Hierarchy](#system-module-hierarchy)
- [Key Features & Innovations](#key-features--innovations)
- [Experiments & Benchmark](#experiments--benchmark)
- [Installation](#installation)
- [Usage Guide](#usage-guide)
  - [Training Policies](#training-policies)
  - [Evaluation & Rendering](#evaluation--rendering)
- [Project Structure](#project-structure)
- [Citation & References](#citation--references)
- [License](#license)

---

## 💡 Overview & Core Concept

**Diff-Drone-3D** enables training deep neural networks to fly quadrotors through obstacle-cluttered 3D environments using front-facing depth vision or simulated 3D LiDAR.

* **Why Differentiable Physics?** Traditional drone navigation relies heavily on reinforcement learning (RL) requiring millions of trial-and-error samples. By expressing rendering, rigid-body physics, and collision metrics as continuous PyTorch operations, analytical gradients flow directly from terminal loss signals back to the neural policy network.
* **Sample Efficiency:** Achieves high success rates within a few thousand training steps — orders of magnitude faster than conventional RL algorithms.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/vivek97vivu/Diff-Drone-3D.git
cd Diff-Drone-3D

# 2. Install requirements
pip install -r requirements.txt

# 3. Run visual evaluation demo
python visualize_eval.py \
    --model_type bigger \
    --num_episodes 4 \
    --random_scene \
    --output_dir ./viz_results/demo \
    --gpu 0
```

---

## 🏗️ System Architecture

### Differentiable Pipeline Flow

```mermaid
graph LR
    Scene["Random Scene<br/>Generator"] -->|"OBJ meshes"| Render["PyTorch3D<br/>MeshRasterizer"]
    Render -->|"Depth 48x64"| Policy["Policy Network<br/>CNN + GRU"]
    Odometry["Odometry State<br/>v, R, margin"] --> Policy
    Policy -->|"thrust cmd"| Physics["Differentiable<br/>Dynamics (Verlet)"]
    Physics -->|"trajectory"| Loss["Task Loss<br/>speed + collision + smooth"]
    Loss -.->|"gradient backprop<br/>through entire pipeline"| Policy
```

### System Module Hierarchy

```mermaid
graph TB
    subgraph Core ["Core Pipeline"]
        train["train.py<br/>DroneTrainer"]
        model["model.py<br/>10 architectures + 4 CMA-ES controllers"]
        env["drone_env.py<br/>DroneSimulator"]
        render["drone_renderer.py<br/>PyTorch3D wrapper"]
        dynamics["drone_dynamics.py<br/>Verlet + GDecay"]
        loss["loss.py<br/>12 composite loss terms"]
    end

    subgraph Extensions ["System Extensions"]
        scene["scene_generator.py<br/>Mesh-based procedural scenes"]
        lidar["lidar_sensor.py<br/>LiDAR point cloud sensor"]
        monitor["training_monitor.py<br/>CSV + TensorBoard logging"]
        viz["visualize_eval.py<br/>3D Trajectory & Video Renderer"]
    end

    train --> model
    train --> env
    train --> loss
    env --> render
    env --> dynamics
    env --> scene
    env --> lidar
```

---

## ⚡ Key Features & Innovations

| Component | Standard Baselines | Diff-Drone-3D |
|-----------|--------------------|---------------|
| **Rendering Backend** | CPU / Non-differentiable Raycasting | Pure PyTorch3D MeshRasterizer |
| **Architectures** | Single CNN-RNN | 10 Policy Architectures (Base, Adaptive, High-Res, Attention, Multi-Scale, Residual, Lightweight, LiDAR, Fusion) |
| **Sensors** | Depth map only | Depth, LiDAR Point Cloud, Depth+LiDAR Fusion |
| **Optimization** | Manual tuning | Hybrid Gradient + CMA-ES Meta-Controllers |
| **Obstacles** | Static primitives | Procedural 3D Mesh Clusters + Dynamic Moving Obstacles |
| **Multi-Drone** | Single Drone | Group-based multi-agent interaction |

---

## 🔬 Experiments & Benchmark

Evaluated across 22 experimental configurations with 5 random seeds:

| Experiment | SR (%) | RR (%) | CFR (%) | Avg Speed (m/s) |
|-----------|--------|--------|---------|-----------------|
| **exp21_grad_clip_goal (Ours)** | **83.13** | **93.75** | 88.13 | 1.09 |
| **exp01_baseline_mse** | 74.38 | 83.75 | 88.12 | 1.11 |
| **exp05_cmaes_guide** | 75.00 | **99.38** | 75.00 | 1.08 |
| **exp04_cmaes_decay** | 75.00 | 88.13 | 84.38 | 1.33 |
| **exp09_sensor_fusion** | 75.00 | 80.63 | 88.75 | 1.27 |
| **exp10_model_attention** | 72.50 | 83.13 | 85.63 | 1.29 |

*SR = Strict Success Rate (zero collisions), RR = Arrival Rate, CFR = Collision-Free Rate.*

---

## 💻 Installation

```bash
# 1. Create a Conda environment
conda create -n diffdrone python=3.10 -y
conda activate diffdrone

# 2. Install PyTorch with CUDA support
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118

# 3. Install project dependencies
pip install -r requirements.txt
```

---

## 🎮 Usage Guide

### Training Policies

```bash
# Single-agent policy training
python train.py @configs/single_agent.args --save_dir ./checkpoints/exp_single --gpu 0

# Multi-agent training (with dynamic obstacles)
python train.py @configs/multi_agent.args --save_dir ./checkpoints/exp_multi --gpu 0

# CMA-ES meta-controller optimization
python train.py @configs/single_agent-CMA-ES.args --save_dir ./checkpoints/exp_cmaes --gpu 0
```

### Evaluation & Rendering

```bash
# Generate 3D trajectory plots and video renders
python visualize_eval.py \
    --checkpoint ./checkpoints/exp_single/best_ar.pth \
    --model_type bigger \
    --num_episodes 8 \
    --random_scene \
    --output_dir ./viz_results/exp_single_eval \
    --gpu 0
```

---

## 📁 Project Structure

```
.
├── train.py                  # Main training CLI entry point
├── visualize_eval.py         # Evaluation & visualization CLI entry point
├── src/                      # Core Package Library
│   ├── drone_env.py          # Differentiable quadrotor environment
│   ├── drone_dynamics.py     # Verlet dynamics + GDecay gradient stabilization
│   ├── drone_renderer.py     # PyTorch3D MeshRasterizer wrapper
│   ├── drone_renderer_dynamic.py # Dynamic obstacle rendering pipeline
│   ├── scene_generator.py    # Procedural mesh scene composer
│   ├── lidar_sensor.py       # Differentiable 3D LiDAR sensor simulation
│   ├── model.py              # 10 Policy architectures & 4 CMA-ES controllers
│   ├── loss.py               # 12-term composite loss formulation
│   ├── navigation_utils.py   # Policy inference adapter
│   └── training_monitor.py   # CSV & TensorBoard logging
├── configs/                  # Training configuration files (.args)
├── assets/                   # README graphics & animated GIFs
├── data/                     # 3D Mesh assets (.obj, .mtl)
├── scripts/                  # Batch evaluation & analysis scripts
├── notebooks/                # Jupyter notebook demonstrations
└── viz_results/              # Rendered visualization outputs (videos, plots)
```

---

## 📜 Citation & References

```bibtex
@article{zhang2025learning,
  title   = {Learning vision-based agile flight via differentiable physics},
  author  = {Zhang, Yuang and Hu, Yu and Song, Yunlong and Zou, Danping and Lin, Weiyao},
  journal = {Nature Machine Intelligence},
  year    = {2025},
  publisher = {Nature Publishing Group}
}
```

---

## 📄 License

This project is licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html).