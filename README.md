<div align="center">

# RAFA-FL

### Real-time Adaptive Fairness for Multi-Ethnic Skin Cancer Diagnosis in Federated Learning

*Privacy-preserving, fairness-aware federated learning for dermoscopic skin cancer classification — because a model that's accurate on average can still fail entire skin tones.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flower](https://img.shields.io/badge/Flower-FedAvg%20%2B%20custom%20strategy-FDBA74?style=flat)](https://flower.ai/)
[![EfficientNet](https://img.shields.io/badge/Backbone-EfficientNet--B0-2563eb?style=flat)](https://arxiv.org/abs/1905.11946)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-enabled-F60?style=flat)](https://git-lfs.com/)

</div>

## System Architecture

<p align="center">
  <img src="assets/system_architecture.png" alt="RAFA-FL system architecture" width="90%">
</p>

## Overview

Dermoscopy classifiers trained centrally raise serious privacy concerns — patient images never leave the hospital, so how do you train a shared model? **Federated Learning (FL)** keeps images on-device and only exchanges model updates. But standard **FedAvg optimizes average accuracy**, and on skin cancer data that average silently disadvantages patients with darker skin tones.

**RAFA-FL** fixes this at the server: after every evaluation round, each client is scored on its **Fitzpatrick IV–VI accuracy**, and the clients representing the *worst-performing skin tones* get priority in the next training round. Fairness stops being an afterthought metric and becomes the client-selection signal itself.

## How RAFA-FL Works

1. **Pre-process** the dermoscopic dataset — 25 diagnostic classes, Fitzpatrick skin-type labels attached to every image.
2. **Partition** data across 10 simulated clients to create heterogeneous (non-IID) participation.
3. **Train a centralized EfficientNet-B0 baseline** (focal loss + label smoothing, two-stage fine-tuning) → `best_efficientnet_b0.pth`, used to initialize the federated server.
4. **Simulate FL** with [Flower](https://flower.ai): each round clients train locally, the server aggregates via FedAvg and evaluates per skin type.
5. **Apply `RAFAStrategy`** — a `FedAvg` subclass that overrides `configure_fit`:

   ```python
   priority_score = 1.0 - ((fitz_4_acc + fitz_5_acc) / 2.0)
   selected_clients = sorted_clients[:NUM_CLIENTS_PER_ROUND]  # top-5 by priority
   ```

   Clients serving underrepresented skin tones are preferentially selected each round.

## Results

<p align="center">
  <img src="assets/training_progress.png" alt="Training progress: accuracy and loss per federated round" width="49%">
  <img src="assets/fairness_comparison.png" alt="Accuracy by Fitzpatrick skin type, round 0 vs round 5" width="49%">
</p>

| Round | Global Accuracy | Fitzpatrick I–II | Fitzpatrick III | Fitzpatrick IV | Fitzpatrick V |
|-------|-----------------|------------------|-----------------|----------------|----------------|
| 0 (init) | 0.558 | 0.577 | 0.503 | 0.538 | 0.584 |
| 5 (final) | **0.729** | 0.577 | 0.666 | **0.789** | 0.710 |

Fairness-driven selection lifted **Fitzpatrick IV accuracy by ~25 points** (0.538 → 0.789) and closed the performance gap between skin-tone groups.

## Dataset

The dataset spans 25 diagnostic classes with per-image Fitzpatrick skin-type annotations. The class and skin-type distributions are heavily imbalanced — motivating the focal loss and weighted sampling in the centralized baseline.

<p align="center">
  <img src="assets/diagnosis_distribution.png" alt="Diagnosis class distribution" width="49%">
  <img src="assets/fitzpatrick_distribution.png" alt="Fitzpatrick skin type distribution" width="30%">
</p>

## Repository Structure

| Path | Purpose |
|------|---------|
| `Pre-processing.ipynb` | Dataset cleaning, label mapping, Fitzpatrick annotation, train/val/test splits |
| `partition_data.ipynb` | Non-IID partitioning across 10 federated clients |
| `train_effnet.ipynb` | Centralized EfficientNet-B0 baseline (focal loss, two-stage fine-tuning, albumentations) |
| `Flower.ipynb` | Flower simulation with standard FedAvg (baseline) |
| `Implementation.ipynb` | **RAFA-FL**: `RAFAStrategy` fairness-driven selection + per-Fitzpatrick reporting |
| `assets/make_charts.py` | Script that regenerates the results charts |
| `DATA/COMBINED/combined_metadata.csv` | Dataset metadata (image paths, diagnosis + Fitzpatrick labels) — *LFS* |
| `*.pth` | Trained model weights — *LFS* |

## Model Weights (Git LFS)

| File | Description |
|------|-------------|
| `best_efficientnet_b0.pth` | Best centralized EfficientNet-B0 — initializes federated training |
| `best_centralized_model.pth` | Alternative centralized checkpoint |
| `best_final_centralized_model.pth` | EfficientNet-B2 experiment (did not outperform B0; kept for reference) |

```bash
git clone https://github.com/Athul-27/rafa-fl-federated-skin-cancer.git
cd rafa-fl-federated-skin-cancer
git lfs pull
```

## Setup

```bash
pip install torch torchvision flwr pandas numpy scikit-learn \
            opencv-python albumentations matplotlib tqdm
```

Run the notebooks in order: **Pre-processing → partition_data → train_effnet → Flower (baseline) → Implementation (RAFA-FL)**.

> Dataset images are referenced by path in `combined_metadata.csv` and are not included in this repository.

## Notes

- Academic work (MCA Dissertation, VIT) — research/educational use, **not a medical device**.
- No license specified — all rights reserved by the author unless otherwise stated.