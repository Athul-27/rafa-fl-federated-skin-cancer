<a id="rafa-fl"></a>

<div align="center">

<img src="assets/hero.svg" alt="RAFA-FL animated federated-learning project banner" width="100%">

<br>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flower FL](https://img.shields.io/badge/Flower-FedAvg_%2B_RAFFA-FDBA74?style=flat-square)](https://flower.ai/)
[![EfficientNet-B0](https://img.shields.io/badge/Backbone-EfficientNet--B0-2563EB?style=flat-square&logo=pytorch&logoColor=white)](https://arxiv.org/abs/1905.11946)
[![Git LFS](https://img.shields.io/badge/Git_LFS-enabled-F63233?style=flat-square&logo=git&logoColor=white)](https://git-lfs.com/)

<br>

[![Overview](https://img.shields.io/badge/Overview-0E7490?style=for-the-badge)](#overview)
[![Method](https://img.shields.io/badge/Method-6D28D9?style=for-the-badge)](#how-rafafll-works)
[![Results](https://img.shields.io/badge/Results-16A34A?style=for-the-badge)](#results)
[![Dataset](https://img.shields.io/badge/Dataset-9A3412?style=for-the-badge)](#dataset)
[![Setup](https://img.shields.io/badge/Setup-334155?style=for-the-badge)](#setup)

</div>

<img src="assets/metrics.svg" alt="RAFA-FL at a glance: 25 diagnostic classes, 10 federated clients, 5 clients per round, 72.9% final accuracy, and a 25.1 point Fitzpatrick IV gain" width="100%">

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## Overview

Dermoscopy classifiers trained centrally raise serious privacy concerns: patient images normally must remain within hospital systems. **Federated Learning (FL)** addresses this by keeping images on client devices and exchanging model updates instead.

Standard **FedAvg optimizes average accuracy**. On skin-cancer data, that average can silently disadvantage patients with darker skin tones. **RAFA-FL corrects this at the server**: after every evaluation round, it scores clients on **Fitzpatrick IV–VI accuracy** and gives priority in the next training round to clients representing the worst-performing skin-tone groups.

> **Core idea:** Fairness stops being an afterthought metric and becomes the client-selection signal itself.

<img src="assets/features.svg" alt="Project features: privacy by design, fairness by default, and a research-ready federated-learning workflow" width="100%">

### System Architecture

<div align="center">
  <img src="assets/system_architecture.png" alt="RAFA-FL system architecture" width="92%">
  <p><i>Figure 1 — Privacy-preserving, fairness-aware federated learning architecture.</i></p>
</div>

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## How RAFA-FL Works

### The pipeline

| Stage | What happens |
|:---:|---|
| **1. Pre-process** | Clean the dermoscopic dataset, map diagnostic labels, attach Fitzpatrick skin-type annotations, and prepare the 25-class classification task. |
| **2. Partition** | Distribute the data across **10 simulated clients**, creating heterogeneous, non-IID participation. |
| **3. Initialize** | Train a centralized **EfficientNet-B0** baseline with focal loss, label smoothing, and two-stage fine-tuning; use `best_efficientnet_b0.pth` to initialize the server. |
| **4. Federated training** | Run [Flower](https://flower.ai): clients train locally, FedAvg aggregates updates, and the server evaluates accuracy by Fitzpatrick skin type. |
| **5. Fairness-aware selection** | Apply `RAFAStrategy` to prioritize clients serving the skin tones with the weakest evaluation accuracy. |

### The fairness signal

`RAFAStrategy` subclasses Flower's `FedAvg` and overrides `configure_fit`:

```python
priority_score = 1.0 - ((fitz_4_acc + fitz_5_acc) / 2.0)
selected_clients = sorted_clients[:NUM_CLIENTS_PER_ROUND]  # top-5 by priority
```

Clients with lower priority scores have weaker accuracy on Fitzpatrick IV–V images and are therefore selected first. The five highest-priority clients participate in the next round, directing training capacity toward the groups the global model has not served well.

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## Results

<img src="assets/fairness_lift.svg" alt="Global accuracy improved from 55.8% to 72.9%, and Fitzpatrick IV accuracy improved from 53.8% to 78.9%" width="100%">

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/training_progress.png" alt="Training progress: accuracy and loss per federated round" width="100%">
      <p align="center"><i>Figure 2 — Accuracy and loss across federated rounds.</i></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/fairness_comparison.png" alt="Accuracy by Fitzpatrick skin type, round 0 versus round 5" width="100%">
      <p align="center"><i>Figure 3 — Per-skin-type accuracy, round 0 versus round 5.</i></p>
    </td>
  </tr>
</table>

| Round | Global Accuracy | Fitzpatrick I–II | Fitzpatrick III | Fitzpatrick IV | Fitzpatrick V |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0 — initialization** | 0.558 | 0.577 | 0.503 | 0.538 | 0.584 |
| **5 — final** | **0.729** | 0.577 | 0.666 | **0.789** | 0.710 |

**Key takeaways**

- Global accuracy increased by **17.1 percentage points**.
- Fitzpatrick III accuracy increased by **16.3 percentage points**.
- Fitzpatrick IV accuracy increased by **25.1 percentage points**, while Fitzpatrick I–II accuracy remained at 0.577 in the reported rounds.

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## Dataset

The dataset spans **25 diagnostic classes** with per-image Fitzpatrick skin-type annotations. Both class and skin-type distributions are heavily imbalanced, motivating the focal loss and weighted sampling used in the centralized baseline.

<div align="center">
  <br>
  <img src="assets/diagnosis_distribution.png" alt="Diagnosis class distribution" width="58%">
  <p><i>Figure 4 — Diagnosis-class distribution.</i></p>
  <img src="assets/fitzpatrick_distribution.png" alt="Fitzpatrick skin type distribution" width="40%">
  <p><i>Figure 5 — Fitzpatrick skin-type distribution.</i></p>
</div>

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## Setup

### 1. Clone and fetch the model weights

The repository uses **Git LFS** for metadata and trained checkpoints:

```bash
git clone https://github.com/Athul-27/rafa-fl-federated-skin-cancer.git
cd rafa-fl-federated-skin-cancer
git lfs pull
```

### 2. Install dependencies

```bash
pip install torch torchvision flwr pandas numpy scikit-learn \
            opencv-python albumentations matplotlib tqdm
```

### 3. Run the notebooks

Run the notebooks in this order:

```text
Pre-processing.ipynb
        ↓
partition_data.ipynb
        ↓
train_effnet.ipynb
        ↓
Flower.ipynb  →  Baseline FedAvg
        ↓
Implementation.ipynb  →  RAFA-FL
```

> **Dataset note:** Dataset images are referenced by path in `DATA/COMBINED/combined_metadata.csv` and are not included in this repository.

<div align="center">
  <img src="assets/divider.svg" alt="" width="72%">
</div>

## Repository Structure

| Path | Purpose |
|---|---|
| `Pre-processing.ipynb` | Dataset cleaning, label mapping, Fitzpatrick annotation, and train/validation/test splits |
| `partition_data.ipynb` | Non-IID partitioning across 10 federated clients |
| `train_effnet.ipynb` | Centralized EfficientNet-B0 baseline: focal loss, two-stage fine-tuning, and albumentations |
| `Flower.ipynb` | Flower simulation with standard FedAvg as the baseline |
| `Implementation.ipynb` | **RAFA-FL:** `RAFAStrategy`, fairness-driven selection, and per-Fitzpatrick reporting |
| `assets/system_architecture.svg` | Editable source for the styled system architecture diagram |
| `assets/make_charts.py` | Regenerates the results charts |
| `DATA/COMBINED/combined_metadata.csv` | Image paths, diagnosis labels, and Fitzpatrick labels; stored with Git LFS |
| `*.pth` | Trained model checkpoints; stored with Git LFS |

<details>
<summary><b>Model weights and experiments</b></summary>

<br>

| File | Description |
|---|---|
| `best_efficientnet_b0.pth` | Best centralized EfficientNet-B0 checkpoint; initializes federated training |
| `best_centralized_model.pth` | Alternative centralized checkpoint |
| `best_final_centralized_model.pth` | EfficientNet-B2 experiment kept for reference; it did not outperform B0 |

</details>

## Notes

> [!IMPORTANT]
> **Research and educational use only.** This academic MCA Dissertation project at VIT is **not a medical device** and is not intended for clinical diagnosis.

> [!NOTE]
> **License:** No license is specified. All rights are reserved by the author unless otherwise stated.

<div align="center">
  <br>
  <img src="assets/divider.svg" alt="" width="72%">
  <p><b>RAFA-FL — making federated skin-cancer classification fairer by design.</b></p>
  <a href="#rafa-fl">Back to top</a>
</div>
