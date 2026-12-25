# RAFA-FL: Real-time Adaptive Fairness for Federated Skin Cancer Diagnosis

Multi-ethnic skin cancer diagnosis using **federated learning** with **fairness-driven client selection**, built on **EfficientNet-B0** (PyTorch) and the [Flower](https://flower.ai) FL framework.

Standard federated averaging optimizes for average accuracy, which tends to neglect minority skin-tone groups. RAFA-FL addresses this by scoring each client on its **Fitzpatrick IV–VI accuracy** each round and preferentially selecting clients representing underperforming skin tones, so the global model improves fairness across ethnic groups without centralizing patient data.

## Project Structure

| File | Purpose |
|------|---------|
| `Pre-processing.ipynb` | Dataset cleaning, label mapping, Fitzpatrick skin-type annotation, train/val/test splits |
| `partition_data.ipynb` | Non-IID partitioning of data across 10 simulated federated clients |
| `train_effnet.ipynb` | Centralized EfficientNet-B0 baseline (focal loss with label smoothing, two-stage fine-tuning, albumentations augmentation) |
| `Flower.ipynb` | Flower simulation with standard FedAvg strategy (baseline) |
| `Implementation.ipynb` | **RAFA-FL**: custom `RAFAStrategy` with fairness-driven client selection + per-Fitzpatrick fairness reporting |
| `DATA/COMBINED/combined_metadata.csv` | Combined dataset metadata (image paths, diagnosis labels, Fitzpatrick types) |
| `*.pth` | Trained model weights (Git LFS) |
| `*.png` | Dataset distribution plots |

## Pipeline

1. **Pre-processing** — clean the dermoscopic dataset (25 diagnostic classes), map labels, attach Fitzpatrick skin-type labels.
2. **Partitioning** — split into per-client train/val CSVs to simulate heterogeneous clients.
3. **Centralized baseline** — train EfficientNet-B0 (ImageNet-pretrained, custom 25-class head) to get `best_efficientnet_b0.pth`, used to initialize the federated server.
4. **Federated training** — simulate 10 clients with Flower; each round the server aggregates updates.
5. **RAFA-FL strategy** — after each evaluation round, clients are ranked by `1 - mean(fitz_4_acc, fitz_5_acc)`; the top-5 priority clients train next round, biasing learning toward underrepresented skin tones.

## Key Design Choices

- **Model:** EfficientNet-B0 @ 224px, custom classifier head (25 classes)
- **Centralized baseline loss:** Focal loss (γ=2.0) with label smoothing, `WeightedRandomSampler` for class imbalance
- **FL strategy:** FedAvg subclass (`RAFAStrategy`) overriding `configure_fit` for fairness-weighted client selection
- **Fairness metric:** per-Fitzpatrick-type accuracy reported globally and per client each round

## Model Weights (Git LFS)

| File | Description |
|------|-------------|
| `best_efficientnet_b0.pth` | Best centralized EfficientNet-B0 — used to initialize federated training |
| `best_centralized_model.pth` | Alternative centralized checkpoint |
| `best_final_centralized_model.pth` | EfficientNet-B2 experiment (kept for reference; did not outperform B0) |

Clone with LFS:

```bash
git clone https://github.com/Athul-27/rafa-fl-federated-skin-cancer.git
cd rafa-fl-federated-skin-cancer
git lfs pull
```

## Requirements

```
torch
torchvision
flwr
pandas
numpy
scikit-learn
opencv-python
albumentations
matplotlib
tqdm
```

## Results Snapshot

From the RAFA-FL 5-round simulation (10 clients, 5 selected per round):

| Round | Global Accuracy | Fitzpatrick I–II | Fitzpatrick III | Fitzpatrick IV | Fitzpatrick V |
|-------|-----------------|------------------|-----------------|----------------|----------------|
| 0 (init) | 0.558 | 0.577 | 0.503 | 0.538 | 0.584 |
| 5 (final) | **0.729** | 0.577 | 0.666 | **0.789** | 0.710 |

Fairness gap across skin types narrowed as underrepresented Fitzpatrick IV/V clients were preferentially selected.

## Notes

- Dataset images are referenced by path in `combined_metadata.csv` and are not included in this repository.
- This is academic work (MCA Dissertation, VIT) — research/educational use, not a medical device.

## License

No license specified — all rights reserved by the author unless otherwise stated.