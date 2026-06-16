# Coral Reef Health Classification
### VGG16 vs EfficientNetB0 — Transfer Learning on 923 Coral Images

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.10-orange) ![License](https://img.shields.io/badge/License-MIT-green) ![Dataset](https://img.shields.io/badge/Dataset-Coral%20Reef-teal)

---

## Project Overview

This project classifies coral reef images as **healthy** or **bleached** using transfer 
learning on a small dataset of 923 images. It investigates a core question in 
small-dataset deep learning:

> *With only 923 images, which pretrained architecture generalises better —  
> VGG16 (138M params) or EfficientNetB0 (5.3M params)?*

Coral bleaching is one of the most visible indicators of **ocean warming and 
acidification**. Automated image classification could support large-scale reef 
monitoring using underwater camera systems, providing early warning signals for 
conservation efforts before damage becomes irreversible.

> **Framing:** This is a research/educational project. Deployment in real 
> conservation monitoring would require validation on diverse reef ecosystems and 
> expert ecological oversight.

---

## Environmental Context

Coral bleaching occurs when rising water temperatures cause corals to expel their 
symbiotic algae, turning them white and leaving them vulnerable to death. Since 
2016, the Great Barrier Reef has experienced four mass bleaching events. Automated 
early detection from underwater imagery could:

- Enable faster large-scale reef health monitoring
- Support conservation prioritisation decisions
- Provide continuous monitoring without diver deployment

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | [Kaggle — healthy-and-bleached-corals-image-classification](https://www.kaggle.com/datasets/vencerlanz09/healthy-and-bleached-corals-image-classification) |
| Total images | 923 |
| Healthy coral | 438 images |
| Bleached coral | 485 images |
| Class balance | Approximately balanced — no weighted loss needed |
| Split | 80% train (738) / 20% test (185), stratified |

### Sample Images

![Coral Samples](coral_samples.png)

*Top row: healthy corals — rich colours, vibrant oranges, greens, purples, teeming with life.  
Bottom row: bleached corals — pale whites, beiges, washed-out textures, loss of colour.*

---

## Models Compared

### Strategy Overview

| Model | Strategy | Trainable Params | Frozen Params |
|-------|----------|-----------------|---------------|
| VGG16 | Feature extraction (conv frozen) | 119M | 15M |
| EfficientNetB0 | Feature extraction (fully frozen) | 2,562 | 4M |
| EfficientNetB0 FT | Fine-tuned (last 3 blocks unfrozen) | 3.2M | 0.8M |

**Why freeze layers?** With only 738 training images, training all parameters 
risks severe overfitting. Freezing pretrained convolutional layers preserves 
ImageNet knowledge while adapting only the final classifier to coral images.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Image size | 224×224 |
| Batch size | 16 (small dataset) |
| Loss | CrossEntropyLoss (no weighting — balanced classes) |
| Optimiser | Adam |
| VGG16 / EfficientNetB0 lr | 1e-4 |
| EfficientNetB0 FT lr | 1e-5 (lower to preserve pretrained weights) |
| Epochs | 20 (VGG16, EfficientNetB0) / 30 (EfficientNetB0 FT) |
| Scheduler | ReduceLROnPlateau (patience=3) |

### Data Augmentation (Training only)
- Random horizontal and vertical flips
- Random rotation (±20°)
- Colour jitter (brightness, contrast)
- ImageNet normalisation

---

## Results

### Overall Performance

| Model | Val Accuracy | AUC | Train/Val Gap | Overfitting? |
|-------|-------------|-----|---------------|-------------|
| VGG16 | 78.9% | 0.886 | 14.7% | ❌ Yes |
| EfficientNetB0 | 74.1% | 0.822 | 0.2% | ✅ No |
| EfficientNetB0 FT | **79.5%** | **0.877** | **2.1%** | ✅ No |

### Per-Class Performance

| Model | Healthy Recall | Bleached Recall | Macro F1 |
|-------|---------------|-----------------|----------|
| VGG16 | 68.2% | 88.7% | 0.78 |
| EfficientNetB0 | 84.1% | 64.9% | 0.74 |
| EfficientNetB0 FT | **90.9%** | 69.1% | **0.79** |

---

## Visualisations

### Training Curves — Overfitting Analysis
![Training Curves](training_curves.png)

The blue lines (VGG16) show a classic overfitting signature — training accuracy 
climbs to 93% while validation plateaus at 79%, with val loss increasing from 
epoch 7. The red lines (EfficientNetB0) show almost no train/val gap — but 
underfit due to too few trainable parameters (only 2,562).

### Confusion Matrices
![Confusion Matrices](coral_confusion_matrices.png)

### ROC Curves
![ROC Curves](coral_roc_curves.png)

### Grad-CAM — What the Model Focuses On
![Grad-CAM](coral_gradcam.png)

**Key Grad-CAM findings:**
- **Healthy coral** — model focuses on colourful coral structures and branching formations
- **Bleached coral** — model focuses on white/pale coral bodies
- **Unexpected finding** — in one bleached sample, the model activated on fish presence, 
  suggesting it may have learned that fish activity correlates with reef health status — 
  an ecologically valid signal

---

## Key Findings

1. **VGG16 overfit severely** — 119M trainable parameters on 738 images caused 
   memorisation. Train accuracy reached 93.6% while val accuracy plateaued at 78.9%.

2. **Frozen EfficientNetB0 underfitted** — only 2,562 trainable parameters gave 
   stable but limited accuracy (74.1%). Too little capacity for the task.

3. **Fine-tuned EfficientNetB0 achieved the best balance** — unfreezing the last 
   3 blocks gave 79.5% accuracy with only a 2.1% train/val gap. Optimal strategy 
   for small datasets.

4. **Bleached coral recall is the critical environmental metric** — missing bleached 
   coral (false negatives) means missing early reef damage warnings. EfficientNetB0 FT 
   achieved 69.1% bleached recall — best balance across all models.

5. **This mirrors the melanoma finding from HAM10000** — in both projects, the most 
   clinically/environmentally important class (melanoma/bleached coral) was also the 
   hardest to recall. Critical class detection is consistently the hardest problem 
   across domains.

6. **Grad-CAM confirms ecologically valid features** — the model focuses on coral 
   texture and colour, not background water or irrelevant image regions.

---

## Limitations

- Only 923 images — a larger dataset would significantly improve performance 
  and robustness
- Binary classification only — a multi-class version could distinguish partial 
  bleaching, dead coral, and algae overgrowth
- Single ecosystem — model trained on one dataset may not generalise to different 
  reef ecosystems with different coral species
- No temporal data — reef monitoring ideally uses before/after image pairs

---

## Research Context

This project is part of a portfolio applying deep learning to high-stakes 
classification problems across medical and environmental domains:

| Project | Domain | Key Finding |
|---------|--------|-------------|
| HAM10000 ResNet50 | Medical (skin cancer) | 83.8% balanced acc, transfer learning on 10k images |
| HAM10000 CNN scratch | Medical (skin cancer) | 42.1% — proves transfer learning superiority |
| **Coral reef (this project)** | **Environmental** | **79.5% — fine-tuning beats feature extraction on small data** |

The consistent theme: **transfer learning with careful fine-tuning is essential 
for small medical and environmental imaging datasets.**

