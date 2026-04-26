# Gesture Recognition — Comparative Deep Learning Benchmark

A systematic benchmark of seven deep learning architectures for dynamic sign language gesture recognition from Microsoft Kinect 3D skeletal data. The project investigates which temporal modeling approaches best capture the structured spatial dynamics of 20-joint skeleton sequences — and where convolutional approaches fail entirely.

All code, data pipeline, model implementations, training infrastructure, and evaluation were built by Stefan Höglund as part of a five-person group project in Advanced Data Mining (D7043E) at Luleå University of Technology, 2025.

## Research Questions

- Which recurrent architectures best capture temporal dependencies in structured 3D skeleton sequences?
- Do convolutional approaches adequately model temporal dynamics in gesture data — or do they fail systematically?
- How do gating mechanisms (LSTM vs GRU vs BiLSTM) trade off accuracy, generalization, and training efficiency?
- Can a Transformer handle long-range dependencies in skeleton sequences competitively with recurrent models?

## Key Results

### Model performance (30 gesture classes, macro F1)

| Model | Train F1 | Val F1 | Test F1 | Notes |
|-------|---------|--------|---------|-------|
| **GRU** | 0.948 | **0.732** | **0.733** | Best overall — efficient gating, strong generalization |
| Transformer | 0.893 | 0.703 | 0.640 | Competitive — good long-range dependency handling |
| LSTM | 0.949 | 0.710 | 0.657 | Strong sequential modelling, some generalization gap |
| BiLSTM | 0.971 | 0.624 | 0.535 | Overfits — high training accuracy, poor test transfer |
| RNN | 0.851 | 0.583 | 0.471 | Baseline — poor long-term dependency handling |
| CNN-1D | 0.605 | 0.431 | 0.383 | Insufficient for temporal dynamics |
| CNN-BiLSTM | 0.443 | 0.386 | 0.363 | Hybrid underperforms — convolutional bottleneck |

**Key finding:** CNN-based models failed systematically regardless of hybrid design, confirming that convolutional feature extraction alone cannot capture the temporal dynamics of gesture sequences. GRU's efficient gating achieved the best generalization with the smallest train/test gap among the top performers.

### Dataset

- **1,800,000+ data points** — Microsoft Kinect 3D skeleton recordings
- **30 gesture classes** — sign language gestures (hello, love, wind, cloud, etc.)
- **10 participants** — uniform contribution (180,000 records each, eliminating participant bias)
- **20 body joints tracked** — x, y, z coordinates per joint per timestep
- **Feature representation** — mean and standard deviation of positions and cosine joint angles → 240-dimensional fixed-length vector per gesture
- **Class balance** — coefficient of variation 0.15, well below imbalance threshold

### Outlier analysis finding

Zero Y-coordinate outliers detected across all gesture classes — vertical hand movements remain within consistent bounds regardless of gesture type, reflecting ergonomic constraints of natural arm motion. Z-coordinate (depth) showed highest variability, with dynamic gestures like "cloud" and "wind" producing the most extreme values at gesture initiation and termination points.

## Architecture Configurations

### Recurrent models

| Parameter | LSTM | RNN | BiLSTM | GRU |
|-----------|------|-----|--------|-----|
| Input Dim | 60 | 60 | 60 | 60 |
| Hidden Units | 512 | 128 | 512 | 512 |
| Layers | 4 | 2 | 3 | 4 |
| Dropout | 0.4 | 0.4 | 0.4 | 0.4 |

### CNN and hybrid models

| Parameter | CNN-1D | CNN-BiLSTM | Transformer |
|-----------|--------|-----------|-------------|
| Input Dim | 60 | 60 | 60 |
| Channels/Units | [128, 128, 256] | Conv: [128,128], LSTM: 128 | d_model: 128 |
| Kernel Size | 5 | 5 | — |
| Dilations | [1, 2, 4] | — | — |
| Attention Heads | — | — | 4 |
| Feedforward Dim | — | — | 256 |
| Dropout | 0.3 | 0.3 | 0.1 |

## Data Pipeline

Raw Kinect recordings → 3D coordinate extraction (x, y, z per joint per timestep) → outlier analysis (IQR, Z-score, Modified Z-score) → normalization → feature engineering (mean + std of positions and cosine joint angles → 240-dim vector) → train/val/test split → model training with early stopping.

```python
# Feature representation
# 20 joints × 3 coordinates × (mean + std) = 120 position features
# 20 joints × cosine angles × (mean + std) = 120 angle features
# Total: 240 features per gesture sequence
```

## Setup

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

## Running Experiments

```bash
# Train all models
python train.py --model gru --epochs 30 --batch_size 32

# Evaluate and compare
python evaluate.py --results_dir results/

# Generate visualisations
python visualize.py --model gru --split test
```

## Repository Structure

```
.
├── data/
│   ├── raw/                    # Raw Kinect recordings
│   └── processed/              # Feature-engineered tensors
├── models/
│   ├── lstm.py                 # LSTM implementation
│   ├── rnn.py                  # Vanilla RNN
│   ├── bilstm.py               # Bidirectional LSTM
│   ├── gru.py                  # GRU (best performer)
│   ├── cnn1d.py                # 1D CNN
│   ├── cnn_bilstm.py           # CNN-BiLSTM hybrid
│   └── transformer.py          # Transformer encoder
├── train.py                    # Training loop with early stopping
├── evaluate.py                 # Evaluation and comparison
├── visualize.py                # Per-class F1, confusion matrices
└── data_pipeline.py            # Preprocessing and feature engineering
```

## Conclusions

GRU is the clear recommendation for this task — strong generalization (train/test F1 gap of only 0.215), efficient training, and balanced per-class performance. The Transformer is a competitive second choice for scenarios where long-range temporal dependencies matter.

The systematic failure of CNN-based architectures — including the hybrid CNN-BiLSTM — is the most practically useful finding. It suggests that local feature extraction cannot substitute for explicit temporal modelling in sequential structured data, regardless of how the convolutional output is processed downstream.

The absence of Y-coordinate outliers across all gesture classes is a secondary finding worth noting: vertical arm motion appears biomechanically constrained in a way that horizontal and depth motion is not, which has implications for feature selection in gesture systems.

*Developed as part of Advanced Data Mining (D7043E), Luleå University of Technology, 2025.*