# Fashion-MNIST CNN From Scratch (PyTorch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1KTm-5xGx2bsV8ufvaFK6m4D0yvMTSgv9)

A custom **Convolutional Neural Network (CNN)** built and trained **from scratch in PyTorch** (random weight initialization, no pretrained backbone) for 10-class apparel image classification on the **Fashion-MNIST** dataset.

---

## Results Summary

| Metric | Measured Value |
| :--- | :---: |
| **Held-Out Test Accuracy** | **92.23%** (9,223 / 10,000) |
| **Held-Out Test Loss** | **0.2073** |
| **Best Validation Accuracy** | **92.85%** |
| **Final Training Accuracy** | **92.82%** |
| **Trainable Parameters** | **437,226** |
| **Training Hardware** | NVIDIA Tesla T4 GPU (Google Colab) |
| **Training Time (8 Epochs)** | **66.7 seconds** |

---

## Model Architecture (`FashionCNN`)

A 3-block convolutional feature extractor with Batch Normalization, ReLU activations, spatial dropout, and adaptive average pooling, followed by a 2-layer MLP classification head:

- **Block 1**: `Conv2d(1 -> 32, 3×3) -> BatchNorm2d -> ReLU -> Conv2d(32 -> 32, 3×3) -> BatchNorm2d -> ReLU -> MaxPool2d(2) -> Dropout2d(0.15)`
- **Block 2**: `Conv2d(32 -> 64, 3×3) -> BatchNorm2d -> ReLU -> Conv2d(64 -> 64, 3×3) -> BatchNorm2d -> ReLU -> MaxPool2d(2) -> Dropout2d(0.20)`
- **Block 3**: `Conv2d(64 -> 128, 3×3) -> BatchNorm2d -> ReLU -> AdaptiveAvgPool2d(3×3)`
- **Classifier**: `Flatten -> Linear(1152 -> 256) -> ReLU -> Dropout(0.35) -> Linear(256 -> 10)`

### Training Configuration
- **Dataset Split**: 54,000 Train / 6,000 Validation / 10,000 Held-Out Test
- **Augmentation & Preprocessing**: Random horizontal flip (training only) + dataset mean/std normalization (`mean=0.2860, std=0.3530`)
- **Loss Function**: `CrossEntropyLoss`
- **Optimizer**: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`)
- **LR Scheduler**: `CosineAnnealingLR` over 8 epochs
- **Checkpointing**: Automatically saves the best-performing model weights based on validation accuracy (`model/fashion_mnist_cnn.pth`)

---

## Training Curves & Evaluation

### Training vs. Validation Loss & Accuracy
![Training Curves](results/training_curves.png)

### Test Confusion Matrix (92.23% Accuracy)
![Confusion Matrix](results/confusion_matrix.png)

### Per-Class Test Accuracy

| Class | Test Accuracy |
| :--- | :---: |
| Trouser | 98.70% |
| Bag | 98.70% |
| Sandal | 97.50% |
| Ankle boot | 96.50% |
| Sneaker | 96.20% |
| Dress | 92.70% |
| Coat | 90.60% |
| Pullover | 89.90% |
| T-shirt/top | 85.20% |
| Shirt | 76.30% |

### Sample Held-Out Test Predictions
![Sample Predictions](results/predictions.png)

---

## Repository Structure

```text
fashion-mnist-cnn-pytorch/
├── Fashion_MNIST_CNN_From_Scratch.ipynb   # Executed end-to-end training & evaluation notebook
├── README.md                              # Project documentation & results
├── requirements.txt                       # Python dependencies
└── results/
    ├── metrics.json                       # Measured training, validation & test metrics
    ├── training_curves.png                # Loss & accuracy curves across 8 epochs
    ├── confusion_matrix.png               # 10x10 held-out test confusion matrix
    └── predictions.png                    # Sample test predictions with confidence scores
```

## Quick Start

1. Click the **Open In Colab** badge above and select a GPU runtime (`Runtime -> Change runtime type -> GPU`), then click **Runtime -> Run all**.
2. Or run locally:
   ```bash
   pip install -r requirements.txt
   jupyter notebook Fashion_MNIST_CNN_From_Scratch.ipynb
   ```
