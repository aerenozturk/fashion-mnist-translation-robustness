# Spatial Translation Robustness of Neural Networks

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-orange?logo=tensorflow)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-green)
![Hardware](https://img.shields.io/badge/Hardware-CPU-lightgrey)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An experimental comparison of fully connected and convolutional
neural networks under spatial translation using Fashion-MNIST.

## Overview

This project investigates how a small change in object position
affects neural network classification performance.

Two neural network architectures are trained on the same dataset
and evaluated on both original and horizontally shifted test images.
The objective is to compare their robustness to spatial changes
without retraining or modifying their weights.

## Research Question

Does moving an object three pixels to the right change the
prediction of a neural network?

## Hypothesis

The convolutional neural network (CNN) is expected to lose less
classification accuracy than the fully connected neural network
(FCNN), because convolutional layers use shared filters to detect
local features at different spatial positions.

## Dataset

The experiment uses three classes from Fashion-MNIST:

| Original Label | Mapped Label | Class |
|---|---|---|
| 0 | 0 | T-shirt/top |
| 6 | 1 | Shirt |
| 9 | 2 | Ankle boot |

![Dataset examples](outputs/class_examples.png)

### Dataset Distribution

| Subset | Images |
|---|---:|
| Training | 14,400 |
| Validation | 3,600 |
| Testing | 3,000 |
| Total | 21,000 |

All images are grayscale with a resolution of 28 x 28 pixels.
Pixel values are normalized to the range [0, 1].

## Model Architectures

### Model A: Fully Connected Neural Network

    Input (28 x 28 x 1)
        |
    Flatten
        |
    Dense (16, ReLU)
        |
    Dense (3, Softmax)

Trainable parameters: **12,611**

### Model B: Convolutional Neural Network

    Input (28 x 28 x 1)
        |
    Conv2D (24 filters, 3 x 3, ReLU)
        |
    MaxPooling2D (2 x 2)
        |
    Flatten
        |
    Dense (3, Softmax)

Trainable parameters: **12,411**

The models have similar parameter counts to reduce the influence
of model capacity differences on the comparison.

## Experimental Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 10 |
| Early stopping patience | 2 |
| Early stopping metric | Validation loss |
| Restore best weights | True |
| Loss function | Sparse categorical crossentropy |
| Random seed | 42 |
| Training/validation split | 80/20, stratified |
| Data augmentation | None |
| Hardware | AMD Ryzen 7 170, CPU |

## Training Results

![Training and validation accuracy](outputs/training_accuracy.png)

| Metric | FCNN | CNN |
|---|---:|---:|
| Completed epochs | 6 | 8 |
| Best epoch | 4 | 6 |
| Best-epoch validation accuracy | 90.31% | 91.14% |
| Training time | 2.28 s | 8.01 s |

Training times are specific to the original execution environment.

## Spatial Translation Experiment

Each test image is shifted three pixels to the right.
The empty columns on the left are filled with zeros, while pixels
moving beyond the right boundary are discarded.

The same trained models and ground-truth labels are used for both
original and shifted test images.

![Spatial translation](outputs/shift_verification.png)

## Experimental Results

| Model | Original Accuracy | Shifted Accuracy | Accuracy Drop |
|---|---:|---:|---:|
| FCNN | 89.67% | 65.57% | 24.10 pp |
| CNN | **90.90%** | **68.63%** | **22.27 pp** |

![Accuracy comparison](outputs/accuracy_comparison.png)

The CNN achieved higher accuracy under both testing conditions
and experienced a smaller accuracy drop by 1.83 percentage points.

However, both models showed significant sensitivity to spatial
translation.

### Prediction Transition Analysis

| Transition | FCNN | CNN |
|---|---:|---:|
| Correct to correct | 1,860 | 1,972 |
| Correct to incorrect | 830 | 755 |
| Incorrect to correct | 107 | 87 |
| Incorrect to incorrect | 203 | 186 |
| Prediction change rate | 32.83% | 29.37% |

### Individual Prediction Examples

![Prediction examples](outputs/prediction_examples.png)

These examples demonstrate three different behaviors:

- The CNN remains correct while the FCNN fails.
- Both models remain correct after translation.
- Both models produce incorrect predictions after translation.

The individual examples provide information that cannot be
observed from aggregate accuracy alone.

## Key Findings

- CNN achieved higher accuracy on original and shifted images.
- CNN demonstrated slightly better translation robustness.
- Both models experienced substantial performance degradation.
- Convolution and max pooling do not guarantee complete
  translation invariance.
- Individual prediction analysis reveals different failure
  patterns between the two architectures.

## Limitations and Future Work

The experiment uses a single random seed, one translation
direction and one translation magnitude.

The translation operation can also remove image information
at the right boundary.

Future work may include:

- Multiple translation directions and magnitudes.
- Repeated experiments with different random seeds.
- Translation-based data augmentation.
- Global average pooling.
- Class-specific robustness analysis.

## Repository Structure

    fashion-mnist-translation-robustness/
    |-- ML_Project_2_Spatial_Robustness.ipynb
    |-- README.md
    |-- requirements.txt
    |-- .gitignore
    |-- outputs/
        |-- FCNN.keras
        |-- CNN.keras
        |-- FCNN_history.csv
        |-- CNN_history.csv
        |-- training_summary.csv
        |-- accuracy_results.csv
        |-- prediction_transitions.csv
        |-- prediction_examples.csv
        |-- class_examples.png
        |-- training_accuracy.png
        |-- shift_verification.png
        |-- accuracy_comparison.png
        |-- prediction_examples.png
        |-- conclusion.txt

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/aerenozturk/fashion-mnist-translation-robustness.git
cd fashion-mnist-translation-robustness
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch JupyterLab:

```bash
jupyter lab
```

Open `ML_Project_2_Spatial_Robustness.ipynb`.

The notebook includes the original executed outputs.
Fashion-MNIST is downloaded automatically through Keras.
A GPU is not required.

Results may vary slightly across hardware and software environments.

## References

- Xiao, H., Rasul, K., and Vollgraf, R. (2017).
  Fashion-MNIST: a Novel Image Dataset for Benchmarking
  Machine Learning Algorithms.
  [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
- [Fashion-MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)

## Author

**Ahmet Eren Ozturk**

AI & Robotics Engineer | MSc Artificial Intelligence and Robotics

Czestochowa University of Technology, Poland

- GitHub: [aerenozturk](https://github.com/aerenozturk)

## Academic Context

This project was developed as part of the Machine Learning course
in the MSc Artificial Intelligence and Robotics program (2026).

