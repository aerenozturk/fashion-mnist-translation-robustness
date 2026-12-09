# Spatial Translation Robustness of Neural Networks

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-orange?logo=tensorflow)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-green)
![Hardware](https://img.shields.io/badge/Hardware-CPU-lightgrey)

A reproducible, CPU-based study of how spatial translation affects fully connected
and convolutional neural networks, and how translation augmentation and
Global Average Pooling (GAP) affect their robustness. Eight experiments are
organized into three executed Jupyter notebooks.

## Research questions

1. Does a three-pixel right shift change classification accuracy?
2. How do translation magnitude, direction and clothing class affect robustness?
3. Can training with translated images reduce the accuracy loss?
4. Do augmentation gains remain consistent across five random seeds?
5. Can Global Average Pooling improve robustness without augmentation?

## Key results

- The original CNN lost 22.27 percentage points (pp), compared with 24.10 pp for the FCNN, after a three-pixel right shift. The paired bootstrap interval for the difference was [0.40, 3.27] pp, conditional on those trained models.
- Across five seeds, matched translation augmentation increased right-shift accuracy by **17.72 ± 4.78 pp (FCNN)** and **20.15 ± 3.70 pp (CNN)**, with small mean clean-accuracy costs of 0.35 and 0.21 pp.
- The augmented CNN achieved the highest mean shifted accuracy (82.12%) across 24 translation conditions.
- CNN-GAP reduced trainable parameters from 12,411 to 315 (97.46% reduction). Its control version lost only 0.05 pp on average after a three-pixel right shift, but its clean accuracy was lower (79.89%).
- All 12 reported seed-42 accuracy metrics from E6 were reproduced exactly in E7.
- The original CNN advantage for the three-pixel shift did not hold on average in the new matched controls; robustness depends on the training protocol, seed and test condition.

![Multi-seed accuracy comparison](outputs_advanced/multiseed_accuracy_comparison.png)

## Experiment map

| Experiment | Focus | Notebook |
|---|---|---|
| E1 | Original three-pixel right shift | [Original](ML_Project_2_Spatial_Robustness.ipynb) |
| E2 | Shift magnitude | [Extended](ML_Project_2_Extended_Experiments.ipynb) |
| E3 | Shift direction | Extended |
| E4 | Class recall and confusion matrices | Extended |
| E5 | Paired bootstrap | Extended |
| E6 | Matched translation augmentation | Extended |
| E7 | Five-seed replication | [Advanced](ML_Project_2_Advanced_Experiments.ipynb) |
| E8 | Global Average Pooling | Advanced |

## Dataset and preprocessing

Fashion-MNIST grayscale images (28 × 28 pixels) are normalized to [0, 1].
Three classes are retained and remapped:

| Original label | Mapped label | Class |
|---:|---:|---|
| 0 | 0 | T-shirt/top |
| 6 | 1 | Shirt |
| 9 | 2 | Ankle boot |

![Class examples](outputs/class_examples.png)

| Subset | Images |
|---|---:|
| Training | 14,400 |
| Validation | 3,600 |
| Official test | 3,000 |
| Total | 21,000 |

All architectures use the same stratified 80/20 training-validation split.
The official test set is not used for training or validation.

## Model architectures

| Architecture | Layers after input (28 × 28 × 1) | Trainable parameters |
|---|---|---:|
| FCNN | Flatten → Dense(16, ReLU) → Dense(3, softmax) | 12,611 |
| CNN | Conv2D(24, 3 × 3, ReLU, valid) → MaxPooling2D(2 × 2) → Flatten → Dense(3, softmax) | 12,411 |
| CNN-GAP (E8) | Conv2D(24, 3 × 3, ReLU, valid) → MaxPooling2D(2 × 2) → GlobalAveragePooling2D → Dense(3, softmax) | 315 |

The FCNN and CNN have similar parameter counts, reducing one source of
model-capacity differences. CNN-GAP is a deliberately smaller architecture;
its comparison is not parameter-matched. Parameter counts do not guarantee
equivalent computational cost or learning capacity.

| Training setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 10 |
| Early stopping | Validation loss, patience 2 |
| Restore best weights | True |
| Loss | Sparse categorical crossentropy |
| Random seeds | 42 (E1–E6); 42, 123, 2026, 3407, 7777 (E7–E8) |
| Split seed | 42 |
| Environment | TensorFlow 2.22.0, CPU |

## E1. Original assignment

The original hypothesis was that the CNN would lose less accuracy because shared
convolutional filters detect local features at different positions and pooling can
reduce sensitivity to small movements.

The test images are translated three pixels to the right using zero fill on the
left and clipping at the right boundary. The models and labels are unchanged.

![Shift verification](outputs/shift_verification.png)

| Model | Epochs | Best epoch (validation loss) | Best-epoch validation accuracy | Training time |
|---|---:|---:|---:|---:|
| FCNN | 6 | 4 | 90.31% | 2.28 s |
| CNN | 8 | 6 | 91.14% | 8.01 s |

![Training curves](outputs/training_accuracy.png)

| Model | Original accuracy | Right +3 px accuracy | Accuracy drop |
|---|---:|---:|---:|
| FCNN | 89.67% | 65.57% | 24.10 pp |
| CNN | 90.90% | 68.63% | 22.27 pp |

![Original comparison](outputs/accuracy_comparison.png)

| Prediction transition | FCNN | CNN |
|---|---:|---:|
| Correct to correct | 1,860 | 1,972 |
| Correct to incorrect | 830 | 755 |
| Incorrect to correct | 107 | 87 |
| Incorrect to incorrect | 203 | 186 |
| Prediction change rate | 32.83% | 29.37% |

![Individual predictions](outputs/prediction_examples.png)

The three examples show a CNN-only success after translation, a shared success,
and a shared failure with different incorrect predictions.

## E2–E3. Translation magnitude and direction

The saved original models are evaluated at zero shift and at 1–6 pixels in
each of four directions. This gives 25 conditions per model, or 24 nonzero
conditions plus one clean condition. No retraining is performed.

![Translation sensitivity](outputs_extended/translation_sensitivity.png)

Mean accuracy across the six nonzero magnitudes in each direction:

| Direction | FCNN | CNN |
|---|---:|---:|
| Right | 58.74% | 62.11% |
| Left | 57.79% | 67.27% |
| Up | 70.92% | 71.39% |
| Down | 85.33% | 85.00% |
| All 24 shifted conditions | 68.20% | 71.44% |

Both models were most robust to downward shifts. The CNN does not outperform
the FCNN under every condition.

## E4. Class-specific robustness

Recall is calculated separately for each true class.

| Class | FCNN clean | FCNN right +3 px | CNN clean | CNN right +3 px |
|---|---:|---:|---:|---:|
| T-shirt/top | 89.7% | 75.0% | 91.5% | 67.5% |
| Shirt | 79.4% | 21.8% | 81.4% | 38.5% |
| Ankle boot | 99.9% | 99.9% | 99.8% | 99.9% |

![Confusion matrices](outputs_extended/confusion_matrices.png)

![Class recall drops](outputs_extended/class_recall_drop.png)

Shirt recall decreases by 57.6 pp (FCNN) and 42.9 pp (CNN). After the shift,
232 shirts are incorrectly predicted as ankle boots by the FCNN and 105 by
the CNN. Ankle boot recall remains almost unchanged.

## E5. Paired bootstrap

The difference in accuracy drops is defined as FCNN drop minus CNN drop.
The test-image indices are resampled within each true class, preserving pairing
between clean/shifted predictions and both models.

| Statistic | Result |
|---|---:|
| Bootstrap replicates | 5,000 |
| Observed difference | 1.83 pp |
| 95% percentile interval | [0.40, 3.27] pp |

![Paired bootstrap](outputs_extended/paired_bootstrap.png)

The interval excludes zero, supporting the CNN's advantage for the original
three-pixel right-shift condition. It is conditional on the trained weights and
does not measure training-seed variability.

## E6. Matched translation augmentation experiment

Four fresh models are trained: a control and augmented version for each
architecture. Within each architecture, both start from identical weights,
use the same fixed data permutation and receive 28,800 examples per epoch.

- Control: two copies of the original training set.
- Augmented: one original copy and one randomly translated copy per image.
- Integer horizontal and vertical offsets are sampled independently from
  -3 to +3 pixels (including zero), with zero filling and boundary clipping.
- Augmented images are generated once and fixed during training.
- Both conditions use the same clean validation set and training settings.
  All four models completed ten epochs.

![Augmentation examples](outputs_extended/augmentation_examples.png)

| Architecture | Training | Clean accuracy | Right +3 px accuracy | Drop | Mean shifted accuracy |
|---|---|---:|---:|---:|---:|
| FCNN | Control | 89.87% | 60.77% | 29.10 pp | 65.18% |
| FCNN | Augmented | 89.57% | 86.13% | 3.43 pp | 81.48% |
| CNN | Control | 91.70% | 62.97% | 28.73 pp | 71.94% |
| CNN | Augmented | 91.17% | 87.70% | 3.47 pp | 82.19% |

| Architecture | Clean change | Right +3 px gain | Mean shifted gain |
|---|---:|---:|---:|
| FCNN | -0.30 pp | +25.37 pp | +16.30 pp |
| CNN | -0.53 pp | +24.73 pp | +10.24 pp |

![Augmentation sensitivity](outputs_extended/augmentation_sensitivity.png)

The augmented FCNN approaches the augmented CNN in mean shifted accuracy.
The augmentation effect is much larger than the original difference between
architectures. The CNN control has the highest clean accuracy, while the
augmented CNN has the highest right-shifted and mean shifted accuracies.

## E7–E8. Multi-seed robustness and Global Average Pooling

The advanced experiment trains 30 models: three architectures, two training
conditions and five seeds (`42, 123, 2026, 3407, 7777`). The train-validation
split is fixed at seed 42. For each seed, all architectures use the same
augmentation offsets and sample permutation. Within each architecture,
the control and augmented models start from identical weights and receive
28,800 examples per epoch in the same fixed order. The clean validation set
and early stopping rule are unchanged; actual epoch counts can differ.

Each trained model is evaluated on 3,000 test images under 25 conditions
(clean plus four directions at 1–6 pixels), giving 750 model-condition
evaluations and 2,250,000 image predictions. The 24 nonzero conditions are
averaged with equal weight. Worst shifted accuracy is the minimum over
those 24 conditions for each model, averaged over seeds.

### Multi-seed results

All entries are mean ± sample standard deviation over five seeds. Accuracies
are percentages; drops are percentage points (pp).

| Architecture | Training | Clean accuracy (%) | Right +3 px (%) | Drop (pp) | Mean shifted (%) | Worst shifted (%) |
|---|---|---:|---:|---:|---:|---:|
| FCNN | Control | 90.01 ± 0.43 | 68.61 ± 4.74 | 21.40 ± 4.72 | 68.55 ± 2.00 | 34.47 ± 4.27 |
| FCNN | Augmented | 89.66 ± 0.16 | 86.33 ± 0.39 | 3.33 ± 0.52 | 79.91 ± 0.99 | 54.67 ± 5.42 |
| CNN | Control | 90.97 ± 0.47 | 67.17 ± 3.70 | 23.80 ± 4.11 | 72.66 ± 0.66 | 37.99 ± 1.72 |
| CNN | Augmented | 90.76 ± 0.37 | 87.31 ± 0.73 | 3.45 ± 0.87 | 82.12 ± 0.60 | 56.48 ± 4.37 |
| CNN-GAP | Control | 79.89 ± 0.49 | 79.84 ± 0.76 | 0.05 ± 0.86 | 74.87 ± 0.18 | 58.56 ± 3.85 |
| CNN-GAP | Augmented | 78.94 ± 0.76 | 80.34 ± 0.56 | -1.40 ± 0.59 | 76.68 ± 0.72 | 62.99 ± 2.07 |

![Multi-seed translation sensitivity](outputs_advanced/multiseed_translation_sensitivity.png)

The original CNN advantage for the three-pixel right shift is not universal.
In the matched multi-seed controls, the FCNN loses 21.40 pp on average,
while the CNN loses 23.80 pp. However, the CNN has higher mean accuracy
across all 24 shifted conditions (72.66% versus 68.55%). The E1 and E7
training protocols differ, so this reversal cannot be attributed solely
to seed variability.

### Paired augmentation gains (E7)

Augmented minus control, matched within architecture and seed.
Values are mean ± sample standard deviation in percentage points.

| Architecture | Clean change | Right +3 px gain | Mean shifted gain | Right +3 px improved |
|---|---:|---:|---:|---:|
| FCNN | -0.35 ± 0.44 | +17.72 ± 4.78 | +11.36 ± 2.98 | 5/5 seeds |
| CNN | -0.21 ± 0.22 | +20.15 ± 3.70 | +9.46 ± 0.68 | 5/5 seeds |
| CNN-GAP | -0.95 ± 0.70 | +0.50 ± 0.53 | +1.81 ± 0.68 | 4/5 seeds |

![Paired augmentation gains](outputs_advanced/paired_augmentation_gains.png)

Mean shifted accuracy improves in all five seeds for all three architectures.
For seed 42, the clean, right-shifted and mean shifted accuracies of the
four FCNN/CNN runs exactly match the previous E6 values (12 metrics).
This is a numerical reproducibility check, not an independent replication
on a new dataset.

### Global Average Pooling (E8)

Replacing Flatten with GAP reduces the CNN parameter count by 97.46%.
Without augmentation, CNN-GAP achieves 79.89% clean accuracy and 79.84%
right-shift accuracy, a mean drop of just 0.05 pp. Relative to the standard
CNN control, GAP improves right-shift accuracy by 12.67 pp and mean shifted
accuracy by 2.21 pp, but reduces clean accuracy by 11.08 pp.

With augmentation, CNN-GAP achieves the best mean worst-condition accuracy
(62.99%), whereas the augmented standard CNN achieves the highest mean
shifted accuracy (82.12%) and right-shift accuracy (87.31%). A negative
right-shift drop for augmented CNN-GAP means its shifted accuracy exceeds
its clean accuracy on average, not that it is invariant to all translations.

The comparison demonstrates an accuracy–robustness–parameter-count trade-off,
rather than proving that GAP alone causes the improvement independently of
model capacity. Inference latency and deployment performance were not measured.

### Results and reproducibility files

- [Individual model results](outputs_advanced/individual_results.csv)
- [Complete translation grid](outputs_advanced/translation_grid.csv)
- [Multi-seed summary](outputs_advanced/multiseed_summary_formatted.csv)
- [Paired augmentation gains](outputs_advanced/paired_augmentation_gains.csv)
- [Paired GAP comparison](outputs_advanced/gap_paired_differences.csv)
- [Seed-42 replication check](outputs_advanced/seed42_replication_check.csv)
- [Experiment configuration](outputs_advanced/experiment_config.json)

## Conclusion and limitations

Translation robustness depends on both architecture and training data.
Translation augmentation provides consistent improvements for FCNN and CNN
across the five tested seeds, with small average clean-accuracy costs.
CNN-GAP provides strong robustness with far fewer parameters, but sacrifices
clean accuracy. The augmented standard CNN offers the highest mean shifted
accuracy in this study, while augmented CNN-GAP has the highest mean
worst-condition accuracy.

The study uses three classes, three small architectures, a fixed data split
and five seeds in the advanced experiment. The original bootstrap quantifies
test-image uncertainty conditional on fixed trained weights; the multi-seed
standard deviations describe training-run variability, not confidence
intervals. The same test images are reused across conditions and exploratory
experiments, so the results are not independent holdout validation. Boundary
clipping can remove image information. GAP is not parameter-matched, and
its training may not have converged within the ten-epoch budget. Model size
does not directly measure inference speed.

Future work includes parameter-matched GAP comparisons, longer validation-led
training, boundary-loss analysis and evaluation on independent data.

## Repository structure

```text
.
├── ML_Project_2_Spatial_Robustness.ipynb  # Original executed assignment
├── ML_Project_2_Extended_Experiments.ipynb # Executed E2–E6 notebook
├── ML_Project_2_Advanced_Experiments.ipynb # Executed E7–E8 notebook
├── outputs/                              # Original models, CSVs and PNGs
├── outputs_extended/                     # Extended models, CSVs, PNGs and PDFs
├── outputs_advanced/                     # 30 models, histories, CSVs and figures
├── requirements.txt
├── .gitignore
└── README.md
```

The extended notebook loads `outputs/FCNN.keras`, `outputs/CNN.keras` and
`outputs/accuracy_results.csv` to verify the baseline. Its outputs are stored
separately so the original experiment is preserved. The advanced notebook
trains fresh models and stores them in `outputs_advanced/models/` with their
training histories in `outputs_advanced/histories/`.

## Reproduce the experiments

```bash
git clone https://github.com/aerenozturk/fashion-mnist-translation-robustness.git
cd fashion-mnist-translation-robustness
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Open the original notebook first, then the extended notebook, and finally
the advanced notebook. The notebooks
include executed outputs, and the saved models allow the baseline to be reused.
Fashion-MNIST is downloaded automatically through Keras. A GPU is not required.
The advanced execution used Python 3.12.3, TensorFlow 2.22.0, NumPy 2.3.5,
pandas 2.3.3 and scikit-learn 1.8.0 on CPU. See the saved configuration for
experiment settings. Running the notebooks again can overwrite generated outputs in their respective
folders. Results and training times may vary across environments.

## References

- Xiao, H., Rasul, K., and Vollgraf, R. (2017).
  *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.*
  [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
- [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)

## Author

**Ahmet Eren Ozturk**  
AI & Robotics Engineer | MSc Artificial Intelligence and Robotics  
Czestochowa University of Technology, Poland

[GitHub: aerenozturk](https://github.com/aerenozturk)

Developed as part of the Machine Learning course (2026) and extended into
an exploratory robustness study.
