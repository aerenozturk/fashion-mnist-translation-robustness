# Spatial Translation Robustness in Neural Networks

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-orange?logo=tensorflow)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-green)
![Hardware](https://img.shields.io/badge/Hardware-CPU-lightgrey)

A reproducible, CPU-based study of how spatial translation affects fully connected
and convolutional neural networks, and how architecture, translation augmentation,
Global Average Pooling (GAP), and training duration affect robustness. Ten
experiments are organized into four executed Jupyter notebooks.

**Study status:** All E1–E10 experiments completed. The original course assignment
is preserved separately from the exploratory extensions.

## Research questions

1. Does a three-pixel right shift change classification accuracy?
2. How do translation magnitude, direction and clothing class affect robustness?
3. Can training with translated images reduce the accuracy loss?
4. Do augmentation gains remain consistent across five random seeds?
5. Can Global Average Pooling improve robustness without augmentation?
6. Can a larger GAP-based CNN improve the accuracy–robustness trade-off at a similar parameter budget?
7. Does increasing the maximum training duration from 10 to 40 epochs improve robustness?

## Key results

- In E1, a three-pixel right shift reduced FCNN accuracy by 24.10 pp and CNN accuracy by 22.27 pp. The 95% paired bootstrap interval for the difference was [0.40, 3.27] pp, conditional on the original trained models.
- Across five seeds in E7, matched translation augmentation increased right-shift accuracy by **17.72 ± 4.78 pp (FCNN)** and **20.15 ± 3.69 pp (CNN)**, with small mean clean-accuracy costs of 0.35 and 0.21 pp.
- CNN-GAP uses only **315 parameters**, 97.46% fewer than CNN. Longer training improved its clean and mean shifted accuracies but did not uniformly improve worst-condition accuracy.
- In E9–E10, augmented CNN-GAP+ achieved **84.89 ± 3.12% mean shifted accuracy** and **75.05 ± 7.47% mean worst-condition accuracy**, the highest means among the multi-seed configurations tested.
- Augmented CNN achieved the highest multi-seed clean accuracy (91.11 ± 0.46%, extended budget) and right-shift accuracy (87.31 ± 0.73%, short budget).
- CNN-GAP+ has only 1.22% more parameters than CNN. With augmentation and extended training, its mean worst-condition accuracy improved by 16.59 pp relative to CNN, at a clean-accuracy cost of 3.30 pp. The robustness advantage occurred in four of five seeds.
- All 12 reported E6 accuracy metrics were reproduced in E7; all 120 E7–E8 metrics checked in E9–E10 matched within numerical tolerance.

![Final accuracy comparison](outputs_final/final_accuracy_comparison.png)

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
| E9 | Similar-parameter architecture comparison | [Last experiments](ML_Project_2_Last_Experiments.ipynb) |
| E10 | Extended training (10 vs. 40 epoch budgets) | Last experiments |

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
| CNN-GAP+ (E9) | Conv2D(24, 3 × 3, ReLU, valid) → MaxPooling2D(2 × 2) → Conv2D(56, 3 × 3, ReLU, valid) → GlobalAveragePooling2D → Dense(3, softmax) | 12,563 |

The FCNN and CNN have similar parameter counts, reducing one source of
model-capacity differences. CNN-GAP is a deliberately smaller architecture;
its comparison is not parameter-matched. CNN-GAP+ has 152 more parameters
than CNN (+1.22%), but introduces an extra convolution and changes the
receptive field. It is an alternative architecture, not an isolated pooling
ablation. Parameter counts do not guarantee equivalent computational cost or
learning capacity.

| Training setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 10 (E1–E8); 10 and 40 budgets (E9–E10) |
| Early stopping | Validation loss, patience 2 |
| Restore best weights | True |
| Loss | Sparse categorical crossentropy |
| Random seeds | 42 (E1–E6); 42, 123, 2026, 3407, 7777 (E7–E10) |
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
| CNN | -0.21 ± 0.22 | +20.15 ± 3.69 | +9.47 ± 0.68 | 5/5 seeds |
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

Among E7–E8 configurations, with augmentation, CNN-GAP achieves the best mean worst-condition accuracy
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

## E9–E10. Similar-parameter architecture comparison and extended training

The final notebook trains CNN, CNN-GAP and CNN-GAP+ under control and augmented
conditions, using the same five seeds, data split, fixed sample ordering,
augmentation strategy and validation-loss early stopping as E7–E8. Each run
uses a maximum of 40 epochs and patience 2. Two checkpoints are selected from
the same training trajectory: the best validation-loss checkpoint within the
first 10 epochs (Short), and the best checkpoint from the entire run (Extended).
Early stopping can make both checkpoints identical. The test set is never used
for checkpoint selection.

This produces 30 training runs, 60 evaluated checkpoints, 1,500 model-condition
evaluations and 4,500,000 image predictions. The 60 checkpoint files are saved
for inference, not for resuming optimizer state. Per-run CSV files allow completed
runs to be skipped when restarting the notebook.

### Final multi-seed results

All values are mean ± sample standard deviation over five seeds. The mean shifted
accuracy averages all 24 nonzero translation conditions equally. Worst shifted
accuracy is the minimum over those conditions for each seed, then averaged across
seeds; it is not the minimum over all seeds and conditions. Accuracy drop is clean
minus right-shift accuracy, so a negative value means higher shifted accuracy.

| Architecture | Training | Budget | Clean (%) | Right +3 px (%) | Drop (pp) | Mean shifted (%) | Worst shifted (%) |
|---|---|---|---:|---:|---:|---:|---:|
| CNN | Control | Short | 90.97 ± 0.47 | 67.17 ± 3.70 | 23.80 ± 4.11 | 72.66 ± 0.66 | 37.99 ± 1.72 |
| CNN | Control | Extended | 90.99 ± 0.49 | 67.37 ± 4.32 | 23.62 ± 4.72 | 72.70 ± 0.82 | 38.49 ± 2.21 |
| CNN | Augmented | Short | 90.76 ± 0.37 | 87.31 ± 0.73 | 3.45 ± 0.87 | 82.12 ± 0.60 | 56.48 ± 4.37 |
| CNN | Augmented | Extended | 91.11 ± 0.46 | 87.27 ± 0.73 | 3.83 ± 0.94 | 82.42 ± 0.75 | 58.46 ± 4.79 |
| CNN-GAP | Control | Short | 79.89 ± 0.49 | 79.84 ± 0.76 | 0.05 ± 0.86 | 74.87 ± 0.18 | 58.56 ± 3.85 |
| CNN-GAP | Control | Extended | 83.21 ± 0.38 | 81.73 ± 0.71 | 1.49 ± 0.72 | 78.24 ± 0.54 | 57.21 ± 3.28 |
| CNN-GAP | Augmented | Short | 78.94 ± 0.76 | 80.34 ± 0.56 | -1.40 ± 0.59 | 76.68 ± 0.72 | 62.99 ± 2.07 |
| CNN-GAP | Augmented | Extended | 82.67 ± 0.30 | 82.86 ± 0.36 | -0.19 ± 0.30 | 80.13 ± 0.52 | 69.22 ± 2.96 |
| CNN-GAP+ | Control | Short | 86.32 ± 0.21 | 59.79 ± 5.36 | 26.53 ± 5.43 | 72.27 ± 0.99 | 36.37 ± 1.56 |
| CNN-GAP+ | Control | Extended | 88.90 ± 0.40 | 58.93 ± 4.97 | 29.97 ± 5.00 | 74.77 ± 0.56 | 36.51 ± 1.34 |
| CNN-GAP+ | Augmented | Short | 86.52 ± 0.79 | 85.65 ± 0.98 | 0.87 ± 0.59 | 82.68 ± 1.95 | 71.20 ± 4.97 |
| CNN-GAP+ | Augmented | Extended | 87.81 ± 1.46 | 86.67 ± 1.44 | 1.13 ± 0.34 | 84.89 ± 3.12 | 75.05 ± 7.47 |

![Final translation sensitivity](outputs_final/final_translation_sensitivity.png)

### E9. Similar-parameter CNN-GAP+

CNN-GAP+ uses 12,563 parameters, compared with 12,411 for CNN and 315 for
CNN-GAP. In the augmented, extended-budget setting, the paired differences
(CNN-GAP+ minus CNN) are:

| Metric | Mean ± SD difference (pp) |
|---|---:|
| Clean accuracy | -3.30 ± 1.73 |
| Right +3 px accuracy | -0.60 ± 1.77 |
| Mean shifted accuracy | +2.47 ± 3.78 |
| Worst shifted accuracy | +16.59 ± 11.32 |
| Mean prediction change rate | -6.84 ± 2.78 |

CNN-GAP+ improves both mean shifted and worst shifted accuracy in four of five
seeds relative to CNN; seed 7777 is the exception. Without augmentation,
CNN-GAP+ loses 29.97 pp after a three-pixel right shift under the extended
budget. This shows that an extra convolution and GAP do not automatically
provide translation invariance. Compared with the smaller augmented CNN-GAP,
the extended CNN-GAP+ improves clean accuracy by 5.13 pp and mean shifted
accuracy by 4.75 pp. These are architecture-level comparisons, not evidence
that GAP alone or parameter count alone explains the effects.

![Accuracy–robustness trade-off](outputs_final/accuracy_robustness_tradeoff.png)

### E10. Extended training

Paired mean gains (Extended minus Short), in percentage points:

| Architecture | Training | Clean gain | Mean shifted gain | Worst shifted gain |
|---|---|---:|---:|---:|
| CNN | Control | +0.03 | +0.04 | +0.50 |
| CNN | Augmented | +0.35 | +0.30 | +1.98 |
| CNN-GAP | Control | +3.33 | +3.36 | -1.35 |
| CNN-GAP | Augmented | +3.73 | +3.45 | +6.23 |
| CNN-GAP+ | Control | +2.58 | +2.49 | +0.14 |
| CNN-GAP+ | Augmented | +1.29 | +2.20 | +3.85 |

All ten CNN-GAP runs reached epoch 40 and selected epoch 40 by validation
loss. Both clean and mean shifted accuracy improved in all five seeds for
both CNN-GAP conditions, but worst-condition accuracy decreased on average
for its control condition. The standard CNN benefited less from the larger
training budget. Nine of ten CNN-GAP+ runs reached epoch 40; one augmented
run stopped at epoch 4. These observations indicate architecture-dependent
training behavior, not proof of convergence or of the optimal epoch budget.

![Validation convergence (seed 42)](outputs_final/training_convergence.png)

### Reproducibility and saved outputs

The 20 short-budget CNN and CNN-GAP checkpoints were compared with the E7–E8
results using six metrics per run. All 120 values matched within numerical
tolerance (maximum absolute difference recorded as zero). This demonstrates
numerical reproducibility in the current environment, not independent
validation on a new dataset.

- [Final per-checkpoint results](outputs_final/individual_results.csv)
- [Complete final translation grid](outputs_final/translation_grid.csv)
- [Final multi-seed summary](outputs_final/final_multiseed_summary_formatted.csv)
- [E9 paired architecture differences](outputs_final/e9_architecture_differences.csv)
- [E10 paired training-budget gains](outputs_final/e10_extended_training_gains.csv)
- [Epoch summary](outputs_final/epoch_summary.csv)
- [Replication summary](outputs_final/replication_summary.csv)
- [Final experiment configuration](outputs_final/experiment_config.json)
- [Full numerical report](outputs_final/final_summary.txt)

## Overall comparison and conclusions

| Objective (multi-seed means) | Configuration | Result |
|---|---|---:|
| Highest clean accuracy | CNN, augmented, extended | 91.11% |
| Highest right +3 px accuracy | CNN, augmented, short | 87.31% |
| Highest mean shifted accuracy | CNN-GAP+, augmented, extended | 84.89% |
| Highest mean worst-condition accuracy | CNN-GAP+, augmented, extended | 75.05% |
| Highest mean shifted accuracy without augmentation | CNN-GAP, control, extended | 78.24% |
| Fewest parameters | CNN-GAP | 315 |

Translation robustness depends jointly on architecture, training data and
training duration. Translation augmentation consistently improved FCNN and CNN
robustness across the tested seeds. Small CNN-GAP models offer a parameter-efficient
alternative but have lower absolute accuracy; longer training improves their
performance. The augmented extended CNN-GAP+ offers the strongest average
robustness over the tested shifts, while augmented CNN retains the strongest
clean accuracy. No single configuration dominates every metric.

## Limitations

- Only three Fashion-MNIST classes, four small architectures, a fixed split and five training seeds are considered.
- The original paired bootstrap quantifies test-image uncertainty conditional on fixed trained weights. Multi-seed SDs measure run variability, not confidence intervals.
- The same official test images are repeatedly reused in exploratory comparisons. An independent holdout is needed to validate architecture selection and generalization.
- Zero-filled integer translation can discard boundary information. Position changes and clipping are not isolated in these experiments.
- CNN-GAP+ changes depth and receptive field as well as pooling; similar parameter counts do not control for computation or capacity completely.
- All small CNN-GAP runs selected epoch 40. Convergence beyond the tested training budget is unresolved.
- Model parameter count is not a measurement of inference latency, memory use or deployment throughput.

## References

- Xiao, H., Rasul, K., and Vollgraf, R. (2017).
  *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.*
  [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
- [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)

## Author

**Eren Ozturk** 

[Linkedin: Eren Ozturk](https://www.linkedin.com/in/erenozturk116/)
[GitHub: aerenozturk](https://github.com/aerenozturk)
