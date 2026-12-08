
# Part B – Stage 3: Neural Network Challenger

## 1. Objective

Build a PyTorch neural network for the cancellation prediction task and compare it with the selected Stage 2 Logistic Regression model. The same training and test datasets and the fitted Stage 2 preprocessing were reused. Preprocessed features were converted to dense NumPy arrays.

## 2. Model architecture and parameter count

The model subclasses `torch.nn.Module` and uses the following architecture:

- Input layer: 29 features
- First hidden layer: 64 neurons
- Batch Normalisation: 64 features
- ReLU activation
- Second hidden layer: 32 neurons
- Batch Normalisation: 32 features
- ReLU activation
- Output layer: 1 logit, without Batch Normalisation or ReLU

All linear layers use He (Kaiming) weight initialisation, with zero-initialised biases.

### Parameter count verification

Linear layer parameters:

- First layer: (29 × 64) + 64 = 1,920
- Second layer: (64 × 32) + 32 = 2,080
- Output layer: (32 × 1) + 1 = 33

Total linear parameters = 4,033.

Batch Normalisation parameters:

- First BatchNorm: 64 scale + 64 shift = 128
- Second BatchNorm: 32 scale + 32 shift = 64

Total Batch Normalisation parameters = 192.

Manual total = 4,033 + 192 = **4,225**.

PyTorch total using `sum(p.numel() for p in model.parameters())` = **4,225**.

The assertion comparing both counts passed.

## 3. Training configuration

- Input features: 29
- Hidden layers: 64 and 32 neurons
- Batch size: 256
- Initial learning rate: 0.001
- Positive-class weight: 14.277445, calculated from the inner training partition
- Optimizer: Adam
- Loss: BCEWithLogitsLoss
- Scheduler: ReduceLROnPlateau (mode=max, factor=0.5, patience=3)
- Early-stopping patience: 8
- Maximum epochs: 60
- Validation split: 20%, stratified, random state 42
- Device: CPU

The training loop follows the required sequence: zero gradients, forward pass, loss calculation, backward pass, and optimizer step. Validation evaluation was performed without gradient tracking.

## 4. Epoch history

| Epoch | Train loss | Validation loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|---:|
| 1 | 1.336458 | 1.245390 | 0.136819 | 0.001000 |
| 2 | 1.203000 | 1.183890 | 0.172911 | 0.001000 |
| 3 | 1.155809 | 1.172844 | 0.173257 | 0.001000 |
| 4 | 1.122286 | 1.156397 | 0.191587 | 0.001000 |
| 5 | 1.098201 | 1.150489 | 0.192705 | 0.001000 |
| 6 | 1.077970 | 1.152414 | 0.200260 | 0.001000 |
| 7 | 1.061972 | 1.146297 | 0.191610 | 0.001000 |
| 8 | 1.043827 | 1.146773 | 0.196931 | 0.001000 |
| 9 | 1.025462 | 1.143337 | 0.216291 | 0.001000 |
| 10 | 1.006996 | 1.151958 | 0.206740 | 0.001000 |
| 11 | 0.999252 | 1.154552 | 0.203062 | 0.001000 |
| 12 | 0.986418 | 1.163750 | 0.211791 | 0.001000 |
| 13 | 0.973212 | 1.165832 | 0.201130 | 0.000500 |
| 14 | 0.963202 | 1.167035 | 0.196730 | 0.000500 |
| 15 | 0.955057 | 1.170018 | 0.199971 | 0.000500 |
| 16 | 0.946688 | 1.179141 | 0.197838 | 0.000500 |
| 17 | 0.939769 | 1.182496 | 0.199083 | 0.000250 |

Best validation PR-AUC was 0.216291 at epoch 9. The learning-rate scheduler reduced the rate at epochs 13 and 17. Early stopping was triggered at epoch 17.

## 5. Best checkpoint and reload verification

- Best epoch: 9
- Best validation PR-AUC: 0.216291
- Stopped after epoch: 17
- Checkpoint: `models/cancel_mlp.pt`
- Reload maximum logit difference: 0.0000000000
- Checkpoint reload assertion: passed

The best state dictionary was saved and successfully loaded into a freshly constructed model. Validation logits matched within the required tolerance of 1e-6.

## 6. Final test-set comparison — independently selected thresholds

Threshold selection was performed without using test labels:

- Stage 2 Logistic Regression threshold: 0.10, selected using training out-of-fold predictions.
- PyTorch Neural Network threshold: 0.69, selected by cost minimisation on validation predictions.

Both models were evaluated on the same untouched test set of 2,392 orders.

| Metric | Stage 2 Logistic Regression | PyTorch Neural Network |
|---|---:|---:|
| Threshold | 0.10 | 0.69 |
| PR-AUC | 0.246429 | 0.242852 |
| Recall | 0.522293 | 0.382166 |
| Precision | 0.188506 | 0.206897 |
| Cost per 1,000 orders (INR) | 5,976.17 | 6,308.53 |
| True negatives | 1,882 | 2,005 |
| False positives | 353 | 230 |
| False negatives | 75 | 97 |
| True positives | 82 | 60 |

Cost assumptions: false-negative cost = INR 120 and false-positive cost = INR 15.

## 7. Additional analysis — common threshold of 0.10

For an additional operating-point comparison, both models were evaluated at the Stage 2 threshold of 0.10. This is supplementary analysis; the independently selected thresholds above are the primary Task 21 comparison.

| Metric | Stage 2 Logistic Regression | PyTorch Neural Network |
|---|---:|---:|
| Threshold | 0.10 | 0.10 |
| PR-AUC | 0.246429 | 0.242852 |
| Recall | 0.522293 | 0.987261 |
| Precision | 0.188506 | 0.068463 |
| Cost per 1,000 orders (INR) | 5,976.17 | 13,325.67 |
| True negatives | 1,882 | 126 |
| False positives | 353 | 2,109 |
| False negatives | 75 | 2 |
| True positives | 82 | 155 |

The common-threshold analysis shows that the neural network identifies more cancellations at this low threshold but generates substantially more false positives and higher operating cost.

## 8. Model recommendation

Retain Stage 2 Logistic Regression as the preferred cancellation-risk model. At independently selected thresholds, it achieved a slightly higher test PR-AUC (0.2464 vs. 0.2429), higher recall (0.5223 vs. 0.3822), and lower operating cost (INR 5,976.17 vs. INR 6,308.53 per 1,000 orders). The neural network achieved slightly higher precision (0.2069 vs. 0.1885) and fewer false positives, but missed more cancellations. Logistic Regression is also easier to interpret and explain to business stakeholders. Under the specified cost assumptions, its stronger cancellation detection and lower operating cost make it the preferred operational model. The neural network remains a useful challenger but does not justify replacing Logistic Regression.

## 9. Stage 3 conclusion

Tasks 17–21 were implemented and evaluated. The architecture, parameter counts, weighted loss, Adam optimisation, mini-batch training, validation, learning-rate scheduling, early stopping, checkpoint reload verification, and final test comparison were completed. Stage 2 Logistic Regression remains the recommended cancellation-risk model.
