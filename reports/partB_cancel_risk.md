
# Part B – Stage 2: Cancellation-Risk Classification

## Task 9 – Class Imbalance and Baseline Evaluation

### 1. Classification objective

The objective is to predict whether an order will be cancelled.

- Positive class: `cancelled = 1`
- Negative class: `cancelled = 0`

The cancellation class is the minority class.

### 2. Class distribution

| Dataset | Total orders | Not cancelled (0) | Cancelled (1) | Cancellation rate |
|---|---:|---:|---:|---:|
| Training | 9,568 | 8,942 | 626 | 6.5426% |
| Test | 2,392 | 2,235 | 157 | 6.5635% |

### 3. Never-cancelled dummy classifier

A dummy classifier that predicts every order as not cancelled achieves:

| Metric | Training | Test |
|---|---:|---:|
| Accuracy | 93.4574% | 93.4365% |
| No-skill PR-AUC baseline | 0.0654 | 0.0656 |

The test results are reported as baseline reference values only. They are not used for model selection or threshold tuning.

### 4. Metric selection


Accuracy is misleading because the majority class dominates, while ROC-AUC can give an overly optimistic impression of performance when the positive class is rare and does not directly show the precision of cancellation alerts. PR-AUC is preferred as a headline metric because it focuses on the precision-recall trade-off for the minority cancellation class.

### 5. Task 9 conclusion

The training dataset contains 626 cancelled orders out of 9,568 orders, representing approximately 6.54% of the dataset.

The never-cancelled baseline achieves high accuracy but fails to identify the positive class. Therefore, subsequent models will be evaluated using precision, recall, F1-score and PR-AUC, alongside ROC-AUC.


## Task 10 – Leakage Audit with Evidence

### 1. Deliberately leaky model

A plain Logistic Regression model was trained once using the following features:

- `items`
- `order_value_inr`
- `distance_km`
- `promo_used`
- `delivery_time_min`
- `refund_issued`
- `city`
- `weather`
- `payment_mode`

The deliberately leaky model achieved a test ROC-AUC of **0.997783**.

This test result is reported only as evidence of data leakage. It was not used for model selection, tuning, or threshold selection.

### 2. Why the two columns cause leakage

- `refund_issued`: This field is recorded after the order outcome. It is unavailable when predicting cancellation at order time.
- `delivery_time_min`: This is the actual delivery duration, which is not known when an order is placed.

Including these fields gives the model access to information from after the prediction point and creates an unrealistically optimistic evaluation.

### 3. Leakage register

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Identifier; does not represent a reliable predictive signal |
| `customer_id` | Excluded | Identifier; avoids arbitrary ID-based learning |
| `cancelled` | Excluded from features | Target variable |
| `refund_issued` | Excluded | Recorded after the order outcome |
| `delivery_time_min` | Excluded | Actual delivery duration is unavailable at order time |
| `prep_time_min` | Excluded | Actual order-specific preparation time is not reliably available at the initial order-time prediction point |
| `rider_load` | Excluded | Actual rider assignment/load is not reliably available at the initial order-time prediction point |
| `is_value_outlier` | Excluded | Audit flag; not an operational prediction-time input |

The availability decisions for `prep_time_min` and `rider_load` follow the Stage 1 decision: both are excluded because their actual order-specific values are not reliably available at the initial prediction point.

### 4. Leak-free modelling policy

Both `refund_issued` and `delivery_time_min` will be excluded from every subsequent cancellation-risk model.

All subsequent model comparisons and threshold decisions will use only the leak-free feature set and training data. The test set will be reserved for final reporting after model and threshold choices have been fixed.

### 5. Task 10 conclusion

The very high test ROC-AUC of 0.997783 demonstrates how post-outcome information can inflate apparent predictive performance. It is not representative of a model that can genuinely predict cancellations when an order is placed.

## Task 11 – Logistic Regression Baselines

### 1. Default Logistic Regression

A Logistic Regression classifier with default class weighting was trained using the leak-free order-time feature set.

Test-set results at the default probability threshold of 0.50:

| Metric | Result |
|---|---:|
| True negatives | 2,231 |
| False positives | 4 |
| False negatives | 150 |
| True positives | 7 |
| Precision | 0.6364 |
| Recall | 0.0446 |
| F1-score | 0.0833 |
| ROC-AUC | 0.7621 |

The default model identifies only 7 of the 157 cancelled orders. Its high precision is accompanied by very low recall.

### 2. Class-weighted Logistic Regression

A second Logistic Regression model was trained using `class_weight="balanced"`. This automatically adjusts class weights inversely to their frequencies in the training data.

Test-set results at the default probability threshold of 0.50:

| Metric | Result |
|---|---:|
| True negatives | 1,599 |
| False positives | 636 |
| False negatives | 49 |
| True positives | 108 |
| Precision | 0.1452 |
| Recall | 0.6879 |
| F1-score | 0.2397 |
| ROC-AUC | 0.7646 |

The balanced model detects 108 of the 157 cancelled orders, substantially improving recall. However, it also produces 636 false positives, reducing precision.

### 3. Manual metric verification

Precision, recall and F1-score were independently calculated from the confusion matrix for both models and compared against the corresponding scikit-learn metrics.

All six manual-versus-library assertions passed with an absolute tolerance of `1e-9`.

### 4. Five test-order predictions

The following examples show the predicted cancellation probabilities and class labels from both models.

| Order ID | Actual class | Default probability | Default prediction | Balanced probability | Balanced prediction |
|---:|---:|---:|---:|---:|---:|
| 100376 | 0 | 0.033945 | 0 | 0.299523 | 0 |
| 105045 | 0 | 0.037508 | 0 | 0.357681 | 0 |
| 105272 | 0 | 0.021588 | 0 | 0.212710 | 0 |
| 104708 | 0 | 0.021102 | 0 | 0.238088 | 0 |
| 101619 | 1 | 0.148736 | 0 | 0.708261 | 1 |

The balanced model identifies the fifth example as a cancellation risk, while the default model does not.

The five-order prediction output is saved in `reports/partB_cancel_five_predictions.csv`.

### 5. Task 11 conclusion

Class weighting substantially improves cancellation recall, from 4.46% to 68.79%, but increases false positives from 4 to 636. The balanced model also achieves a higher F1-score (0.2397 compared with 0.0833).

This demonstrates why accuracy alone is not sufficient for this imbalanced classification problem. The trade-off between missed cancellations and unnecessary confirmation calls will be evaluated using the specified business costs during threshold tuning in Task 14.

The test metrics in this task are reporting results only and will not be used for model selection or threshold tuning.

## Task 12 – Five-Approach Model Comparison

### 1. Cross-validation methodology

Five classification approaches were compared using stratified five-fold cross-validation on the Part A training dataset.

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Positive class: `cancelled = 1`
- Evaluation metrics: Precision, Recall, F1-score, PR-AUC and ROC-AUC
- Primary model-selection metric: Mean PR-AUC

The same materialized stratified folds were used for all five approaches.

Restaurant-frequency features were calculated separately from each fold's fitting portion and applied to its validation portion. Imputation, scaling and categorical encoding were also fitted within each fold's training portion.

For Logistic Regression, one-hot encoding used `drop="first"`. For Random Forest and XGBoost, full one-hot encoding was used, as required by the project brief.

For the SMOTE approach, the sampler was included inside an `imblearn.pipeline.Pipeline`. Therefore, SMOTE was applied only to the training portion of each fold and never to its validation portion.

For XGBoost, the positive-class weight was calculated as:

`scale_pos_weight = 8942 / 626 = 14.2843`

### 2. Five-model comparison results

| Approach | Mean Precision | Mean Recall | Mean F1-score | Mean PR-AUC | PR-AUC Std. Dev. | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3381 | 0.0176 | 0.0333 | 0.2058 | 0.0229 | 0.7414 |
| Balanced Logistic Regression | 0.1387 | 0.6534 | 0.2287 | 0.2004 | 0.0231 | 0.7390 |
| Logistic Regression + SMOTE | 0.1343 | 0.6294 | 0.2213 | 0.1992 | 0.0203 | 0.7363 |
| Balanced Random Forest | 0.3142 | 0.0591 | 0.0989 | 0.1833 | 0.0130 | 0.7211 |
| XGBoost | 0.1710 | 0.4968 | 0.2543 | 0.1936 | 0.0239 | 0.7296 |

### 3. Model selection

Logistic Regression achieved the highest mean cross-validation PR-AUC of **0.2058** and was selected according to the specified selection criterion.

Balanced Logistic Regression ranked second with mean PR-AUC of 0.2004.

The difference between the two approaches was:

`0.2058 - 0.2004 = 0.0055`

This difference is smaller than the selected Logistic Regression model's fold PR-AUC standard deviation of 0.0229. Therefore, the two leading approaches are considered a near-tie under the one-fold-standard-deviation rule.

Logistic Regression remains the selected approach because it has the highest mean PR-AUC, but the results do not establish decisive superiority over Balanced Logistic Regression.

### 4. Interpretation of the comparison

Ordinary Logistic Regression achieved the highest mean precision and PR-AUC but had very low mean recall at the default classification threshold.

Balanced Logistic Regression achieved the highest mean recall, while XGBoost achieved the highest mean F1-score.

These results demonstrate that model ranking by PR-AUC and selection of an operating threshold are separate decisions. The selected model's threshold will be optimized using out-of-fold training probabilities and the specified business cost function.

### 5. Reproducibility

The comparison results are saved in:

`reports/partB_cancel_model_comparison.csv`

The comparison script is:

`scripts/partB_cancel_model_comparison.py`

The test dataset was not loaded or used during this model comparison.

### 6. Task 12 conclusion

Logistic Regression was selected based on the highest mean stratified five-fold CV PR-AUC of 0.2058. Balanced Logistic Regression was a near-tie at 0.2004. The selected approach will be carried forward for threshold tuning, while XGBoost will also be retained for the required tree-based SHAP analysis.

## Task 13 – Decision Tree, Gini Impurity and Pruning

### 13.1 Unrestricted Gini Decision Tree

An unrestricted Decision Tree Classifier using the Gini criterion was trained on the training dataset. The model achieved a training PR-AUC of **1.0000** and a test PR-AUC of **0.0735**. The tree reached a maximum depth of 28 and contained 798 leaves.

The perfect training PR-AUC combined with poor test PR-AUC indicates severe overfitting. The unrestricted tree learned highly specific patterns from the training observations that did not generalize well to unseen orders.

### 13.2 Pruned Decision Tree

To control model complexity, a pruned Gini Decision Tree was trained with `max_depth=5` and `min_samples_leaf=20`. These parameters were fixed without selecting them using test-set performance.

The pruned tree achieved:
- Training PR-AUC: **0.2218**
- Test PR-AUC: **0.2005**
- Maximum depth: **5**
- Number of leaves: **24**

### 13.3 Overfitting Comparison

| Metric | Unrestricted Tree | Pruned Tree |
|---|---:|---:|
| Training PR-AUC | 1.0000 | 0.2218 |
| Test PR-AUC | 0.0735 | 0.2005 |
| Tree depth | 28 | 5 |
| Number of leaves | 798 | 24 |
| Train–test PR-AUC gap | 0.9265 | 0.0213 |

The train–test PR-AUC gap decreased from **0.9265 to 0.0213**, representing a reduction of **0.9052**. Test PR-AUC improved from 0.0735 to 0.2005.

These results demonstrate that pruning substantially reduced overfitting and improved generalization.

### 13.4 Manual Verification of Root Gini Impurity

The Gini impurity at the root node was calculated manually using:

Gini = 1 − (p₀² + p₁²)

The training dataset contained 8,942 non-cancelled orders and 626 cancelled orders.

| Measurement | Value |
|---|---:|
| Class 0 proportion | 0.934574 |
| Class 1 proportion | 0.065426 |
| Manual Gini impurity | 0.12229160957371832 |
| Scikit-learn root Gini impurity | 0.12229160957371843 |
| Absolute difference | 1.1102230246251565 × 10⁻¹⁶ |

An assertion verified that the absolute difference was below 10⁻⁹. The verification passed.

### 13.5 Pruned Decision Tree Rules

The pruned tree's decision rules were exported using scikit-learn's `export_text()` function with `max_depth=4`.

The rules use the preprocessed feature names. Numerical thresholds are expressed in standardized feature units because numerical features were scaled during preprocessing.

The complete exported rules are stored in:

`reports/partB_cancel_tree_rules.txt`

### 13.6 Task 13 Conclusion

The unrestricted Decision Tree severely overfitted the training data. Limiting tree depth and minimum leaf size substantially improved test PR-AUC and reduced the train–test performance gap. The manual root Gini calculation agreed with scikit-learn within the required numerical tolerance, and the pruned tree rules were successfully exported.

## Task 14 – Cost-Sensitive Threshold Optimization

### 14.1 Business Cost Definition

The cancellation prediction problem uses the following business costs:

| Error Type | Business Cost |
|---|---:|
| False Negative (missed cancellation) | ₹120 |
| False Positive (unnecessary cancellation alert) | ₹15 |

The expected cost per 1,000 orders is calculated as:

Cost per 1,000 = ((120 × FN + 15 × FP) / N) × 1000

### 14.2 Out-of-Fold Probability Generation

The selected Logistic Regression model from Task 12 was used for threshold optimization. Five-fold stratified cross-validation was performed using `shuffle=True` and `random_state=42`.

Out-of-fold probabilities were generated for all 9,568 training observations. Each observation received a prediction from a model that did not use that observation during fitting.

A threshold sweep was performed from **0.05 to 0.95**, with increments of **0.01**, evaluating 91 candidate thresholds.

The minimum out-of-fold business cost was achieved at the selected threshold:

- Selected threshold: **0.10**
- Minimum OOF cost per 1,000 orders: **₹6,189.38**

### 14.3 Final Test-Set Evaluation

After selecting the threshold using training-only out-of-fold probabilities, the Logistic Regression pipeline was fitted on the complete training dataset. The fixed threshold was then evaluated on the test dataset.

| Metric | Optimized Threshold (0.10) | Default Threshold (0.50) |
|---|---:|---:|
| True Negative (TN) | 1,882 | 2,231 |
| False Positive (FP) | 353 | 4 |
| False Negative (FN) | 75 | 150 |
| True Positive (TP) | 82 | 7 |
| Precision | 0.1885 | 0.6364 |
| Recall | 0.5223 | 0.0446 |
| Cost per 1,000 orders | ₹5,976.17 | ₹7,550.17 |

### 14.4 Business Interpretation

The optimized threshold increased recall from **0.0446 to 0.5223**, identifying substantially more cancelled orders. Precision decreased because more orders were flagged as potential cancellations.

However, under the specified business costs, the optimized threshold reduced test-set cost per 1,000 orders from **₹7,550.17 to ₹5,976.17**, an approximate reduction of **20.85%**.

This demonstrates why a classification threshold should be selected according to business costs rather than automatically using 0.50.

### 14.5 Threshold Configuration

The selected threshold and its optimization settings were saved to:

`models/cancel_threshold.json`

The saved configuration records the selected Logistic Regression model, threshold, cross-validation settings, threshold sweep range and step, and false-positive and false-negative costs.

### 14.6 Task 14 Conclusion

The five-fold out-of-fold threshold optimization selected 0.10 as the minimum-cost operating threshold. Applying this fixed threshold to the test dataset improved cancellation recall and reduced the specified business cost compared with the default threshold of 0.50.

## Task 15 – SHAP Explainability Using XGBoost

### 15.1 Model Selection for SHAP

Logistic Regression remained the selected cancellation model based on the highest mean cross-validation PR-AUC in Task 12.

However, a tree-based explanation was required for Task 15. Therefore, XGBoost was fitted using the same configuration evaluated in Task 12, with full one-hot encoding and training-derived restaurant frequency counts.

The model used 300 estimators, maximum depth 4, learning rate 0.05, subsample 0.8, column subsample 0.8, and `scale_pos_weight=14.2843`.

SHAP TreeExplainer was used to calculate feature contributions for the test observations.

### 15.2 Global Feature Importance

Global feature importance was calculated using the mean absolute SHAP value across the test dataset.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Distance | 0.500153 |
| 2 | Order value | 0.489889 |
| 3 | Payment mode – COD | 0.412866 |
| 4 | Promo used | 0.270513 |
| 5 | Average preparation time | 0.171122 |

Distance and order value had the largest average absolute SHAP contributions, followed by COD payment mode, promo usage, and average preparation time.

These values measure average contribution magnitude and do not independently indicate whether a feature increases or decreases cancellation risk.

### 15.3 Individual Order Explanations

Three test observations were selected based on their XGBoost predicted cancellation probabilities: highest risk, near-median risk, and lowest risk.

SHAP contributions are reported in raw model-output (log-odds) units.

#### A. Highest-Risk Order

- Order ID: **106784**
- Test row index: 2138
- Actual cancellation: 1
- Predicted cancellation probability: **0.929085**
- SHAP base value: **0.189589**
- XGBoost raw output: **2.572718**

| Top feature | SHAP contribution |
|---|---:|
| Distance | +0.868648 |
| COD payment mode | +0.694295 |
| Order value | +0.183075 |

The positive contributions from distance and COD payment mode were the two largest among the displayed features. Operationally, similar orders could be prioritized for an early delivery-risk review.

#### B. Near-Median-Risk Order

- Order ID: **108648**
- Test row index: 157
- Actual cancellation: 0
- Predicted cancellation probability: **0.244691**
- SHAP base value: **0.189589**
- XGBoost raw output: **−1.127132**

| Top feature | SHAP contribution |
|---|---:|
| Distance | −0.585848 |
| COD payment mode | −0.345288 |
| Promo used | −0.336417 |

The three largest contributions were negative and pushed the prediction away from cancellation. Operationally, this order does not stand out as requiring a high-priority cancellation intervention.

#### C. Lowest-Risk Order

- Order ID: **108288**
- Test row index: 2088
- Actual cancellation: 0
- Predicted cancellation probability: **0.004011**
- SHAP base value: **0.189589**
- XGBoost raw output: **−5.514693**

| Top feature | SHAP contribution |
|---|---:|
| Order value | −1.972887 |
| Rating | −0.890105 |
| Distance | −0.544005 |

These contributions strongly lowered the model's predicted cancellation risk. Operationally, routine monitoring rather than special intervention is appropriate for similar predictions.

### 15.4 SHAP Additivity Verification

For each selected test observation, the sum of the SHAP base value and all feature contributions was compared against the XGBoost raw output using `predict(output_margin=True)`.

| Selected order | Absolute difference |
|---|---:|
| Highest risk | 0.00000216 |
| Near-median risk | 0.00000073 |
| Lowest risk | 0.00000142 |

An assertion verified that the absolute difference was below **0.0001** for every selected observation. All three checks passed.

The base value and SHAP contributions are expressed in raw log-odds units, not probability units.

### 15.5 Output Files

The SHAP analysis generated:

- `reports/partB_cancel_shap_top5.csv` – global top-five feature importance.
- `reports/partB_cancel_shap_details.md` – individual explanations for the three selected test orders.

### 15.6 Task 15 Conclusion

The XGBoost SHAP analysis identified distance, order value, COD payment mode, promo usage, and average preparation time as the five most influential features by mean absolute SHAP value. Individual explanations demonstrated how positive and negative feature contributions influenced cancellation-risk predictions. SHAP additivity was verified successfully for all three selected test observations.


## Task 16 – Final Cancellation-Risk Pipeline

### 16.1 Selected Model

The final cancellation-risk model is Logistic Regression, selected using the highest mean PR-AUC from the five-fold stratified cross-validation comparison in Task 12.

- Selected model: Logistic Regression
- Mean cross-validation PR-AUC: 0.2058
- Preprocessing: Training-derived numerical imputation, scaling and categorical encoding
- Feature engineering: `build_features()` using training-derived restaurant frequency counts
- Classification threshold: 0.10, selected using out-of-fold training probabilities in Task 14

### 16.2 Pipeline Architecture

The complete pipeline contains three sequential steps:

1. `feature_engineering`: `RestaurantFrequencyFeatureBuilder` learns restaurant frequency counts during fitting and calls `build_features()` during transformation.
2. `preprocessing`: Applies the configured numerical and categorical preprocessing.
3. `model`: Fits the selected Logistic Regression classifier.

The feature builder is implemented in `src/cancel_features.py`, making the custom transformer importable when the saved pipeline is reloaded.

### 16.3 Saved Pipeline

The final pipeline was trained using all 9,568 training observations. The test dataset was not used during fitting.

Saved file:

`models/cancel_pipeline.joblib`

| Property | Result |
|---|---:|
| Training observations | 9,568 |
| Saved file size | 9,839 bytes |
| Saved file size in MB | 0.0094 MB |
| Maximum permitted size | 25 MB |
| Size requirement | Passed |

### 16.4 Reload and Prediction Verification

The saved pipeline was loaded using Joblib in a separate Python process.

Five test observations were passed through the reloaded pipeline. Both predicted classes and cancellation probabilities were generated successfully.

| Actual cancellation | Predicted cancellation | Probability |
|---:|---:|---:|
| 0 | 0 | 0.033945 |
| 0 | 0 | 0.037508 |
| 0 | 0 | 0.021588 |
| 0 | 0 | 0.021102 |
| 1 | 0 | 0.148736 |

Assertions verified that five predictions and five probabilities were returned and that every probability was between 0 and 1.

All reload and prediction checks passed.

### 16.5 Task 16 Conclusion

The final Logistic Regression cancellation-risk pipeline, including feature engineering and preprocessing, was successfully fitted and saved. Its file size is below the 25 MB requirement. The saved pipeline was successfully reloaded in a separate Python process and generated predictions for test observations.
