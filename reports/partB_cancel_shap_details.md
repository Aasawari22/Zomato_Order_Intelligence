# Task 15 – SHAP Individual Order Explanations

SHAP contributions are expressed in XGBoost raw-margin (log-odds) units.

## Highest risk

- Test row index: 2138
- Order ID: 106784
- Actual cancellation: 1
- Predicted cancellation probability: 0.929085
- SHAP base value: 0.189589
- XGBoost raw output (log-odds): 2.572718
- Base plus all SHAP values: 2.572716
- Additivity absolute difference: 0.0000021607

Top three SHAP contributions:

| Feature | SHAP contribution |
|---|---:|
| numeric__distance_km | +0.868648 |
| categorical__payment_mode_cod | +0.694295 |
| numeric__order_value_inr | +0.183075 |

Operational interpretation: Review the three largest feature contributions together with the predicted risk before deciding whether an operational cancellation intervention is appropriate.

## Near-median risk

- Test row index: 157
- Order ID: 108648
- Actual cancellation: 0
- Predicted cancellation probability: 0.244691
- SHAP base value: 0.189589
- XGBoost raw output (log-odds): -1.127132
- Base plus all SHAP values: -1.127133
- Additivity absolute difference: 0.0000007302

Top three SHAP contributions:

| Feature | SHAP contribution |
|---|---:|
| numeric__distance_km | -0.585848 |
| categorical__payment_mode_cod | -0.345288 |
| numeric__promo_used | -0.336417 |

Operational interpretation: Review the three largest feature contributions together with the predicted risk before deciding whether an operational cancellation intervention is appropriate.

## Lowest risk

- Test row index: 2088
- Order ID: 108288
- Actual cancellation: 0
- Predicted cancellation probability: 0.004011
- SHAP base value: 0.189589
- XGBoost raw output (log-odds): -5.514693
- Base plus all SHAP values: -5.514691
- Additivity absolute difference: 0.0000014156

Top three SHAP contributions:

| Feature | SHAP contribution |
|---|---:|
| numeric__order_value_inr | -1.972887 |
| numeric__rating | -0.890105 |
| numeric__distance_km | -0.544005 |

Operational interpretation: Review the three largest feature contributions together with the predicted risk before deciding whether an operational cancellation intervention is appropriate.
