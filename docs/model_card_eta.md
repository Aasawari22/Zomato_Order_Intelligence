
# Model Card: Delivery-Time (ETA) Prediction

## 1. Model Overview

| Property | Description |
|---|---|
| Model name | Zomato Order Intelligence — ETA Model |
| Model type | Ridge Regression |
| Target | `delivery_time_min` |
| Prediction unit | Minutes |
| Selected hyperparameter | Alpha = 10.0 |
| Model artefact | `models/eta_pipeline.joblib` |
| Feature engineering | `src/features.py` |
| Preprocessing | `src/eta_preprocessing.py` |

The model estimates delivery time for an order using information intended to be available when the initial ETA is displayed.

## 2. Intended Use

### Appropriate uses

- Providing an estimated delivery time to customers.
- Supporting operational delivery planning.
- Identifying order segments where ETA estimates may be less reliable.
- Monitoring delivery-time prediction performance.

### Inappropriate uses

- Treating predicted delivery time as a guaranteed arrival time.
- Penalizing delivery partners solely on the basis of model predictions.
- Making customer compensation or refund decisions automatically.
- Using the model as a substitute for real-time operational information.

## 3. Training and Evaluation Data

| Property | Value |
|---|---:|
| Training observations | 9,568 |
| Test observations | 2,392 |
| Training dataset | `data/train.csv` |
| Test dataset | `data/test.csv` |
| Target variable | `delivery_time_min` |

The test dataset was reserved for final evaluation and was not used for model selection or hyperparameter tuning.

The final Ridge pipeline was refitted using all 9,568 training observations.

## 4. Feature Engineering and Preprocessing

The pipeline performs the following operations:

- Joins restaurant-level attributes.
- Extracts order hour from the order timestamp.
- Creates a peak-hour indicator.
- Creates cyclical hour features.
- Calculates restaurant frequency using training-derived counts.
- Creates a distance-rain interaction.
- Creates distance bands.
- Applies median imputation and standard scaling to numerical features.
- Applies most-frequent imputation and one-hot encoding to categorical features.

The model excludes identifiers and information unavailable at the initial ETA prediction point, including actual preparation time, rider load, delivery time, cancellation outcome and refund status.

## 5. Overall Performance

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 6.1163 minutes |
| Final test MAE | 4.6529 minutes |
| Final test R-squared | 0.8280 |
| RMSE reduction | 58.53% |

The model exceeded the required 30% RMSE reduction compared with the mean-prediction baseline.

The average absolute prediction error was approximately 4.65 minutes on the held-out test dataset.

## 6. Segment Performance

### Performance by City

| City | Test orders | RMSE (minutes) |
|---|---:|---:|
| Pune | 473 | 6.6994 |
| Mumbai | 525 | 6.0966 |
| Delhi | 450 | 5.9828 |
| Hyderabad | 426 | 5.8925 |
| Bengaluru | 518 | 5.8686 |

Pune had the highest city-level RMSE and Bengaluru had the lowest.

### Performance by Distance

| Distance segment | Test orders | RMSE (minutes) |
|---|---:|---:|
| Short | 540 | 5.0163 |
| Medium | 1,075 | 5.3759 |
| Long | 686 | 6.1868 |
| Missing distance | 91 | 14.2848 |

Prediction errors increased with delivery distance. Orders with missing distance had substantially higher RMSE than orders with known distance.

## 7. Limitations

- Performance varies across cities and distance segments.
- Missing distance information is associated with substantially higher prediction error.
- Longer-distance deliveries are more difficult to estimate accurately.
- The model uses synthetic project data and may not represent real-world delivery conditions.
- Actual traffic, unexpected weather changes, restaurant delays and rider availability may change after the prediction is generated.
- Historical test performance does not guarantee future performance.

## 8. Ethical Considerations

- ETA predictions should be communicated as estimates rather than guaranteed arrival times.
- Customers should not be misled by presenting predictions with unjustified precision.
- Additional uncertainty should be communicated for long-distance orders and orders with missing distance information.
- The model should not be used as the sole basis for penalizing delivery partners.
- Performance should be monitored by city and distance segment to identify deteriorating reliability.
- Operational teams should retain human oversight for consequential decisions.

## 9. Monitoring and Maintenance

Monitor:

- Overall ETA RMSE and MAE.
- City-level RMSE.
- Distance-band RMSE.
- Missing-distance frequency and prediction error.
- Changes in input feature distributions.

Re-evaluate the model when significant data drift, sustained performance deterioration or changes in serving-time feature availability are detected.

## 10. Model Artefact Security

The saved pipeline is stored at `models/eta_pipeline.joblib`.

The artefact was reloaded and successfully tested using five test observations.

**Security:** A Joblib model file must never be loaded from an untrusted source because deserializing an untrusted file can execute arbitrary code. Only trusted, verified model artefacts should be loaded.
