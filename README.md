# Lab 12: Bike demand and shortage alert

## User and decision
A bicycle rental operator decides one hour ahead whether to arrange extra bicycles.
Cutoff (scenario assumption from the lab): capacity of **100 rentals per hour**; positive class is 100 or more.
A missed shortage loses customers and is assumed to cost more than an unnecessary delivery.

## Data
UCI Bike Sharing, `hour.csv` (Fanaee-T, 2013, https://doi.org/10.24432/C5W894, CC BY 4.0),
Washington D.C., 2011-2012. Place the file at `data/hour.csv`.

| Input | Unit / range |
|---|---|
| hr, weekday, holiday, mnth | hour 0-23, 0=Sunday, 0/1, 1-12 |
| weathersit | code 1-4 |
| temp_c = temp x 41 | °C |
| hum_pct = hum x 100 | % |

Target: `cnt` (rentals per hour). The temperature scaling follows the dataset's Readme.txt (divide by 41);
the UCI web page describes a different min-max formula.
`casual` and `registered` are excluded (they add up to `cnt`), as are `instant`, `dteday` and `cnt` itself.
Weather inputs must be forecasts at prediction time; the models were trained on observed weather.

## Pandas findings and cleaning
- 17,379 rows before and after cleaning; 0 missing values; 0 duplicate rows.
- 22 rows have 0% humidity, which is physically implausible. Humidity is set to missing and imputed with the
  training median (inside the pipeline). The rows are kept because their rental counts are valid.
- Training rows: mean rentals are about 10 at 03:00 (0% alerts), 276 at 08:00 (74%) and 352 at 17:00 (94%).
  Demand is not linear in hour, so hour is one-hot encoded.

## Split
Time order, 60/20/20, no shuffling, same partitions for all models.

| Part | Rows | Dates | Below | Alert |
|---|---|---|---|---|
| Train | 10427 | 2011-01-01 to 2012-03-15 | 4884 | 5543 |
| Validation | 3476 | 2012-03-15 to 2012-08-07 | 1015 | 2461 |
| Test | 3476 | 2012-08-07 to 2012-12-31 | 1111 | 2365 |

## Regression (MAE, rentals per hour)
| Model | Validation | Test |
|---|---|---|
| Median baseline | 199.60 | 188.70 |
| Linear Regression | 114.57 | 116.55 |

## Classifiers (validation)
Primary metric, chosen in advance: **F2**, which weights recall above precision without rewarding "always alert".

| Classifier | Key settings | F2 | Recall | Precision | Trade-off |
|---|---|---|---|---|---|
| Logistic Regression | max_iter=2000 | 0.912 | 0.899 | 0.969 | Simple, misses more shortages (249) |
| Decision Tree | depth 10, leaf 20 | **0.934** | **0.933** | 0.940 | Fewest misses (166), most false alerts (146) |
| Random Forest | 100 trees, leaf 5 | 0.929 | 0.919 | 0.968 | Balanced, larger model |
| SVM | RBF, C=1 | 0.919 | 0.904 | 0.987 | Fewest false alerts (30), misses 237 |

**Choice: Decision Tree.** It has the highest F2 and the fewest missed shortages.

## Final test (Decision Tree)
F2 0.887, recall 0.877, precision 0.928.

| | Predicted below | Predicted alert |
|---|---|---|
| Actual below | 949 | 162 |
| Actual alert | 291 | 2074 |

## Run
    python -m pip install -r requirements.txt
    python train_model.py
    python -m streamlit run app.py
    python check_app.py

## Documented checks
Inputs are hour, weekday, holiday, month, weather, temperature, humidity.

| Case | Inputs | Expected | Actual (app matches direct Python) |
|---|---|---|---|
| Below | 3, Tue, No, 1, 1, 8, 70 | No alert | 0 shown (raw -34.15), no alert |
| Above | 17, Wed, No, 9, 1, 28, 50 | Alert | 410 (raw 410.44), alert |
| Invalid | hour 25, rest as above | Error, no result | "Hour of day" error, no prediction |

## Limitations
- Linear Regression can give negative demand (the "below" case: -34.15, displayed as 0).
- Recall fell from 0.933 (validation) to 0.877 (test): 291 test shortages were missed.
  Check recent demand even when there is no alert.
- One city, 2011-2012. Demand grew over time, so retrain on recent local data.

## Screenshots
![Below cutoff](screenshots/below.png)
![At or above cutoff](screenshots/above.png)
![Invalid entry](screenshots/invalid.png)
