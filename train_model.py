from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, fbeta_score, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CUTOFF, SEED = 100, 42
CATEGORICAL = ["hr", "weekday", "holiday", "mnth", "weathersit"]
NUMERIC = ["temp_c", "hum_pct"]
FEATURES = CATEGORICAL + NUMERIC

# 1. Load and inspect
df = pd.read_csv("data/hour.csv")
df.info()
rows_before = len(df)
print("Missing:\n", df.isna().sum(), "\nDuplicates:", df.duplicated().sum())

# 2. Clean. 0% humidity is physically implausible: treat as missing, keep the row.
df["temp_c"] = df["temp"] * 41
df["hum_pct"] = (df["hum"] * 100).mask(df["hum"] == 0)
print("Zero-humidity rows:", df["hum_pct"].isna().sum())
print("Rows before/after:", rows_before, len(df))

# 3. Time-ordered 60/20/20 split
df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
for name, part in [("train", train), ("validation", val), ("test", test)]:
    y = (part["cnt"] >= CUTOFF).astype(int)
    assert y.nunique() == 2
    print(name, len(part), part.dteday.iloc[0], part.dteday.iloc[-1], y.value_counts().to_dict())

# 4. Training-only exploration
print(train.assign(alert=train.cnt >= CUTOFF).groupby("hr")[["cnt", "alert"]].mean().round(2))

X_train, X_val, X_test = train[FEATURES], val[FEATURES], test[FEATURES]
q_train, q_val, q_test = train.cnt, val.cnt, test.cnt
y_train, y_val, y_test = [(q >= CUTOFF).astype(int) for q in (q_train, q_val, q_test)]


def pipeline(model):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])
    return Pipeline([("prep", prep), ("model", model)])


# 5. Regression against a median baseline
reg = pipeline(LinearRegression()).fit(X_train, q_train)
median = q_train.median()
print("Validation MAE: linear", mean_absolute_error(q_val, reg.predict(X_val)),
      "baseline", mean_absolute_error(q_val, [median] * len(val)))

# 6. Four classifiers, primary metric F2 (recall weighted above precision)
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=SEED),
    "SVM (RBF)": SVC(C=1.0, kernel="rbf"),
}
fitted, scores = {}, {}
for name, model in models.items():
    fitted[name] = pipeline(model).fit(X_train, y_train)
    p = fitted[name].predict(X_val)
    scores[name] = fbeta_score(y_val, p, beta=2)
    print(f"{name}: F2={scores[name]:.4f} recall={recall_score(y_val, p):.4f} "
          f"precision={precision_score(y_val, p):.4f} CM={confusion_matrix(y_val, p).tolist()}")
best = max(scores, key=scores.get)

# 7. One-time test of the two chosen pipelines
p = fitted[best].predict(X_test)
print("Selected:", best)
print("Test MAE: linear", mean_absolute_error(q_test, reg.predict(X_test)),
      "baseline", mean_absolute_error(q_test, [median] * len(test)))
print("Test F2", fbeta_score(y_test, p, beta=2), "recall", recall_score(y_test, p),
      "precision", precision_score(y_test, p), "CM", confusion_matrix(y_test, p).tolist())

Path("model").mkdir(exist_ok=True)
joblib.dump({
    "regressor": reg, "classifier": fitted[best], "classifier_name": best,
    "features": FEATURES, "cutoff": CUTOFF, "units": "rentals per hour",
    "labels": {0: "Below capacity: no alert", 1: "ALERT: demand may reach capacity"},
}, "model/models.joblib", compress=3)
print("Saved model/models.joblib")
