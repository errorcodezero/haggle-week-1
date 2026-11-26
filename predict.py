import json
import os

import numpy as np
import polars as pl
import polars.selectors as cs
from xgboost import XGBRegressor

TRAIN_CSV = "./train.csv"
TEST_CSV = "./test.csv"
PARAMS_JSON = "./params.json"
PREDICTIONS_CSV = "./predictions.csv"
MODELS_DIR = "./models"
SEEDS = range(10)
# increased
TREE_SCALE=1.2

commit_cadence = pl.Enum(["frequent", "daily", "sporadic"])
author_account_age_years = pl.Enum(["<1", "1-2", "3-5", "6+"])

train = pl.read_csv(TRAIN_CSV)
test = pl.read_csv(TEST_CSV)

train_y = train["log_hours"]
train_X = train.drop(["log_hours", "hours_spent", "hours_bucket", "project_id"])
train_X = train_X.with_columns(
    pl.col("commit_cadence").cast(commit_cadence, strict=False).to_physical(),
    pl.col("author_account_age_years").cast(author_account_age_years, strict=False).to_physical(),
    (pl.col("lines_added_total") / (pl.col("num_commits") + 1)).alias("lines_per_commit"),
    (pl.col("active_commit_days") / (pl.col("project_span_days") + 1)).alias("commit_density")
)

train_X = train_X.to_dummies(cs.string())
test_X = test.drop("project_id")
test_X = test_X.with_columns(
    pl.col("commit_cadence").cast(commit_cadence, strict=False).to_physical(),
    pl.col("author_account_age_years").cast(author_account_age_years, strict=False).to_physical(),
    (pl.col("lines_added_total") / (pl.col("num_commits") + 1).alias("lines_per_commit")),
    (pl.col("active_commit_days") / (pl.col("project_span_days") + 1)).alias("commit_density")
)
test_X = test_X.to_dummies(cs.string())

for col in train_X.columns:
    if col not in test_X.columns:
        test_X = test_X.with_columns(pl.lit(0).cast(train_X[col].dtype).alias(col))
test_X = test_X.select(train_X.columns)

with open(PARAMS_JSON) as f:
    params = json.load(f)
params["n_estimators"] = int(params["n_estimators"] * TREE_SCALE)

model_paths = [f"{MODELS_DIR}/model_{seed + 1}.ubj" for seed in SEEDS]

test_predictions = []
if (all(os.path.exists(model_path) for model_path in model_paths)):
    for model_path in model_paths:
        model = XGBRegressor()
        model.load_model(model_path)
        test_predictions.append(model.predict(test_X))

else:
    with open(PARAMS_JSON) as f:
        params = json.load(f)
    params["n_estimators"] = int(params["n_estimators"] * TREE_SCALE)
    os.makedirs(MODELS_DIR, exist_ok=True)
    for seed, model_path in zip(SEEDS, model_paths):
        model = XGBRegressor(**params, objective="reg:squarederror", random_state=seed)
        model.fit(train_X, train_y)
        model.save_model(model_path)
        test_predictions.append(model.predict(test_X))


for seed in SEEDS:
    model = XGBRegressor(**params, objective="reg:squarederror", random_state=seed)
    model.fit(train_X, train_y)
    test_predictions.append(model.predict(test_X))

test_predictions = np.exp(np.mean(test_predictions, axis=0))

pl.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": test_predictions,
}).write_csv(PREDICTIONS_CSV)