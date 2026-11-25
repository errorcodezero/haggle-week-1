import polars as pl
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split, cross_val_score
import polars.selectors as cs
import numpy as np
from xgboost import XGBRegressor
from os import path

RANDOM_SEED = 42
train_projects_csv = "./train.csv"
train_raw_projects = (pl.scan_csv(train_projects_csv))
train_projects = train_raw_projects.collect()
model_path = "./model.json"

train_y = train_projects["log_hours"]

commit_cadence = pl.Enum(["frequent", "daily", "sporadic"])
author_account_age_years = pl.Enum(["<1", "1-2", "3-5", "6+"])

train_X = train_projects.drop(["hours_spent", "log_hours", "hours_bucket"])

train_X = train_X.drop(["project_id"])
train_X = train_X.with_columns(
    pl.col("commit_cadence").cast(commit_cadence, strict=False).to_physical(),
    pl.col("author_account_age_years").cast(author_account_age_years, strict=False).to_physical(),
)

train_X = train_X.to_dummies(cs.string())

best_params = {'max_depth': 8, 'learning_rate': 0.010000802100885919, 'n_estimators': 746, 'subsample': 0.8604259680596121, 'colsample_bytree': 0.565479732261943, 'min_child_weight': 3, 'reg_lambda': 1.2377430058318073}

model = XGBRegressor(
    **best_params,
    objective="reg:squarederror",
    random_state=RANDOM_SEED,
    n_jobs=8,
)
if path.exists(model_path):
    model.load_model(model_path)
else:
    model.fit(train_X, train_y)
    model.save_model(model_path)

test_projects_csv = "./test.csv"
predictions_projects_csv = "./predictions.csv"
test_projects_raw = (pl.scan_csv(test_projects_csv))
test_projects = test_projects_raw.collect()

test_projects_ids = test_projects["project_id"]

test_X = test_projects.drop(["project_id"])
test_X = test_X.with_columns()
test_X = test_X.with_columns(
    pl.col("commit_cadence").cast(commit_cadence).to_physical(),
    pl.col("author_account_age_years").cast(author_account_age_years).to_physical(),
)
test_X = test_X.to_dummies(cs.string())

for col in train_X.columns:
    if col not in test_X.columns:
        test_X = test_X.with_columns(pl.lit(0).cast(train_X[col].dtype).alias(col))
test_X = test_X.select(train_X.columns)

predictions_hours = np.exp(model.predict(test_X))

predictions_projects = pl.DataFrame({
    "project_id": test_projects_ids,
    "hours_spent": predictions_hours,
})

predictions_projects.write_csv(predictions_projects_csv)