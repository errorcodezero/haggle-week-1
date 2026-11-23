import polars as pl
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split, cross_val_score
import polars.selectors as cs
import numpy as np
from xgboost import XGBRegressor

RANDOM_SEED = 42
projects_csv = "./data/train.csv"
raw_projects = (pl.scan_csv(projects_csv))
projects = raw_projects.collect()

y = projects["log_hours"]

commit_cadence = pl.Enum(["frequent", "daily", "sporadic"])
author_account_age_years = pl.Enum(["<1", "1-2", "3-5", "6+"])

X = projects.drop(["hours_spent", "log_hours", "hours_bucket"])

X = X.drop(["project_id"])
X = X.with_columns(
    pl.col("commit_cadence").cast(commit_cadence).to_physical(),
)

X = X.with_columns(
    pl.col("author_account_age_years").cast(author_account_age_years).to_physical(),
)
X = X.to_dummies(cs.string())

X.describe()

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=RANDOM_SEED)

def objective(trial):
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    model = XGBRegressor(**params, objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=8)
    scores = cross_val_score(model, train_X, train_y, cv=5, scoring="neg_root_mean_squared_error")
    return scores.mean()

best_params = {'max_depth': 8, 'learning_rate': 0.01239977167625487, 'n_estimators': 658, 'subsample': 0.6188676884243882, 'colsample_bytree': 0.7992423761040962, 'min_child_weight': 8, 'reg_lambda': 9.121723442380707}

model = XGBRegressor(
    **best_params,
    objective="reg:squarederror",
    random_state=RANDOM_SEED,
    n_jobs=8,
)
model.fit(train_X, train_y, eval_set=[(val_X, val_y)])
val_predictions_hours = np.exp(model.predict(val_X))
val_y_hours = np.exp(val_y)
rmsle = root_mean_squared_log_error(val_y_hours, val_predictions_hours)