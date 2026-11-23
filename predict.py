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
