import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import lightgbm as lgb
import pygeohash as pgh
import warnings

warnings.filterwarnings("ignore")

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

test_index = test["Index"]

def engineer_features(df):
    df = df.copy()

    df[["hour", "minute"]] = (
        df["timestamp"]
        .str.split(":", expand=True)
        .astype(float)
    )

    df["total_minutes"] = (
        df["hour"] * 60 + df["minute"]
    )

    df["time_slot"] = (
        df["hour"] * 4 + df["minute"] // 15
    )

    df["time_sin"] = np.sin(
        2 * np.pi * df["total_minutes"] / 1440
    )

    df["time_cos"] = np.cos(
        2 * np.pi * df["total_minutes"] / 1440
    )

    df["road_lane"] = (
        df["RoadType"].astype(str)
        + "_"
        + df["NumberofLanes"].astype(str)
    )

    df["geo3"] = df["geohash"].astype(str).str[:3]
    df["geo4"] = df["geohash"].astype(str).str[:4]
    df["geo5"] = df["geohash"].astype(str).str[:5]

    decoded = df["geohash"].apply(
        lambda x: pgh.decode(x)
    )

    df["lat"] = decoded.apply(lambda x: x[0])
    df["lon"] = decoded.apply(lambda x: x[1])

    df["lat_lon"] = df["lat"] * df["lon"]
    df["lat_sq"] = df["lat"] ** 2
    df["lon_sq"] = df["lon"] ** 2

    df["geo4_road"] = (
        df["geo4"].astype(str)
        + "_"
        + df["RoadType"].astype(str)
    )

    df.drop(
        columns=["timestamp", "Index"],
        inplace=True,
        errors="ignore"
    )

    cat_cols = [
        "geohash",
        "RoadType",
        "LargeVehicles",
        "Landmarks",
        "Weather",
        "road_lane",
        "geo3",
        "geo4",
        "geo5",
        "geo4_road"
    ]

    for col in cat_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .astype("category")
            )

    return df

y = train["demand"]

train_features = engineer_features(
    train.drop(columns=["demand"])
)

test_features = engineer_features(test)

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

test_preds = np.zeros(len(test_features))

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 64,
    "max_depth": -1,
    "feature_fraction": 0.8,
    "min_data_in_leaf": 20,
    "verbose": -1,
    "random_state": 42,
    "n_jobs": -1
}

for fold, (train_idx, val_idx) in enumerate(
    kf.split(train_features)
):

    X_tr = train_features.iloc[train_idx]
    y_tr = y.iloc[train_idx]

    X_va = train_features.iloc[val_idx]
    y_va = y.iloc[val_idx]

    train_data = lgb.Dataset(
        X_tr,
        label=y_tr
    )

    val_data = lgb.Dataset(
        X_va,
        label=y_va,
        reference=train_data
    )

    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=2500,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=100,
                verbose=False
            )
        ]
    )

    test_preds += (
        model.predict(
            test_features,
            num_iteration=model.best_iteration
        ) / kf.n_splits
    )

    print(f"Fold {fold + 1} completed")

submission = pd.DataFrame({
    "Index": test_index,
    "demand": test_preds
})

submission.to_csv(
    "submission_8.csv",
    index=False
)

print("submission_8.csv created")