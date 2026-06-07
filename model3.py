import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import lightgbm as lgb
import warnings
import pygeohash as pgh
warnings.filterwarnings('ignore')

# 1. Load the Data
print("Loading datasets...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Save test index for the final submission
test_index = test['Index']

# 2. Feature Engineering
def engineer_features(df):
    df = df.copy()

    df[['hour', 'minute']] = (
        df['timestamp']
        .str.split(':', expand=True)
        .astype(float)
    )

    df['total_minutes'] = (
        df['hour'] * 60 + df['minute']
    )

    # Cyclic Time
    df['time_sin'] = np.sin(
        2 * np.pi * df['total_minutes'] / 1440
    )

    df['time_cos'] = np.cos(
        2 * np.pi * df['total_minutes'] / 1440
    )

    # Road-Lane
    df['road_lane'] = (
        df['RoadType'].astype(str)
        + "_"
        + df['NumberofLanes'].astype(str)
    )

    # Lat Lon
    decoded = df['geohash'].apply(
        lambda x: pgh.decode(x)
    )

    df['lat'] = decoded.apply(lambda x: x[0])
    df['lon'] = decoded.apply(lambda x: x[1])

    cols_to_drop = ['timestamp', 'Index']

    df = df.drop(
        columns=[
            col for col in cols_to_drop
            if col in df.columns
        ]
    )

    cat_cols = [
        'geohash',
        'RoadType',
        'LargeVehicles',
        'Landmarks',
        'Weather',
        'road_lane'
    ]

    for col in cat_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .astype('category')
            )

    return df

print("Engineering features...")
# Separate target variable from training features
y = train['demand']
train_features = engineer_features(train.drop(columns=['demand']))
test_features = engineer_features(test)

# 3. Model Training setup using 5-Fold Cross Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train_features))
test_preds = np.zeros(len(test_features))

# Optimal hyperparameters for tabular regression
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 45,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'min_data_in_leaf': 20,
    'verbose': -1,
    'random_state': 42,
    'n_jobs': -1
}

print("Training LightGBM models...")
for fold, (train_idx, val_idx) in enumerate(kf.split(train_features)):
    X_tr, y_tr = train_features.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = train_features.iloc[val_idx], y.iloc[val_idx]
    
    # LightGBM handles categorical data natively
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_va, label=y_va, reference=train_data)
    
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=1500,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    # Predict on validation fold
    oof_preds[val_idx] = model.predict(X_va, num_iteration=model.best_iteration)
    
    # Predict on actual test data and average the results
    test_preds += model.predict(test_features, num_iteration=model.best_iteration) / kf.n_splits
    print(f"Fold {fold+1} completed.")

# 4. Create Submission File
print("Generating submission_lightgbm_all.csv...")
submission = pd.DataFrame({
    'Index': test_index,
    'demand': test_preds
})

submission.to_csv('submission_lightgbm_all.csv', index=False)
print("Process Complete. File is ready for upload.")