import os
import pandas as pd
import numpy as np
import rasterio

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score
)

# ======================
# PATHS
# ======================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUTS_PATH = os.path.join(
    SCRIPT_DIR,
    "..",
    "Data",
    "Inputs_cleaned_v2.txt"
)

LABEL_PATH = os.path.join(
    SCRIPT_DIR,
    "..",
    "..",
    "Archieve1",
    "Label.txt"
)

RASTER_PATH = os.path.join(
    SCRIPT_DIR,
    "..",
    "Data",
    "feature_stack_cleaned.tif"
)

OUTPUT_PATH = os.path.join(
    SCRIPT_DIR,
    "..",
    "Results",
    "final_susceptibility_map_cv.tif"
)

print("STARTING MODEL...")

# ======================
# LOAD DATA
# ======================

X = pd.read_csv(INPUTS_PATH)
y = pd.read_csv(LABEL_PATH)

# ======================
# PREPROCESSING
# ======================

print("Cleaning missing values...")

imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

print("Scaling features...")

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ======================
# CREATE MODEL
# ======================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ======================
# CROSS VALIDATION
# ======================

print("Running 5-Fold Cross Validation...")

cv_scores = cross_val_score(
    model,
    X,
    y.values.ravel(),
    cv=5,
    scoring='roc_auc'
)

print("Cross Validation AUC Scores:")
print(cv_scores)

print("Mean CV AUC:")
print(cv_scores.mean())

# ======================
# TRAIN TEST SPLIT
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# ======================
# TRAIN MODEL
# ======================

print("Training Random Forest...")

model.fit(
    X_train,
    y_train.values.ravel()
)

# ======================
# EVALUATION
# ======================

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

auc = roc_auc_score(y_test, y_prob)
acc = accuracy_score(y_test, y_pred)

print("Test AUC:", auc)
print("Accuracy:", acc)

# ======================
# APPLY MODEL TO RASTER
# ======================

print("Opening raster...")

with rasterio.open(RASTER_PATH) as src:

    data = src.read()
    profile = src.profile

    bands, height, width = data.shape

    reshaped = data.reshape(bands, -1).T

    reshaped = imputer.transform(reshaped)
    reshaped = scaler.transform(reshaped)

    print("Generating susceptibility map...")

    predictions = model.predict_proba(reshaped)[:, 1]

    susceptibility_map = predictions.reshape(
        height,
        width
    )

    profile.update(
        count=1,
        dtype=rasterio.float32
    )

    with rasterio.open(
        OUTPUT_PATH,
        'w',
        **profile
    ) as dst:

        dst.write(
            susceptibility_map.astype(rasterio.float32),
            1
        )

print("FINAL MAP SAVED ✅")
print("Output:", OUTPUT_PATH)