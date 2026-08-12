import os
import pandas as pd
import numpy as np
import rasterio

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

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
    "unsupervised_cluster_map.tif"
)

print("STARTING UNSUPERVISED MODEL...")

# ======================
# LOAD DATA
# ======================

X = pd.read_csv(INPUTS_PATH)

# ======================
# PREPROCESS
# ======================

imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ======================
# TRAIN KMEANS
# ======================

print("Training KMeans...")

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

print("KMeans training complete")

# ======================
# APPLY TO RASTER
# ======================

with rasterio.open(RASTER_PATH) as src:

    data = src.read()
    profile = src.profile

    bands, height, width = data.shape

    reshaped = data.reshape(bands, -1).T

    reshaped = imputer.transform(reshaped)
    reshaped = scaler.transform(reshaped)

    print("Predicting clusters...")

    clusters = kmeans.predict(reshaped)

    cluster_map = clusters.reshape(height, width)

    profile.update(
        count=1,
        dtype=rasterio.uint8
    )

    with rasterio.open(
        OUTPUT_PATH,
        'w',
        **profile
    ) as dst:

        dst.write(
            cluster_map.astype(rasterio.uint8),
            1
        )

print("Unsupervised map saved ✅")
print("Output:", OUTPUT_PATH)