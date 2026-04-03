# Flood Digital Twin - System Working & Implementation Guide

## Table of Contents
1. [System Initialization](#1-system-initialization)
2. [Module Execution Sequence](#2-module-execution-sequence)
3. [Data Processing Details](#3-data-processing-details)
4. [ML Pipeline Mechanics](#4-ml-pipeline-mechanics)
5. [Simulation Engine](#5-simulation-engine)
6. [Integration Points](#6-integration-points)
7. [Debugging & Troubleshooting](#7-debugging--troubleshooting)
8. [Performance Tuning](#8-performance-tuning)
9. [Extension Guide](#9-extension-guide)

---

## 1. System Initialization

### 1.1 Entry Point: `run_pipeline.py`

The main pipeline orchestrator loads configuration and executes all modules in sequence.

```python
# Import all modules
from configs.config import PATHS
from data_ingestion.load_dem import load_dem
from preprocessing.dem_processing import clean_and_normalize_dem
from preprocessing.slope_calculation import calculate_slope
from ml.datasets.create_features import create_feature_grid
from ml.datasets.save_features import save_features
from ml.training.train_flood_model import train_flood_model
from visualization.plot_flood_map import plot_flood_map
from simulation.flood_simulation import simulate_flood
```

### 1.2 Configuration Loading

**File:** `configs/config.py`

```python
CRS = "EPSG:4326"  # Standard WGS84 projection

PATHS = {
    "dem": "data/raw/dem/",  # Input DEM directory
    # Can be extended with more paths
}
```

**How it's used:**
```python
dem, transform, crs = load_dem(PATHS["dem"] + "city_dem.tif")
```

---

## 2. Module Execution Sequence

### Phase 1: Data Ingestion (Lines 15-27)

**Function Call:**
```python
dem, transform, crs = load_dem(PATHS["dem"] + "city_dem.tif")
```

**What happens inside `load_dem.py`:**

```python
def load_dem(dem_path):
    """
    Loads a GeoTIFF file using rasterio
    
    Args:
        dem_path (str): Path to DEM GeoTIFF file
    
    Returns:
        dem (ndarray): 2D elevation array (H × W)
        transform (Affine): Coordinate transformation matrix
        crs (CRS): Coordinate Reference System object
    """
    with rasterio.open(dem_path) as src:
        dem = src.read(1)          # Read first band (elevation)
        transform = src.transform  # Get affine transform
        crs = src.crs              # Get CRS info
    
    return dem, transform, crs
```

**Example Output:**
```
dem shape: (512, 512)
dem dtype: float32
dem range: [0 m, 2847 m]
transform: Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 5000000.0)
crs: EPSG:4326
```

### Phase 2: DEM Cleaning (Lines 30-33)

**Function Call:**
```python
dem_clean = clean_and_normalize_dem(dem)
```

**Processing Steps:**

1. **Remove invalid values:**
   ```python
   dem = np.nan_to_num(dem, nan=0.0)  # NaN → 0
   ```

2. **Eliminate negative elevations:**
   ```python
   dem[dem < 0] = 0  # Negative heights → 0
   ```

3. **Normalize to [0, 1]:**
   ```python
   min_val = dem.min()          # 0 m
   max_val = dem.max()          # 2847 m
   dem_norm = (dem - min_val) / (max_val - min_val)
   ```

**Example:**
```
Original:   [0, 500, 1000, 2847] meters
Normalized: [0, 0.176, 0.352, 1.0]
```

**Output:** `dem_clean` (shape: 512×512, range: [0.0, 1.0])

### Phase 3: Slope Calculation (Lines 36-39)

**Function Call:**
```python
slope = calculate_slope(dem_clean)
```

**Algorithm:**

1. **Downsample for performance (stride=5):**
   ```python
   dem_small = dem[::5, ::5]  # Every 5th pixel
   # 512×512 → 103×103
   ```

2. **Compute gradient:**
   ```python
   dz_dx, dz_dy = np.gradient(dem_small)
   # dz_dx: height change along x-axis
   # dz_dy: height change along y-axis
   ```

3. **Calculate slope magnitude:**
   ```python
   slope = np.sqrt(dz_dx**2 + dz_dy**2)
   # Euclidean norm of gradient
   ```

**Example Slopes:**
```
Flat terrain:  0.001 - 0.01
Gentle slope:  0.05 - 0.1
Steep slope:   0.2 - 0.5
Cliff:         > 1.0
```

**Output:** `slope` (shape: 103×103, range: [0.0, ~0.5])

### Phase 4: Feature Grid Creation (Lines 42-45)

**Function Call:**
```python
df_features = create_feature_grid(dem_clean, slope)
```

**Grid Creation Process:**

```python
def create_feature_grid(dem, slope, stride=5):
    # Downsample DEM to match stride
    dem_small = dem[::5, ::5]  # 103×103
    
    # Create meshgrid of indices
    rows, cols = dem_small.shape  # (103, 103)
    row_idx, col_idx = np.meshgrid(
        np.arange(rows),    # [0, 1, 2, ..., 102]
        np.arange(cols),    # [0, 1, 2, ..., 102]
        indexing='ij'       # Row-major order
    )
    
    # Flatten to create DataFrame
    df = pd.DataFrame({
        "row": row_idx.flatten(),           # 10,609 values
        "col": col_idx.flatten(),           # 10,609 values
        "elevation": dem_small.flatten(),   # Normalized [0, 1]
        "slope": slope.flatten()            # Slope values
    })
    
    return df  # DataFrame with 10,609 rows
```

**Output Example:**
```
       row  col  elevation     slope
    0    0    0       0.245    0.012
    1    0    1       0.248    0.015
    2    0    2       0.251    0.018
    ...
    10608  102  102      0.512    0.034
```

### Phase 5: Save Features (Lines 48-50)

**Function Call:**
```python
save_features(df_features)
```

**Storage:**
```python
def save_features(df):
    output_path = "data/processed/features/flood_features.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} features to {output_path}")
```

**File Created:**
```
data/processed/features/flood_features.csv
Size: ~500 KB (10,609 rows × 4 columns)
```

---

## 3. Data Processing Details

### 3.1 DEM Structure

**Input GeoTIFF Format:**
```
File: city_dem.tif
Type: GeoTIFF (Cloud-Optimized)
Bands: 1 (elevation)
Data Type: Float32
Dimensions: 512 × 512 pixels
Pixel Size: 30m × 30m
CRS: EPSG:4326
Extent: [lon_min, lat_min, lon_max, lat_max]
```

**Memory Requirements:**
```
512 × 512 pixels × 4 bytes (float32) = 1 MB per layer
Total for pipeline: ~10-20 MB (multiple arrays in memory)
```

### 3.2 Feature Engineering

**Feature Set:**
| Feature | Type | Range | Usage |
|---------|------|-------|-------|
| row | int | 0-102 | Spatial indexing |
| col | int | 0-102 | Spatial indexing |
| elevation | float | 0.0-1.0 | ML input, flood predictor |
| slope | float | 0.0-0.5 | ML input, runoff predictor |

**Derived Features (Optional - Not in current version):**
- Aspect: Direction of slope ($0-360°$)
- Curvature: Concavity/convexity
- Flow Accumulation: Drainage direction
- Topographic Index: $\ln(a/\tan\beta)$ where a=contributing area, $\beta$=slope

### 3.3 Data Validation

**Input Checks:**
```python
assert dem is not None, "DEM failed to load"
assert dem.ndim == 2, "DEM must be 2D array"
assert dem.dtype in [np.float32, np.float64], "DEM must be float type"
```

**Output Validation:**
```python
assert 0 <= dem_clean.min() <= dem_clean.max() <= 1.0
assert df_features.shape[0] > 0, "No features created"
assert not df_features.isnull().any().any(), "NaN in features"
```

---

## 4. ML Pipeline Mechanics

### 4.1 Feature Dataset Creation

**Location:** `ml/datasets/create_features.py`

The feature generation creates training data suitable for ML models:

```
Input: DEM array (512×512), Slope array (103×103)
↓
Downsample DEM by stride=5
↓
Create spatial grid with indices and values
↓
Flatten to DataFrame (10,609 rows)
↓
Output: CSV with features and labels
```

### 4.2 Label Generation

**Location:** `ml/datasets/label_generator.py`

**Current Implementation:** Uses elevation as proxy for flood potential

```python
# Simple label: lower elevation = higher flood risk
flood_probability = 1.0 - (elevation / elevation.max())
```

**Better Approach (to implement):**
```python
# Use historical flood data
from shapely.geometry import shape
import geopandas as gpd

# Load historical flood polygons
flood_history = gpd.read_file("data/raw/historical_floods/floods.shp")

# For each grid cell, check intersection with flood polygons
for idx, row in df_features.iterrows():
    point = Point(row['col'], row['row'])
    row['flood_label'] = int(point.intersects(flood_history.geometry))
```

### 4.3 Model Training

**Function:** `train_flood_model(feature_path, model_path)`

**Detailed Workflow:**

```python
# Step 1: Load feature CSV
df = pd.read_csv(feature_path)
# → Shape: (10,609, 4)

# Step 2: Data sampling (for computational efficiency)
df = df.sample(frac=0.1, random_state=42)
# → Sample 10% = 1,061 rows

# Step 3: Feature-target split
X = df[["elevation", "slope"]]      # Features: (1061, 2)
y = df["elevation"]                  # Target: (1061,)
# NOTE: Using elevation as target (placeholder - improve with real labels!)

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Training: 849 samples
# Testing: 212 samples

# Step 5: Initialize RandomForest
model = RandomForestRegressor(
    n_estimators=50,        # 50 decision trees
    max_depth=10,           # Tree depth limit
    n_jobs=-1,              # Use all CPU cores
    random_state=42         # Reproducibility
)

# Step 6: Train model
model.fit(X_train, y_train)
# → Builds 50 trees on training data

# Step 7: Save model
joblib.dump(model, model_path)
# → File: ml/models/flood_model.pkl

# Step 8: Evaluate (optional)
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
# → R² scores
```

**Model Structure:**

```
RandomForest (50 trees)
├── Tree 1 (max_depth=10)
│   ├── Node 0: elevation < 0.5?
│   │   ├── Yes → Node 1: slope < 0.1?
│   │   └── No → Node 3: slope < 0.2?
│   └── ... (8 more levels)
├── Tree 2
│   └── ...
└── Tree 50
    └── ...

Prediction = average(tree1, tree2, ..., tree50)
```

**Hyperparameters Explained:**

| Parameter | Value | Impact |
|-----------|-------|--------|
| `n_estimators` | 50 | Number of trees (more = better but slower) |
| `max_depth` | 10 | Complexity per tree (prevents overfitting) |
| `min_samples_split` | 2 | Min samples to split node (default) |
| `min_samples_leaf` | 1 | Min samples in leaf (default) |

**Model File:**
```
ml/models/flood_model.pkl
Size: ~1-2 MB
Format: Python pickle (joblib)
Contains: 50 decision trees + metadata
```

### 4.4 Inference (Prediction)

**Function:** `predict_flood.py`

```python
import joblib
import numpy as np

# Load trained model
model = joblib.load("ml/models/flood_model.pkl")

# New data point to predict
new_location = np.array([[0.3, 0.05]])  # elevation=0.3, slope=0.05

# Get prediction
flood_risk = model.predict(new_location)
# → Returns: [0.425] (predicted elevation/flood depth)

# Probability output (if classifier)
flood_probability = model.predict_proba(new_location)
```

---

## 5. Simulation Engine

### 5.1 Cellular Automata Flood Simulation

**Location:** `simulation/flood_simulation.py`

**Concept:** Grid-based water flow model where water distributes to neighboring cells based on elevation.

**Function Signature:**
```python
def simulate_flood(dem, rainfall, steps=20, flow_rate=0.2):
    """
    Simulates flood water propagation using cellular automata
    
    Args:
        dem (ndarray): Digital elevation model (H×W)
        rainfall (float): Rainfall intensity per step (mm equivalent)
        steps (int): Number of simulation iterations
        flow_rate (float): Fraction of water to flow per iteration (0-1)
    
    Returns:
        water (ndarray): Water depth at each location (H×W)
    """
```

**Simulation Algorithm:**

**Iteration 1:**
```
Initial state:
water (512×512) all zeros

Step 1: Add rainfall
water[i,j] += 0.05 for all cells
→ water ranges [0.05, 0.05]

Step 2: Water flow
For each interior cell (1 ≤ i < 511, 1 ≤ j < 511):
    center_height = dem[i,j] + water[i,j]
    
    Neighbor 1: (i-1, j) North
        neighbor_height = dem[i-1,j] + water[i-1,j]
        if center_height > neighbor_height:
            flow = (center_height - neighbor_height) * 0.25
            water[i,j] -= flow * 0.2
            water[i-1,j] += flow * 0.2
    
    Neighbor 2: (i+1, j) South
        ... (same logic)
    
    Neighbor 3: (i, j-1) West
        ... (same logic)
    
    Neighbor 4: (i, j+1) East
        ... (same logic)

Step 3: Clamp negative values
water = max(water, 0)
→ No negative water depths
```

**Key Equations in Action:**

1. **Total Height (hydraulic head):**
   $$H_{i,j} = z_{i,j} + w_{i,j}$$
   - $z_{i,j}$ = terrain elevation
   - $w_{i,j}$ = water depth
   - $H_{i,j}$ = water surface elevation

2. **Water Flow Between Cells:**
   $$\text{flow}_{i→j} = (H_i - H_j) \times 0.25$$
   - 0.25 factor distributes water equally among 4 neighbors
   - Only positive flow (water doesn't flow uphill)

3. **Updated Water Depth:**
   $$w_i^{t+1} = w_i^t + \sum_j (\text{inflow}_{j→i} - \text{outflow}_{i→j}) \times \text{flow\_rate}$$
   - flow_rate = 0.2 (only 20% of gradient flow per iteration)
   - Gradual diffusion prevents numerical instability

**Multiple Steps:**

```
After 20 iterations:

Water accumulates in:
  - Low elevation areas (valleys, depressions)
  - Areas with high rainfall input
  - Regions with restricted outflow

Distribution:
  Step 1:  water ~0.05 (uniform rainfall)
  Step 5:  water ~0.15-0.20 (flow redistributes)
  Step 10: water ~0.25-0.35 (valleys fill)
  Step 20: water ~0.40-0.50 (steady state approaching)
```

**Output Example:**
```
dem[100, 100] = 0.45 (normalized)
water[100, 100] = 0.35 (depth)

→ This location had low elevation, so water accumulated
→ After 20 steps of rainfall (0.05) + flow = total water ~0.35
```

### 5.2 Parameter Sensitivity

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| rainfall | 0.05 | 0.01-0.20 | Water input per step |
| steps | 20 | 5-100 | Simulation duration |
| flow_rate | 0.2 | 0.1-0.5 | Flow intensity |

**Sensitivity Analysis:**

```python
# High rainfall, few steps
simulate_flood(dem, rainfall=0.10, steps=5)
→ More water, less time to redistribute

# Low rainfall, many steps
simulate_flood(dem, rainfall=0.02, steps=50)
→ Slower water accumulation, longer steady state

# High flow rate
simulate_flood(dem, rainfall=0.05, flow_rate=0.5)
→ Water distributes quickly, less accumulation in valleys
```

### 5.3 Output Interpretation

**Water Depth Array:**
```
Shape: (512, 512) - same as DEM
Values: [0.0, 0.5+] (depth units)
Meaning:
  0.0  = No water (dry)
  0.1  = Shallow water (10 cm equivalent)
  0.3  = Moderate water (30 cm equivalent)
  0.5+ = Deep flooding (50+ cm equivalent)
```

**Flood Risk Classification:**
```python
def classify_flood_risk(water_depth):
    if water_depth < 0.1:
        return "No flood risk"
    elif water_depth < 0.25:
        return "Low risk (pedestrians affected)"
    elif water_depth < 0.5:
        return "Medium risk (vehicles affected)"
    else:
        return "High risk (buildings at risk)"
```

---

## 6. Integration Points

### 6.1 Data Flow Between Modules

```
┌─────────────────┐
│   load_dem()    │ → (dem, transform, crs)
└────────┬────────┘
         │
         ▼
┌──────────────────────────┐
│ clean_and_normalize_dem()│ → dem_clean [0, 1]
└────────┬─────────────────┘
         │
         ┌─────────────────────────────┐
         │                             │
         ▼                             ▼
┌──────────────────┐         ┌──────────────────┐
│ calculate_slope()│         │ create_feature() │
└────────┬─────────┘         └────────┬─────────┘
         │                             │
         │        slope array          │
         └──────────────┬──────────────┘
                        │
                        ▼
                  ┌─────────────┐
                  │ DataFrame   │ → flood_features.csv
                  └──────┬──────┘
                         │
                         ▼
                  ┌──────────────────┐
                  │ train_flood_model│ → flood_model.pkl
                  └──────────────────┘
```

### 6.2 Geospatial Transformations

**GeoTIFF Affine Transform:**

Maps pixel coordinates to geographic coordinates:

```
(pixel_row, pixel_col) --[transform]--> (lat, lon)

Example:
transform = Affine(30.0, 0.0, 500000.0,
                    0.0, -30.0, 5000000.0)

pixel [0, 0] → (500000.0, 5000000.0)  [UL corner]
pixel [512, 512] → (515360.0, 4984640.0)  [LR corner]

Formula:
  lon = 500000.0 + 0 * pixel_col + 30.0 * pixel_row
  lat = 5000000.0 + (-30.0) * pixel_col + 0 * pixel_row
```

**Usage in Export:**
```python
def export_flood_geotiff(flood_array, output_path, transform):
    """Save as GeoTIFF with geographic metadata"""
    with rasterio.open(
        output_path, 'w',
        driver='GTiff',
        height=flood_array.shape[0],
        width=flood_array.shape[1],
        count=1,
        dtype=flood_array.dtype,
        transform=transform,  # ← Geospatial reference
        crs='EPSG:4326'       # ← Coordinate system
    ) as dst:
        dst.write(flood_array, 1)
```

### 6.3 Configuration Extension Points

**Add New Parameters to config.py:**

```python
# configs/config.py
CRS = "EPSG:4326"

PATHS = {
    "dem": "data/raw/dem/",
    "osm": "data/raw/osm/",
    "weather": "data/raw/weather/",
    "output": "data/processed/"
}

# NEW: Simulation parameters
SIMULATION = {
    "rainfall": 0.05,
    "steps": 20,
    "flow_rate": 0.2
}

# NEW: ML parameters
ML = {
    "sample_fraction": 0.1,
    "test_size": 0.2,
    "n_estimators": 50,
    "max_depth": 10
}

# NEW: Processing parameters
PROCESSING = {
    "dem_stride": 5,
    "slope_stride": 5
}
```

**Use in pipeline:**
```python
from configs.config import PATHS, SIMULATION, ML

# Access configuration
dem_path = PATHS["dem"] + "city_dem.tif"
rainfall = SIMULATION["rainfall"]
sample_frac = ML["sample_fraction"]
```

---

## 7. Debugging & Troubleshooting

### 7.1 Common Issues & Solutions

**Issue 1: DEM File Not Found**

```
Error: FileNotFoundError: 'data/raw/dem/city_dem.tif'
```

**Solution:**
```python
# Check file exists
import os
dem_path = "data/raw/dem/city_dem.tif"
if not os.path.exists(dem_path):
    print(f"❌ DEM not found at {dem_path}")
    print(f"Available files: {os.listdir('data/raw/dem/')}")
else:
    dem, transform, crs = load_dem(dem_path)
```

**Issue 2: Invalid DEM Values (NaN, Inf)**

```
Error: RuntimeError - DEM has no elevation variation
```

**Solution:**
```python
# Validate DEM before processing
dem_clean = clean_and_normalize_dem(dem)

# Check for issues
print(f"Min elevation: {dem.min()}")
print(f"Max elevation: {dem.max()}")
print(f"NaN count: {np.isnan(dem).sum()}")
print(f"Variation: {dem.max() - dem.min()}")
```

**Issue 3: Memory Out of Bounds**

```
Error: MemoryError - unable to allocate X GB
```

**Solution:**
```python
# Use larger stride to downsample
slope = calculate_slope(dem_clean, scale=10)  # ↑ from 5
# Reduces data: 512×512 → 52×52 (25x smaller)

# Or use windowed reading for very large DEMs
from rasterio.windows import Window
with rasterio.open(dem_path) as src:
    window = Window(0, 0, 256, 256)  # Process 256×256 chunk
    dem_chunk = src.read(1, window=window)
```

**Issue 4: Model Prediction Errors**

```
Error: ValueError - wrong input shape
```

**Solution:**
```python
import joblib
model = joblib.load("ml/models/flood_model.pkl")

# Check expected input
print(f"Expected shape: {model.n_features_in_}")

# New data must have correct shape
new_data = np.array([[0.45, 0.08]])  # (1, 2) shape
prediction = model.predict(new_data)
```

### 7.2 Debugging Prints

**Add to run_pipeline.py:**

```python
import time

# Time each phase
t_start = time.time()
dem, transform, crs = load_dem(PATHS["dem"] + "city_dem.tif")
print(f"✅ DEM loaded in {time.time()-t_start:.2f}s - Shape: {dem.shape}")

t_start = time.time()
dem_clean = clean_and_normalize_dem(dem)
print(f"✅ DEM cleaned in {time.time()-t_start:.2f}s - Range: [{dem_clean.min():.3f}, {dem_clean.max():.3f}]")

t_start = time.time()
slope = calculate_slope(dem_clean)
print(f"✅ Slope calculated in {time.time()-t_start:.2f}s - Shape: {slope.shape}")

t_start = time.time()
df_features = create_feature_grid(dem_clean, slope)
print(f"✅ Features created in {time.time()-t_start:.2f}s - {len(df_features)} rows")

# Memory usage
import psutil
process = psutil.Process()
mem_mb = process.memory_info().rss / 1024 / 1024
print(f"💾 Memory usage: {mem_mb:.1f} MB")
```

---

## 8. Performance Tuning

### 8.1 Profiling the Pipeline

**Method 1: Simple Timing**

```python
import time

phases = {
    "DEM Loading": load_dem,
    "DEM Cleaning": clean_and_normalize_dem,
    "Slope Calculation": calculate_slope
}

for phase_name, func in phases.items():
    t = time.time()
    result = func(...)
    elapsed = time.time() - t
    print(f"{phase_name}: {elapsed:.3f}s")
```

**Method 2: Python Profiler**

```bash
python -m cProfile -s cumtime run_pipeline.py | head -30
```

**Method 3: Line-by-Line Profiling**

```python
# Install: pip install line_profiler
# Run: kernprof -l -v run_pipeline.py
```

### 8.2 Optimization Strategies

**Strategy 1: Reduce Data Size**

```python
# Use larger stride (process every Nth pixel)
slope = calculate_slope(dem_clean, scale=10)  # 10 instead of 5
# Effect: 10,609 → 2,601 features (4x reduction)

# Downsample DEM itself
dem_small = dem[::2, ::2]  # 512×512 → 256×256
dem_clean = clean_and_normalize_dem(dem_small)
```

**Strategy 2: Parallel Processing**

```python
# Already enabled in RandomForest
model = RandomForestRegressor(
    n_jobs=-1,  # Use all CPU cores
    n_estimators=50
)
model.fit(X, y)  # Auto-parallelizes training

# For feature creation, use numpy/pandas vectorized operations
# (already optimized - avoid Python loops)
```

**Strategy 3: Caching Intermediate Results**

```python
import pickle

# Save dem_clean after processing
dem_path = "data/processed/dem_clean.pkl"
if not os.path.exists(dem_path):
    dem_clean = clean_and_normalize_dem(dem)
    with open(dem_path, 'wb') as f:
        pickle.dump(dem_clean, f)
else:
    with open(dem_path, 'rb') as f:
        dem_clean = pickle.load(f)
```

**Strategy 4: Batch Processing**

```python
# Process multiple regions in sequence
for region in ["region_A.tif", "region_B.tif", "region_C.tif"]:
    dem, _, _ = load_dem(f"data/raw/dem/{region}")
    dem_clean = clean_and_normalize_dem(dem)
    slope = calculate_slope(dem_clean)
    # ... rest of pipeline
    
    # Clear memory
    del dem, dem_clean, slope
```

### 8.3 Expected Performance

| Operation | Input Size | Time | Memory |
|-----------|-----------|------|--------|
| Load DEM | 512×512 | 0.5s | 2 MB |
| Clean DEM | 512×512 | 0.1s | 2 MB |
| Slope Calc | 512×512 → 103×103 | 0.2s | 1 MB |
| Feature Grid | 103×103 | 0.1s | 2 MB |
| Save Features | 10.6K rows | 0.05s | 500 KB |
| Train Model | 1.06K samples | 2-5s | 50 MB |
| Simulate Flood | 512×512, 20 steps | 5-10s | 2 MB |
| Export GeoTIFF | 512×512 | 0.5s | 2 MB |
| **Total** | | **~10-20s** | **~60 MB** |

---

## 9. Extension Guide

### 9.1 Adding New Data Sources

**Example: Add Monthly Rainfall Data**

```python
# Step 1: Create data loader
# File: data_ingestion/load_rainfall.py

def load_monthly_rainfall(rainfall_path):
    """Load monthly rainfall raster"""
    with rasterio.open(rainfall_path) as src:
        rainfall = src.read(1)  # Shape: (512, 512)
    return rainfall

# Step 2: Add to config
# File: configs/config.py
PATHS["rainfall"] = "data/raw/rainfall/"

# Step 3: Integrate into pipeline
# File: run_pipeline.py
from data_ingestion.load_rainfall import load_monthly_rainfall

rainfall_data = load_monthly_rainfall(PATHS["rainfall"] + "monthly.tif")

# Step 4: Use in feature creation
# File: ml/datasets/create_features.py
def create_feature_grid(dem, slope, rainfall=None):
    # ... existing code ...
    if rainfall is not None:
        df["rainfall"] = rainfall[::stride, ::stride].flatten()
    return df
```

### 9.2 Implementing Better Labels

**Current Issue:** Using elevation as target is not meaningful for flood prediction.

**Solution: Use Historical Floods**

```python
# File: ml/datasets/label_generator.py
import geopandas as gpd
from shapely.geometry import Point

def generate_flood_labels(df_features, flood_shapefile):
    """
    Generate binary labels from historical flood polygons
    
    Args:
        df_features: Feature DataFrame with row, col
        flood_shapefile: Path to historical flood boundaries
    
    Returns:
        df with 'flood_label' column (0=no flood, 1=flood)
    """
    # Load historical floods
    flood_gdf = gpd.read_file(flood_shapefile)
    
    # Create Point geometry for each feature
    df_features["geometry"] = [
        Point(int(col), int(row))  
        for row, col in zip(df_features.row, df_features.col)
    ]
    
    # Check intersection with flood polygons
    df_features["flood_label"] = df_features.geometry.apply(
        lambda geom: int(geom.intersects(flood_gdf.unary_union))
    )
    
    return df_features[["row", "col", "elevation", "slope", "flood_label"]]

# Usage in training:
# df_features = generate_flood_labels(df_features, "data/raw/historical_floods/floods.shp")
# X = df_features[["elevation", "slope"]]
# y = df_features["flood_label"]  # Now meaningful target!
```

### 9.3 Adding Deep Learning Model

**Replace RandomForest with CNN:**

```python
# File: ml/training/train_flood_cnn.py
import tensorflow as tf
from tensorflow import keras

def build_flood_cnn(input_shape=(None, None, 2)):
    """Convolutional Neural Network for spatial flood prediction"""
    model = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Conv2D(32, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_cnn_model(dem, slope, labels):
    """Train CNN with spatial context"""
    # Stack DEM and slope as 2-channel input
    X = np.stack([dem, slope], axis=-1)  # Shape: (512, 512, 2)
    y = labels  # Shape: (512, 512, 1)
    
    model = build_flood_cnn()
    model.fit(X[np.newaxis, ...], y[np.newaxis, ...], 
              epochs=10, batch_size=1)
    
    return model

# Usage:
# model = train_cnn_model(dem_clean, slope, flood_labels)
# model.save("ml/models/flood_cnn.h5")
```

### 9.4 Adding Web API

```python
# File: app.py - Flask API
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("ml/models/flood_model.pkl")

@app.route("/predict", methods=["POST"])
def predict_flood():
    """
    Predict flood risk for given location
    
    Request:
        {"elevation": 0.45, "slope": 0.08}
    
    Response:
        {"flood_risk": 0.38, "message": "Moderate risk"}
    """
    data = request.json
    
    # Prepare input
    X = np.array([[data["elevation"], data["slope"]]])
    
    # Predict
    flood_risk = model.predict(X)[0]
    
    # Classify
    if flood_risk < 0.25:
        message = "Low risk"
    elif flood_risk < 0.5:
        message = "Moderate risk"
    else:
        message = "High risk"
    
    return jsonify({
        "flood_risk": float(flood_risk),
        "message": message
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

# Usage:
# python app.py
# curl -X POST http://localhost:5000/predict \
#      -H "Content-Type: application/json" \
#      -d '{"elevation": 0.45, "slope": 0.08}'
```

### 9.5 Adding Unit Tests

```python
# File: tests/test_preprocessing.py
import unittest
import numpy as np
from preprocessing.dem_processing import clean_and_normalize_dem

class TestDEMProcessing(unittest.TestCase):
    
    def test_normalize_range(self):
        """Test normalization produces [0, 1] range"""
        dem = np.array([[0, 500], [1000, 2000]], dtype=np.float32)
        dem_norm = clean_and_normalize_dem(dem)
        
        self.assertEqual(dem_norm.min(), 0.0)
        self.assertEqual(dem_norm.max(), 1.0)
    
    def test_nan_handling(self):
        """Test NaN values are handled"""
        dem = np.array([[0, np.nan], [100, 200]], dtype=np.float32)
        dem_norm = clean_and_normalize_dem(dem)
        
        self.assertFalse(np.isnan(dem_norm).any())
    
    def test_negative_removal(self):
        """Test negative elevations become zero"""
        dem = np.array([[-10, 0], [100, 200]], dtype=np.float32)
        dem_norm = clean_and_normalize_dem(dem)
        
        self.assertGreaterEqual(dem_norm.min(), 0.0)

if __name__ == "__main__":
    unittest.main()

# Run tests:
# python -m unittest tests.test_preprocessing -v
```

---

## Summary

This working guide covers:

1. **Initialization**: How the pipeline starts and loads configuration
2. **Execution Flow**: Step-by-step of each module and its transformations
3. **Data Processing**: DEM formats, feature engineering, and validation
4. **ML Pipeline**: Training workflow, model structure, and inference
5. **Simulation**: Cellular automata physics model with detailed equations
6. **Integration**: How modules connect and exchange data
7. **Debugging**: Common issues and solutions
8. **Performance**: Profiling and optimization techniques
9. **Extension**: Adding new features, better labels, deep learning, APIs

**Next Steps:**
- [ ] Replace elevation placeholder target with real flood labels
- [ ] Integrate real weather data and OSM buildings
- [ ] Implement hydrodynamic shallow-water equations
- [ ] Deploy as web service or CI/CD pipeline
- [ ] Add 3D visualization and interactive dashboards
