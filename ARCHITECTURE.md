# Flood Digital Twin - Architecture & System Overview

## 1. Project Overview

The **Flood Digital Twin** is a comprehensive geospatial simulation and machine learning system designed to predict and analyze flood risks using digital elevation models, machine learning, and hydrodynamic simulations. It combines multiple data sources and processing pipelines to create a realistic flood forecasting system.

### Key Objectives
- Analyze historical flood patterns across geographic regions
- Predict future flood risks using machine learning
- Simulate flood propagation using cellular automata
- Support urban planning and disaster management decisions
- Model climate change impacts on flood dynamics

---

## 2. System Architecture

### 2.1 High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA INGESTION LAYER                          │
├─────────────────────────────────────────────────────────────────┤
│  DEM Files   │  OpenStreetMap   │  Weather Data   │  Buildings   │
│  (GeoTIFFs)  │  (OSM Vectors)   │  (CSV/API)      │  (Polygons)   │
└────────────┬────────────────────┬───────────────┬────────────────┘
             │                    │               │
             ▼                    ▼               ▼
    ┌──────────────────────────────────────────────┐
    │     PREPROCESSING & FEATURE ENGINEERING      │
    ├──────────────────────────────────────────────┤
    │ • DEM Cleaning & Normalization               │
    │ • Slope & Gradient Calculation               │
    │ • Building Buffer Analysis                   │
    │ • Weather Feature Extraction                 │
    │ • Feature Grid Creation                      │
    └────────────┬─────────────────────────────────┘
                 │
                 ▼
    ┌──────────────────────────────────────────────┐
    │    MACHINE LEARNING PIPELINE                 │
    ├──────────────────────────────────────────────┤
    │ • Feature Dataset Creation                   │
    │ • Label Generation                           │
    │ • Model Training (RandomForest)              │
    │ • Model Validation & Testing                 │
    └────────────┬─────────────────────────────────┘
                 │
                 ▼
    ┌──────────────────────────────────────────────┐
    │   SIMULATION & PREDICTION LAYER              │
    ├──────────────────────────────────────────────┤
    │ • Cellular Automata Flood Simulation         │
    │ • Hydrodynamic Modeling (optional)           │
    │ • Flood Inference & Predictions              │
    └────────────┬─────────────────────────────────┘
                 │
                 ▼
    ┌──────────────────────────────────────────────┐
    │    VISUALIZATION & OUTPUT LAYER              │
    ├──────────────────────────────────────────────┤
    │ • Flood Map Generation                       │
    │ • GeoTIFF Export (Geospatial Format)         │
    │ • Interactive Dashboards                     │
    │ • 3D Visualization Maps                      │
    └──────────────────────────────────────────────┘
```

### 2.2 Data Flow Pipeline

```
Load DEM
   │
   ▼
Clean & Normalize DEM
   │
   ├──▶ Calculate Slope
   │      │
   │      ▼
   │   Feature Grid Creation
   │      │
   │      ▼
   │   Save Features (CSV)
   │      │
   ├──────┘
   │
   ▼
Load OSM Data
   │
   ▼
Process Buildings & Infrastructure
   │
   ▼
Load Weather Data
   │
   ▼
Feature Dataset Integration
   │
   ▼
Train ML Model (RandomForest)
   │
   ▼
Generate Predictions
   │
   ├──▶ Create Flood Maps (PNG)
   │
   ├──▶ Simulate Flood (Cellular Automata)
   │      │
   │      ▼
   │   Export GeoTIFF
   │      │
   │      ▼
   │   Visualize Results
```

---

## 3. Module Structure & Responsibilities

### 3.1 Data Ingestion Module (`data_ingestion/`)

**Purpose:** Load external geospatial and weather data sources

| File | Function | Input | Output |
|------|----------|-------|--------|
| `load_dem.py` | Load Digital Elevation Models | GeoTIFF file path | numpy array, transform, CRS |
| `load_osm.py` | Fetch OpenStreetMap data | Bounding box/region | Building polygons, roads, POIs |
| `load_weather.py` | Load weather datasets | CSV/API endpoint | Weather DataFrame (temperature, precipitation, wind) |

**Key Functions:**
```python
def load_dem(dem_path)
  → Returns: (dem_array, affine_transform, coordinate_reference_system)

def load_osm_buildings(bbox, tags)
  → Returns: GeoDataFrame with building geometries

def load_weather_data(date_range, region)
  → Returns: DataFrame with weather time series
```

---

### 3.2 Preprocessing Module (`preprocessing/`)

**Purpose:** Clean, normalize, and feature-engineer raw geospatial data

| File | Function | Input | Output |
|------|----------|-------|--------|
| `dem_processing.py` | Clean & normalize DEM | Raw DEM array | Normalized DEM (0-1 range) |
| `slope_calculation.py` | Compute terrain slope | DEM array | Slope array (degrees/radians) |
| `building_processing.py` | Extract building features | OSM building polygons | Building density, exposure grids |

**Key Algorithms:**

**DEM Cleaning:**
- Replace invalid/NaN values with 0
- Remove negative elevations
- Normalization: $\text{DEM}_{norm} = \frac{\text{DEM} - \min}{\max - \min}$

**Slope Calculation:**
- Compute gradient using finite differences: $\text{slope} = \sqrt{(\frac{\partial z}{\partial x})^2 + (\frac{\partial z}{\partial y})^2}$
- Downsample for performance (configurable stride)

---

### 3.3 Machine Learning Module (`ml/`)

#### 3.3.1 Dataset Creation (`ml/datasets/`)

| File | Purpose | Output |
|------|---------|--------|
| `create_features.py` | Generate feature grid from DEM & slope | DataFrame with spatial grid indices |
| `label_generator.py` | Create flood probability labels | Binary/continuous target labels |
| `save_features.py` | Persist features to CSV | `data/processed/features/flood_features.csv` |

**Feature Set Created:**
```
Features:
  - row: Grid row index
  - col: Grid column index
  - elevation: Normalized elevation value
  - slope: Terrain slope
  - [additional: aspect, curvature, flow_accumulation]

Target Label:
  - flood_probability: 0-1 (from historical flood data)
```

#### 3.3.2 Model Training (`ml/training/`)

**Algorithm:** Random Forest Regressor
```python
RandomForestRegressor(
    n_estimators=50,      # 50 trees
    max_depth=10,         # Max tree depth
    n_jobs=-1             # Parallel processing
)
```

**Training Process:**
1. Load feature CSV
2. Sample data (10% for performance)
3. Split: 80% train, 20% test
4. Train model with elevation & slope features
5. Save model to `ml/models/flood_model.pkl`

#### 3.3.3 Inference (`ml/inference/`)

- **predict_flood.py**: Load trained model, predict flood probability for new locations
- **Output**: Flood risk scores (0-1 probability range)

---

### 3.4 Simulation Module (`simulation/`)

**Purpose:** Simulate flood propagation using cellular automata

**Algorithm: Water Flow Simulation**

```python
for each timestep:
    1. Add rainfall: water += rainfall_intensity
    
    2. For each grid cell (i,j):
        center_height = elevation[i,j] + water_depth[i,j]
        
        for each neighbor (ni, nj):
            neighbor_height = elevation[ni,nj] + water_depth[ni,nj]
            
            if center_height > neighbor_height:
                flow = (center_height - neighbor_height) × 0.25
                water[i,j] -= flow × flow_rate
                water[ni,nj] += flow × flow_rate
    
    3. Clamp negative water: water = max(water, 0)
```

**Physics Model:**
- Water flows from higher to lower elevation
- Flow rate proportional to height difference
- 4-neighborhood connectivity (orthogonal neighbors)
- Steps: 20 iterations, rainfall intensity: 0.05 (configurable)

**Sub-modules:**
- `cellular_automata/`: Grid-based flood spread simulation
- `hydrodynamics/`: (Optional) Full shallow-water equations solver

---

### 3.5 Visualization Module (`visualization/`)

| File | Purpose | Output Format |
|------|---------|---|
| `plot_flood_map.py` | Create 2D flood intensity map | PNG raster (200 DPI) |
| `export_flood_geotiff.py` | Export flood data as georeferenced raster | GeoTIFF (with CRS, transform) |
| `dashboards/` | Interactive web dashboards | HTML/Plotly dashboards |
| `maps/` | Interactive map visualizations | Folium/Leaflet maps |
| `three_d/` | 3D flood visualizations | VTK/WebGL 3D models |

**Visualization Pipeline:**
```
Flood Simulation Array
        │
        ├──▶ 2D Heatmap (Matplotlib) → PNG
        │
        ├──▶ GeoTIFF Export → Geospatial data
        │
        ├──▶ Interactive Dashboard → Plotly/Dash
        │
        └──▶ 3D Visualization → Three.js/VTK
```

---

### 3.6 Configuration Module (`configs/`)

**config.py** - Centralized configuration management

**Current Settings:**
```python
CRS = "EPSG:4326"          # WGS84 coordinate system

PATHS = {
    "dem": "data/raw/dem/",
    "osm": "data/raw/osm/",
    "weather": "data/raw/weather/",
    "output": "data/processed/"
}
```

**Expandable for:**
- Rainfall parameters
- Simulation timesteps
- ML model hyperparameters
- Visualization thresholds
- Database credentials

---

## 4. Data Flow & Processing Pipeline

### 4.1 Complete Execution Flow (`run_pipeline.py`)

```python
Step 1: Load DEM
  └─ Input: city_dem.tif (GeoTIFF)
     Output: (dem_array, transform, crs)

Step 2: Clean DEM
  └─ Remove NaN, normalize 0-1
     Output: dem_clean (array)

Step 3: Calculate Slope
  └─ Compute gradient with downsampling
     Output: slope (array)

Step 4: Create Feature Grid
  └─ Generate spatial grid with features
     Output: DataFrame (row, col, elevation, slope)

Step 5: Save Features
  └─ Persist to CSV
     Output: flood_features.csv (10K-100K rows)

Step 6: Train ML Model
  └─ RandomForest on 10% sampled data
     Output: flood_model.pkl (model weights)

Step 7: Plot Flood Map
  └─ Visualization from feature CSV
     Output: flood_map.png

Step 8: Simulate Flood
  └─ Cellular automata water flow (20 steps)
     Output: flood_depth_array (same shape as DEM)

Step 9: Export GeoTIFF
  └─ Save simulation with georeferencing
     Output: flood_map.tif (GeoTIFF format)

Step 10: Visualize Simulation
  └─ Display flood depth heatmap
     Output: Matplotlib window
```

---

## 5. Data Structures & Formats

### 5.1 Key Data Types

| Data Structure | Format | Dimensions | Usage |
|---|---|---|---|
| DEM | GeoTIFF | 256×256 to 2048×2048 | Elevation grid |
| Slope | NumPy array | Same as DEM | Gradient analysis |
| Features | CSV | N_rows × 4 cols | ML training |
| Water Depth | NumPy array | Same as DEM | Flood simulation |
| Model | Pickle | Binary | Trained RandomForest |

### 5.2 Feature CSV Schema

```csv
row,col,elevation,slope
0,0,0.245,0.012
0,1,0.248,0.015
...
100,100,0.512,0.034
```

### 5.3 GeoTIFF Format

**Stored Attributes:**
- Array: 2D flood depth raster
- Transform: Affine transformation (pixel coordinates → lat/lon)
- CRS: Coordinate reference system (EPSG:4326)
- Metadata: Min/max values, nodata value, data type

---

## 6. Technology Stack

### Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | Latest | Numerical computing, array operations |
| `pandas` | Latest | Data manipulation, feature engineering |
| `rasterio` | Latest | GeoTIFF read/write, geospatial I/O |
| `scikit-learn` | Latest | Machine learning (RandomForest) |
| `geopandas` | Latest | GIS vector data processing |
| `matplotlib` | Latest | 2D visualization |
| `shapely` | Latest | Geometric operations |

### Optional Libraries (for enhanced features)

| Library | Purpose |
|---------|---------|
| `folium` | Interactive web maps |
| `plotly` / `dash` | Interactive dashboards |
| `pyvista` / `vtk` | 3D visualization |
| `osgeo` / `gdal` | Advanced GIS operations |

---

## 7. Processing Workflows

### Workflow 1: Full Pipeline Execution

```
python run_pipeline.py

Time Complexity: O(n × m) where n×m is DEM grid size
Space Complexity: O(n × m) for all arrays in memory
Typical Runtime: 2-10 minutes (depending on raster size)
```

### Workflow 2: Data Ingestion Only

```
python data_ingestion/load_dem.py
python data_ingestion/load_osm.py
python data_ingestion/load_weather.py
→ Outputs: Raw data in data/raw/
```

### Workflow 3: Preprocessing Only

```
python preprocessing/dem_processing.py
python preprocessing/slope_calculation.py
python preprocessing/building_processing.py
→ Outputs: Cleaned data ready for ML
```

### Workflow 4: Training & Inference

```
python ml/datasets/create_features.py
python ml/datasets/label_generator.py
python ml/training/train_flood_model.py
python ml/inference/predict_flood.py
→ Outputs: Model predictions on new regions
```

### Workflow 5: Simulation & Visualization

```
# Simulate flood with custom parameters
simulate_flood(dem, rainfall=0.10, steps=30)

# Export results
export_flood_geotiff(flood_array, "output.tif", transform)

# Visualize
plot_flood_map(features_csv)
```

---

## 8. Key Algorithms & Equations

### 8.1 DEM Normalization

$$\text{DEM}_{\text{norm}} = \frac{\text{DEM} - \text{min}(\text{DEM})}{\text{max}(\text{DEM}) - \text{min}(\text{DEM})}$$

### 8.2 Slope Computation

$$\text{slope} = \sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}$$

### 8.3 Water Flow Model

$$\text{flow}_{i \to j} = \frac{(H_i - H_j) \times k}{4}$$

Where:
- $H_i = \text{elevation}_i + \text{water\_depth}_i$ (total height at cell i)
- $k = 0.25$ (distribution factor across 4 neighbors)
- $\text{flow\_rate} = 0.2$ (percentage of flow per iteration)

### 8.4 RandomForest Prediction

$$\text{flood\_probability} = \frac{1}{n\_trees} \sum_{t=1}^{n\_trees} \text{predict}(t)$$

Trained on features: `[elevation, slope]`

---

## 9. Input/Output Specifications

### Input Data Requirements

**DEM (Digital Elevation Model):**
- Format: GeoTIFF (.tif)
- Projection: EPSG:4326 (WGS84) or specified in metadata
- Data type: Float32 or Float64
- No data value: NaN or specified nodata

**OSM Data:**
- Format: GeoPackage, Shapefile, or API queries
- Geometries: Polygon (buildings), LineString (roads)
- Attributes: Name, height, building type

**Weather Data:**
- Format: CSV with columns (date, temperature, precipitation, wind_speed)
- Historical records for training labels

### Output Deliverables

**Flood Features CSV:**
- Location: `data/processed/features/flood_features.csv`
- Rows: ~10,000 (depending on stride)
- Columns: row, col, elevation, slope, [optional: flood_label]

**Trained Model:**
- Location: `ml/models/flood_model.pkl`
- Size: 10-100 MB
- Format: Python pickle (joblib)

**Flood Visualizations:**
- PNG: `data/processed/flood_map.png` (matplotlib export)
- GeoTIFF: `data/processed/flood_map.tif` (geospatial format)
- Interactive: `visualization/dashboards/flood_dashboard.html`

---

## 10. Performance Considerations

### Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Load DEM | O(n) | O(n) | n = pixel count |
| DEM normalization | O(n) | O(1) | In-place possible |
| Slope calculation | O(n) | O(n) | Uses gradient |
| Feature grid creation | O(n/s²) | O(n/s²) | s = stride factor |
| Model training | O(n log n) | O(n) | RandomForest |
| Flood simulation | O(n × steps) | O(n) | 20 iterations default |

### Optimization Strategies

1. **Downsampling**: Use stride parameter in `calculate_slope()` (stride=5 reduces 25x)
2. **Data Sampling**: `train_flood_model()` uses only 10% of data
3. **Vectorization**: NumPy operations instead of loops
4. **Parallel Processing**: `n_jobs=-1` in RandomForest
5. **Memory Mapping**: For very large DEMs, use rasterio windowed reading

---

## 11. Deployment & Scalability

### Current State (Standalone Script)
- **Execution**: Python command line (`python run_pipeline.py`)
- **Scale**: Single DEM dataset per run
- **Storage**: Local file system

### Scalability Options

**Option 1: Batch Processing**
```python
# Process multiple DEMs in sequence
for dem_file in dem_files:
    run_pipeline(dem_file)
```

**Option 2: Cloud Deployment**
- **AWS**: Lambda + S3 (serverless)
- **Azure**: Azure Batch + Blob Storage
- **GCP**: Cloud Functions + GCS
- Use windowed processing for large rasters

**Option 3: Web Service**
- Flask/FastAPI REST API
- Accept DEM upload → Return flood predictions
- Real-time queries with cached models

**Option 4: Database Integration**
- PostGIS for geospatial queries
- Store features & predictions in PostgreSQL
- Support temporal analysis (flood history)

---

## 12. Future Enhancements

### Planned Features
- [ ] Real-time weather data integration
- [ ] Hydrodynamic shallow-water equation solver
- [ ] Deep learning models (CNN for spatial patterns)
- [ ] Ensemble methods (combine ML + physics-based)
- [ ] Web API for predictions
- [ ] Interactive 3D flood visualization
- [ ] Mobile app for field data collection
- [ ] Damage assessment module
- [ ] Optimization for extreme rainfall events

### Research Directions
- Climate change scenario modeling
- Urban growth impact analysis
- Socioeconomic vulnerability mapping
- Early warning system integration
- Evacuation route optimization

---

## 13. References & Standards

### Geospatial Standards
- **OGC WCS** (Web Coverage Service) - Raster data
- **OGC WFS** (Web Feature Service) - Vector data
- **EPSG:4326** - WGS84 projection

### Data Formats
- **GeoTIFF** - Georeferenced rasters (GDAL/Rasterio)
- **Shapefile/GeoPackage** - Vector geometries (GDAL)
- **NetCDF** - Climate model outputs

### ML Standards
- **scikit-learn** conventions
- **GDPR** compliance for location data
- **Open-source** licensing (check dependencies)

---

## 14. Quick Start Guide

### Installation
```bash
git clone https://github.com/sameersam648/flood_digital_twin.git
cd flood_digital_twin
pip install -r requirements.txt
```

### Running the Full Pipeline
```bash
python run_pipeline.py
```

### Output Files
```
data/processed/
  ├── features/
  │   └── flood_features.csv
  ├── flood_map.png
  └── flood_map.tif

ml/models/
  └── flood_model.pkl
```

### Sample Test Data
- Place test DEM at: `data/raw/dem/city_dem.tif`
- Place weather CSV at: `data/raw/weather/weather.csv`
- Place OSM buildings at: `data/raw/osm/buildings.shp`

---

**Last Updated:** 2026-02-10  
**Project Author:** [sameersam648](https://github.com/sameersam648)  
**Status:** Active Development
