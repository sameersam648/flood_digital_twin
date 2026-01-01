# Flood Digital Twin

A comprehensive flood simulation and prediction system using digital twin technology, machine learning, and hydrodynamic modeling to forecast and analyze flood risks.

## Table of Contents
- [Installation](#installation)
- [Use Case](#use-case)
- [Running the Pipeline](#running-the-pipeline)
- [Project Structure](#project-structure)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sameersam648/flood_digital_twin.git
   cd flood_digital_twin
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Use Case

The Flood Digital Twin system is designed for:

- **Flood Risk Assessment**: Analyze historical flood patterns and predict future flood risks in specific geographic areas
- **Urban Planning**: Help city planners understand flood-prone zones and design appropriate infrastructure
- **Disaster Management**: Provide early warning systems and evacuation planning for flood-prone communities
- **Climate Resilience**: Model the impact of climate change on flood patterns
- **Environmental Monitoring**: Track changes in topography, building structures, and natural barriers that affect flood dynamics

The system combines:
- Digital Elevation Models (DEM) for terrain analysis
- Open Street Map data for building and infrastructure information
- Historical weather data for climate pattern analysis
- Machine learning models for flood prediction
- Hydrodynamic simulations for detailed flood propagation modeling
- Cellular automata for rapid flood spread simulation

## Running the Pipeline

### Execute the Complete Pipeline

Run the main pipeline script to process data, train models, and generate flood predictions:

```bash
python run_pipeline.py
```

This will:
1. Load and process DEM (Digital Elevation Model) data
2. Fetch and process OSM (OpenStreetMap) data
3. Load weather data
4. Process building information
5. Calculate slope and other geomorphological features
6. Generate training datasets
7. Train the flood prediction model
8. Generate flood predictions and visualizations

### Run Individual Components

#### Data Ingestion
```bash
python data_ingestion/load_dem.py
python data_ingestion/load_osm.py
python data_ingestion/load_weather.py
```

#### Preprocessing
```bash
python preprocessing/dem_processing.py
python preprocessing/building_processing.py
python preprocessing/slope_calculation.py
```

#### Feature Engineering
```bash
python ml/datasets/create_features.py
python ml/datasets/label_generator.py
python ml/datasets/save_features.py
```

#### Model Training
```bash
python ml/training/train_flood_model.py
```

#### Flood Prediction
```bash
python ml/inference/predict_flood.py
```

#### Visualization
```bash
python visualization/plot_flood_map.py
python visualization/export_geotiff.py
```

## Project Structure

```
flood_digital_twin/
├── configs/              # Configuration files
├── data/
│   ├── raw/            # Raw input data (DEM, OSM, weather, historical floods)
│   └── processed/      # Processed data (features, rasters, vectors)
├── data_ingestion/     # Data loading and ingestion modules
├── ml/
│   ├── datasets/       # Feature creation and dataset preparation
│   ├── models/         # Trained model storage
│   ├── training/       # Model training scripts
│   └── inference/      # Prediction scripts
├── preprocessing/      # Data preprocessing (DEM, buildings, slopes)
├── simulation/         # Flood simulation engines (cellular automata, hydrodynamics)
├── visualization/      # Visualization and export tools
│   ├── dashboards/     # Web dashboards
│   ├── maps/          # Map generation
│   └── three_d/       # 3D visualization
├── notebooks/          # Jupyter notebooks for analysis
├── run_pipeline.py     # Main pipeline execution script
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## License

This project is open source and available for research and educational purposes.
