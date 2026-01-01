from configs.config import PATHS
from data_ingestion.load_dem import load_dem
from preprocessing.dem_processing import clean_and_normalize_dem
from preprocessing.slope_calculation import calculate_slope
from ml.datasets.create_features import create_feature_grid
from ml.datasets.save_features import save_features
from ml.training.train_flood_model import train_flood_model
from visualization.plot_flood_map import plot_flood_map
from visualization.export_flood_geotiff import export_flood_geotiff
from simulation.flood_simulation import simulate_flood
import matplotlib.pyplot as plt



# -------------------------------
# 1. Load DEM
# -------------------------------
dem, transform, crs = load_dem(PATHS["dem"] + "city_dem.tif")

# -------------------------------
# 2. Clean DEM
# -------------------------------
dem_clean = clean_and_normalize_dem(dem)

# -------------------------------
# 3. Compute slope
# -------------------------------
slope = calculate_slope(dem_clean)

# -------------------------------
# 4. Create feature table
# -------------------------------
df_features = create_feature_grid(dem_clean, slope)

# -------------------------------
# 5. Save features
# -------------------------------
save_features(df_features)

# -------------------------------
# 6. Train ML model
# -------------------------------
train_flood_model(
    "data/processed/features/flood_features.csv",
    "ml/models/flood_model.pkl"
)

# -------------------------------
# 7. Visualize flood map
# -------------------------------
plot_flood_map("data/processed/features/flood_features.csv")

print("✅ PIPELINE COMPLETED SUCCESSFULLY")

# -------------------------------
# 8. Simulate flood
# -------------------------------
print("🌊 Starting flood simulation...")
flood_sim = simulate_flood(dem_clean, rainfall=0.05)
print(f"✅ Flood simulation complete. Type: {type(flood_sim)}, Shape: {flood_sim.shape}")

# -------------------------------
# 9. Export flood simulation as GeoTIFF
# -------------------------------
print("💾 Exporting flood simulation to GeoTIFF...")
export_flood_geotiff(
    flood_sim,               # numpy array
    "data/processed/flood_map.tif",
    transform
)

# -------------------------------
# 10. Visualize flood simulation
# -------------------------------
plt.figure(figsize=(10, 8))
plt.imshow(flood_sim, cmap="Blues")
plt.colorbar(label="Flood Depth")
plt.title("Flood Simulation Result")
plt.show()

