import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_flood_map(csv_path):
    df = pd.read_csv(csv_path)

    rows = int(df["row"].max()) + 1
    cols = int(df["col"].max()) + 1

    grid = np.zeros((rows, cols))
    grid[df["row"], df["col"]] = df["elevation"]

    plt.figure(figsize=(10, 8))
    plt.imshow(grid, cmap="Blues")
    plt.colorbar(label="Flood Intensity")
    plt.title("Flood Prediction Map")

    # SAVE instead of SHOW
    plt.savefig("data/processed/flood_map.png", dpi=200)
    plt.close()

    print("✅ Flood map saved to data/processed/flood_map.png")
