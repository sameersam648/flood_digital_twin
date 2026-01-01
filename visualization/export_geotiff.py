import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

def export_flood_geotiff(csv_path, output_path, transform):
    df = pd.read_csv(csv_path)

    rows = int(df["row"].max()) + 1
    cols = int(df["col"].max()) + 1

    grid = np.zeros((rows, cols))
    grid[df["row"], df["col"]] = df["elevation"]

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype=grid.dtype,
        transform=transform,
    ) as dst:
        dst.write(grid, 1)

    print(f"✅ GeoTIFF saved at: {output_path}")
