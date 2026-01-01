import rasterio
import numpy as np

def export_flood_geotiff(flood_array, output_path, transform):
    """
    flood_array: numpy array (2D)
    output_path: where to save the GeoTIFF
    transform: affine transform from DEM
    """

    height, width = flood_array.shape

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=flood_array.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(flood_array, 1)

    print(f"✅ Flood map saved to {output_path}")
