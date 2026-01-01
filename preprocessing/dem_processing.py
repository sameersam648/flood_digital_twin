import numpy as np
import rasterio

def clean_and_normalize_dem(dem):
    """
    Cleans and normalizes DEM values between 0 and 1
    """

    # Replace invalid values
    dem = np.nan_to_num(dem, nan=0.0)

    # Remove negative elevations (optional but safe)
    dem[dem < 0] = 0

    # Normalize
    min_val = dem.min()
    max_val = dem.max()

    if max_val - min_val == 0:
        raise ValueError("DEM has no elevation variation.")

    dem_norm = (dem - min_val) / (max_val - min_val)

    return dem_norm
