import numpy as np

def calculate_slope(dem, scale=5):
    """
    Calculate slope with downsampling for performance.
    scale = how much to reduce resolution (higher = faster)
    """
    # Downsample DEM
    dem_small = dem[::scale, ::scale]

    # Compute gradient
    dz_dx, dz_dy = np.gradient(dem_small)

    slope = np.sqrt(dz_dx**2 + dz_dy**2)

    return slope
