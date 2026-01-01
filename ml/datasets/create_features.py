import numpy as np
import pandas as pd

def create_feature_grid(dem, slope, stride=5):
    # Downsample both arrays
    dem_small = dem[::stride, ::stride]
    slope_small = slope

    rows, cols = dem_small.shape

    # Vectorized grid
    row_idx, col_idx = np.meshgrid(
        np.arange(rows),
        np.arange(cols),
        indexing='ij'
    )

    df = pd.DataFrame({
        "row": row_idx.flatten(),
        "col": col_idx.flatten(),
        "elevation": dem_small.flatten(),
        "slope": slope_small.flatten()
    })

    return df
