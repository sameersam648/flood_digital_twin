import rasterio

def load_dem(dem_path):
    """
    Load DEM GeoTIFF file
    """
    with rasterio.open(dem_path) as src:
        dem = src.read(1)          # elevation values
        transform = src.transform  # affine transform
        crs = src.crs              # coordinate reference system

    return dem, transform, crs
