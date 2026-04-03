import numpy as np

def simulate_flood(dem, rainfall, steps=20, flow_rate=0.2):
    """
    Simple cellular automata flood simulation
    dem: elevation grid
    rainfall: rainfall intensity (scalar)
    steps: number of simulation steps
    C:\Users\Admin\Desktop\projects\flood_digital_twin\simulation\flood_simulation.py
    python run_pipeline.py
    """

    water = np.zeros_like(dem)

    for _ in range(steps):
        # Add rainfall
        water += rainfall

        # Create a copy to update
        new_water = water.copy()

        for i in range(1, dem.shape[0]-1):
            for j in range(1, dem.shape[1]-1):

                center_height = dem[i, j] + water[i, j]

                # Neighbors
                neighbors = [
                    (i-1, j), (i+1, j),
                    (i, j-1), (i, j+1)
                ]

                for ni, nj in neighbors:
                    neighbor_height = dem[ni, nj] + water[ni, nj]

                    if center_height > neighbor_height:
                        flow = (center_height - neighbor_height) * 0.25
                        water[i, j] -= flow * flow_rate
                        water[ni, nj] += flow * flow_rate

        water = np.maximum(water, 0)

    return water



