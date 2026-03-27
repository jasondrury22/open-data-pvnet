import xarray as xr
import matplotlib.pyplot as plt
import os


def verify_solar_data(zarr_path: str = "au_solar_generation.zarr"):
    if not os.path.exists(zarr_path):
        print(f"Error: Could not find Zarr file at '{zarr_path}'")
        return

    print(f"Loading dataset from {zarr_path}...\n")

    # Load the Zarr file
    ds = xr.open_zarr(zarr_path)

    # Dynamically find all regions in the file
    available_regions = ds.location_id.values.tolist()
    print(f"Regions successfully found in this dataset: {available_regions}")

    # Create the plot
    plt.figure(figsize=(12, 6))

    # Loop through whatever regions exist and plot them on the same chart
    for region in available_regions:
        print(f"Region ID: {region}")
        region_data = ds.sel(location_id=region)
        region_data.generation_mw.plot(label=region, linewidth=2.0)

    # Format the chart
    plt.title("Regional Solar Generation (MW)", fontsize=14, fontweight="bold")
    plt.xlabel("Time (UTC)", fontsize=12)
    plt.ylabel("Generation (MW)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)

    # Add a legend to tell the lines apart
    plt.legend(title="Region ID", loc="upper right")
    plt.tight_layout()

    # Display the plot
    plt.show()


if __name__ == "__main__":
    verify_solar_data()