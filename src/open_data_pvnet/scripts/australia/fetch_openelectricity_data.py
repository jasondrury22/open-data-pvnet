import os
from dotenv import load_dotenv

load_dotenv()
import logging
import pandas as pd
import xarray as xr
import numpy as np
from typing import Optional

from openelectricity import OEClient
from openelectricity.types import DataMetric, UnitFueltechType

logger = logging.getLogger(__name__)

# Approximate centroid lat/lon for each NEM/WEM region
REGION_COORDS = {
    "NSW1": (-32.0, 147.0),
    "QLD1": (-22.0, 144.0),
    "SA1":  (-30.0, 135.5),
    "TAS1": (-42.0, 146.5),
    "VIC1": (-37.0, 144.5),
    "WEM":  (-25.0, 122.0),
}

# Stable integer IDs for each region (location_id must be int per OCF spec)
REGION_IDS = {
    "NSW1": 1,
    "QLD1": 2,
    "SA1":  3,
    "TAS1": 4,
    "VIC1": 5,
    "WEM":  6,
}

SOLAR_FUELTECHS = [UnitFueltechType.SOLAR_UTILITY, UnitFueltechType.SOLAR_ROOFTOP]


class OpenElectricityData:
    """
    Fetches regional solar generation data from the Open Electricity API
    and exports it as an OCF-compliant Zarr dataset.

    OCF Generation Data Schema:
      Dimensions:      (time_utc, location_id)
      Data variables:  generation_mw float32, capacity_mwp float32
      Coordinates:     time_utc datetime64[ns], location_id int,
                       latitude float, longitude float

    Note: The COMMUNITY plan only supports get_network_data without custom
    date ranges. Per-facility data requires a paid plan.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENELECTRICITY_API_KEY")
        if not self.api_key:
            logger.warning("OPENELECTRICITY_API_KEY is not set.")

    def _get_region_capacity(self, client: OEClient, network_code: str) -> dict[str, float]:
        """Return total registered solar capacity (MW) per network region."""
        from collections import defaultdict
        region_cap: dict = defaultdict(float)
        try:
            r = client.get_facilities(
                network_id=[network_code],
                fueltech_id=SOLAR_FUELTECHS,
            )
            for facility in r.data:
                for unit in facility.units:
                    ft = str(unit.fueltech_id.value if hasattr(unit.fueltech_id, "value") else unit.fueltech_id)
                    if "solar" in ft and unit.capacity_registered:
                        region_cap[facility.network_region] += unit.capacity_registered
        except Exception as e:
            logger.warning(f"Could not fetch capacity data: {e}")
        return dict(region_cap)

    def export_ocf_zarr(
        self,
        network_code: str = "NEM",
        interval: str = "1h",
        filename: str = "au_solar_generation.zarr",
    ) -> Optional[xr.Dataset]:
        """
        Fetches regional solar generation and saves an OCF-compliant Zarr file.

        The community API plan does not support custom date ranges or per-facility
        data — this method fetches the default rolling window the API provides.

        Args:
            network_code: 'NEM' or 'WEM'
            interval: one of '1h', '1d', '7d', '1M' etc.
            filename: output Zarr path

        Returns:
            xr.Dataset or None on failure
        """
        try:
            with OEClient(api_key=self.api_key) as client:
                logger.info(f"Fetching {interval} solar data for {network_code}...")

                # --- 1. Capacity per region (from facility metadata) ---
                region_capacity = self._get_region_capacity(client, network_code)
                logger.info(f"Region capacities (MW): {region_capacity}")

                # --- 2. Generation time-series ---
                response = client.get_network_data(
                    network_code=network_code,
                    metrics=[DataMetric.POWER],
                    interval=interval,
                    fueltech=SOLAR_FUELTECHS,
                    primary_grouping="network_region",
                )

                if not response.data:
                    logger.error("No data returned from API.")
                    return None

                # response.data -> List[NetworkTimeSeries]
                # Each has .results -> List of per-region series
                # result name like "power_NSW1|solar_utility", .data is list of (datetime, float)
                region_frames = []
                for network_ts in response.data:
                    for result in network_ts.results:
                        result_dict = result.model_dump()
                        raw_name = result_dict.get("name", "")
                        region = raw_name.split("_", 1)[-1].split("|")[0] if raw_name else "UNKNOWN"
                        rows = [
                            {"time_utc": pt[0], "generation_mw": pt[1]}
                            for pt in result_dict.get("data", [])
                        ]
                        if not rows:
                            continue
                        df = pd.DataFrame(rows)
                        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
                        df["region"] = region
                        region_frames.append(df)

                if not region_frames:
                    logger.error("No usable timeseries data found.")
                    return None

                logger.info(f"Got {len(region_frames)} region/fueltech series.")
                combined = pd.concat(region_frames, ignore_index=True)

                # Sum solar_utility + solar_rooftop per region per timestep
                pivot = combined.pivot_table(
                    index="time_utc",
                    columns="region",
                    values="generation_mw",
                    aggfunc="sum",
                ).fillna(0.0)

                regions = [str(r) for r in pivot.columns]
                time_coords = pivot.index

                loc_ids = np.array([REGION_IDS.get(r, 0) for r in regions], dtype=np.int32)
                lats = np.array([REGION_COORDS.get(r, (0.0, 0.0))[0] for r in regions], dtype=np.float32)
                lons = np.array([REGION_COORDS.get(r, (0.0, 0.0))[1] for r in regions], dtype=np.float32)
                caps = np.array([region_capacity.get(r, 0.0) for r in regions], dtype=np.float32)

                # capacity_mwp is constant over time — broadcast to (time_utc, location_id)
                n_times = len(time_coords)
                capacity_2d = np.tile(caps, (n_times, 1)).astype(np.float32)

                # --- 3. Build OCF-compliant xarray Dataset ---
                ds = xr.Dataset(
                    data_vars={
                        "generation_mw": (
                            ["time_utc", "location_id"],
                            pivot.values.astype(np.float32),
                        ),
                        "capacity_mwp": (
                            ["time_utc", "location_id"],
                            capacity_2d,
                        ),
                    },
                    coords={
                        "time_utc": time_coords.values.astype("datetime64[ns]"),
                        "location_id": loc_ids,
                        "latitude": (["location_id"], lats),
                        "longitude": (["location_id"], lons),
                    },
                )

                logger.info(f"Saving dataset to {filename}...")
                ds.to_zarr(filename, mode="w")
                logger.info("Successfully created OCF Zarr archive.")
                return ds

        except Exception as e:
            logger.exception(f"Error building OCF Zarr: {e}")
            return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    au_data = OpenElectricityData()
    dataset = au_data.export_ocf_zarr(network_code="NEM", interval="1h")

    if dataset is not None:
        print("\n=== OCF Schema Validation ===")
        print(dataset)
