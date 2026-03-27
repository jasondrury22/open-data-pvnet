# Australia Solar Generation — Open Electricity Fetcher

Fetches regional solar generation data from the [Open Electricity API](https://api.openelectricity.org.au) and saves it as an OCF-compatible Zarr dataset.

## Setup

### 1. Get an API key

Register at [openelectricity.org.au](https://openelectricity.org.au) and copy your API key.

### 2. Set the environment variable

Add to your `.env` file (or export in your shell):

```
OPENELECTRICITY_API_KEY=your_key_here
```

### 3. Install dependencies

```bash
uv sync
```

## Usage

### Run directly

```bash
uv run src/open_data_pvnet/scripts/australia/fetch_openelectricity_data.py
```

This writes `au_solar_generation.zarr` in the current directory.

### Use as a module

```python
from open_data_pvnet.scripts.australia.fetch_openelectricity_data import OpenElectricityData

au = OpenElectricityData()
ds = au.export_ocf_zarr(
    network_code="NEM",   # 'NEM' or 'WEM'
    interval="1h",        # '1h', '1d', '7d', '1M', etc.
    filename="output.zarr",
)
print(ds)
```

## Output schema

The Zarr dataset has the following structure:

```
Dimensions:  (time_utc, location_id)

Coordinates:
  time_utc     datetime64[us, UTC]   — hourly timestamps (UTC)
  location_id  str                   — NEM region code (e.g. NSW1, VIC1)
  latitude     float64               — approximate region centroid latitude
  longitude    float64               — approximate region centroid longitude

Data variables:
  generation_mw  float32  [time_utc × location_id]
                          — combined solar_utility + solar_rooftop power (MW)
```

### NEM regions

| location_id | State | Approx. centroid |
|-------------|-------|-----------------|
| NSW1 | New South Wales | -32.0, 147.0 |
| QLD1 | Queensland | -22.0, 144.0 |
| SA1 | South Australia | -30.0, 135.5 |
| TAS1 | Tasmania | -42.0, 146.5 |
| VIC1 | Victoria | -37.0, 144.5 |

## API plan limitations

The **COMMUNITY** plan (free tier) has the following restrictions:

| Feature | Community | Paid |
|---------|-----------|------|
| `get_network_data` (aggregated) | ✅ | ✅ |
| Custom `date_start` / `date_end` | ❌ | ✅ |
| `get_facility_data` (per-unit) | ❌ | ✅ |
| 5-minute interval | ❌ | ✅ |

The community plan returns a rolling ~16-day window at 1h or 1d resolution. To fetch historical data or per-facility granularity, a paid plan is required.

## Reading the output

```python
import xarray as xr

ds = xr.open_zarr("au_solar_generation.zarr")
print(ds)

# Generation for a specific region
vic_gen = ds.sel(location_id="VIC1")["generation_mw"]
print(vic_gen.to_pandas())
```
