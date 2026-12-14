# Section 5 - cost of moving one empty car from zone i to zone z (in miles).
# We use the straight line distance between the centers of the two zones.
# The zone shapes come from TLC's taxi_zones.zip. Its coordinates are in feet
# (NY State Plane), so feet / 5280 = miles, no map projection needed.

import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

N_ZONES = 263

# ONE place that says where taxi_zones.zip is, so run.py (saved results) and dashboard.py
# always use the same distances. default = repo root, or set PANEL_DIR
REPO = Path(__file__).resolve().parents[2]
ZONES_ZIP = Path(os.environ.get("PANEL_DIR", REPO)) / "taxi_zones.zip"


def zone_centers(zip_path):
    # read the shapefile inside taxi_zones.zip and get a center point for every zone
    import shapefile  # this is the "pyshp" package

    folder = Path(zip_path).with_suffix("")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
    shp = next(folder.rglob("*.shp"))
    reader = shapefile.Reader(str(shp))
    fields = [f[0] for f in reader.fields[1:]]

    xy = np.full((N_ZONES, 2), np.nan)
    for rec, shape in zip(reader.records(), reader.shapes()):
        zone = int(dict(zip(fields, rec))["LocationID"])
        pts = np.asarray(shape.points)
        # center = average of the outline points. not perfect but fine for distances
        xy[zone - 1] = pts.mean(axis=0)
    return pd.DataFrame(xy, columns=["x_ft", "y_ft"], index=pd.RangeIndex(1, N_ZONES + 1, name="zone"))


def distance_miles(centers):
    # distance between every pair of centers (pythagoras), feet -> miles
    xy = centers[["x_ft", "y_ft"]].to_numpy()
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)) / 5280
    # if a zone has no shape, treat it as very far away so no car goes there
    return np.nan_to_num(d, nan=np.nanmax(d))


def borough_fallback(zone_borough):
    # ROUGH stand-in only for when taxi_zones.zip is missing:
    # 0 miles inside the zone, 2 miles inside the same borough, 8 miles across boroughs
    b = zone_borough.sort_index().to_numpy()
    c = np.where(b[:, None] == b[None, :], 2.0, 8.0)
    np.fill_diagonal(c, 0.0)
    return c


def cost_matrix(zone_borough, zip_path=ZONES_ZIP):
    # returns (263 x 263 miles table, a note saying which version we used)
    # row = zone the car leaves from, column = zone it goes to
    if zip_path and Path(zip_path).is_file():
        return distance_miles(zone_centers(zip_path)), "distance between zone centers"
    return borough_fallback(zone_borough), "ROUGH borough stand-in (no taxi_zones.zip)"
