"""Zone lookup helpers: turn LocationIDs into names and boroughs."""
import sys, pathlib, functools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
import config as C


@functools.lru_cache(maxsize=1)
def lookup() -> pd.DataFrame:
    """263 zones with name, borough and service zone, indexed by LocationID."""
    df = pd.read_csv(C.RAW / "taxi_zone_lookup.csv")
    return (df.rename(columns={"LocationID": "zone", "Zone": "zone_name",
                               "Borough": "borough"})
              [["zone", "zone_name", "borough", "service_zone"]])


def attach(df: pd.DataFrame, on: str = "zone") -> pd.DataFrame:
    """Left-join zone_name and borough onto any frame with a zone-id column."""
    lk = lookup().rename(columns={"zone": on})
    return df.merge(lk[[on, "zone_name", "borough"]], on=on, how="left")


def name(zone_id: int) -> str:
    s = lookup().loc[lookup().zone == zone_id, "zone_name"]
    return s.iloc[0] if len(s) else f"zone {zone_id}"
