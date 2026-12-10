import argparse
from pathlib import Path

import duckdb
import pandas as pd

from fleet.config import DATA_DIR, RAW_DIR


def load_demo() -> pd.DataFrame:
    path = DATA_DIR / "demo" / "hourly_demand_demo.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df

def ingest_tlc(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {raw_dir}")
    paths = [str(p).replace("'", "''") for p in files]
    union = ", ".join(f"SELECT * FROM read_parquet('{p}')" for p in paths)
    con = duckdb.connect()
    # TLC yellow taxi schema commonly includes tpep_pickup_datetime and PULocationID.
    query = f'''
        SELECT PULocationID AS zone_id,
               date_trunc('hour', tpep_pickup_datetime) AS timestamp,
               COUNT(*)::BIGINT AS demand
        FROM ({union}) trips
        WHERE tpep_pickup_datetime IS NOT NULL AND PULocationID IS NOT NULL
        GROUP BY 1, 2 ORDER BY 1, 2
    '''
    result = con.execute(query).df()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", action="store_true")
    args = parser.parse_args()
    if args.ingest:
        out = DATA_DIR / "clean" / "hourly_demand.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        ingest_tlc().to_csv(out, index=False)
        print(f"Wrote {out}")

if __name__ == "__main__":
    main()
