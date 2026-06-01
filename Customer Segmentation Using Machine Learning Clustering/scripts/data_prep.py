import numpy as np
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
INPUT_CSV = DATA_DIR / "mall_customers.csv"
OUTPUT_CSV = DATA_DIR / "mall_customers_clean.csv"


def parse_inr(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).replace("₹", "").replace(",", "").strip())


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    df["Annual Income INR"] = df["Annual Income"].apply(parse_inr)
    df = df.drop(columns=["Annual Income"])
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved cleaned dataset to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
