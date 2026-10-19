"""
clean_valuations.py
-------------------
Tiền xử lý player_valuations.csv.

Phụ trách: Phát

Công việc:
- Kiểm tra missing values, duplicate, datatype, player_id.
- Chuẩn hóa: market_value, valuation_date.
- Xác định cách quy đổi valuation về season.
- Output: data/processed/valuations_clean.csv
"""

import pandas as pd


def load_valuations(path: str) -> pd.DataFrame:
    """Đọc player_valuations.csv."""
    df = pd.read_csv(path)
    return df


def clean_valuations(df: pd.DataFrame) -> pd.DataFrame:
    """
    TODO: Thêm các bước làm sạch:
    - Xử lý missing values trong market_value
    - Xử lý duplicate (player_id, valuation_date)
    - Parse valuation_date sang datetime
    - Quy đổi valuation_date → season
    """
    return df


def assign_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    TODO: Xác định season từ valuation_date.
    Ví dụ: season 2022 = từ 01/07/2022 đến 30/06/2023.
    """
    return df


def main():
    raw_path = "data/raw/player_valuations.csv"
    out_path = "data/processed/valuations_clean.csv"

    df = load_valuations(raw_path)
    print(f"[valuations] Rows loaded: {len(df)}")

    df_clean = clean_valuations(df)
    df_clean = assign_season(df_clean)
    print(f"[valuations] Rows after cleaning: {len(df_clean)}")

    df_clean.to_csv(out_path, index=False)
    print(f"[valuations] Saved to {out_path}")


if __name__ == "__main__":
    main()
