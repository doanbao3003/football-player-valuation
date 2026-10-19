"""
clean_players.py
----------------
Tiền xử lý players.csv.

Phụ trách: Phát

Công việc:
- Kiểm tra missing values, duplicate, datatype, player_id.
- Chuẩn hóa: age, position, market_value, valuation_date.
- Xác định cách quy đổi valuation về season.
- Output: data/processed/players_clean.csv
"""

import pandas as pd


def load_players(path: str) -> pd.DataFrame:
    """Đọc players.csv."""
    df = pd.read_csv(path)
    return df


def clean_players(df: pd.DataFrame) -> pd.DataFrame:
    """
    TODO: Thêm các bước làm sạch:
    - Xử lý missing values
    - Xử lý duplicate
    - Chuẩn hóa kiểu dữ liệu
    - Chuẩn hóa cột position
    - Chuẩn hóa cột age
    """
    return df


def main():
    raw_path = "data/raw/players.csv"
    out_path = "data/processed/players_clean.csv"

    df = load_players(raw_path)
    print(f"[players] Rows loaded: {len(df)}")

    df_clean = clean_players(df)
    print(f"[players] Rows after cleaning: {len(df_clean)}")

    df_clean.to_csv(out_path, index=False)
    print(f"[players] Saved to {out_path}")


if __name__ == "__main__":
    main()
