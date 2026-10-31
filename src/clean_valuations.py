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


def assign_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xác định season từ valuation_date theo season bóng đá châu Âu.
    - Tháng 7 đến tháng 12: Season = năm hiện tại
    - Tháng 1 đến tháng 6: Season = năm hiện tại - 1
    Ví dụ: season 2022 = từ 01/07/2022 đến 30/06/2023.
    """
    df = df.copy()
    val_date = pd.to_datetime(df["valuation_date"], errors="coerce")
    is_second_half = val_date.dt.month >= 7
    df["season"] = val_date.dt.year.where(is_second_half, val_date.dt.year - 1)
    return df


def clean_valuations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Các bước làm sạch:
    - Đổi tên cột date thành valuation_date
    - Xử lý player_id và valuation_date
    - Xử lý missing values trong market_value
    - Xử lý duplicate (player_id, valuation_date)
    """
    df = df.copy()

    # Chuẩn hóa valuation_date đồng thời giữ lại cột date để tương thích pipeline build_player_season
    if "date" in df.columns:
        df["valuation_date"] = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = df["valuation_date"]
    elif "valuation_date" in df.columns:
        df["valuation_date"] = pd.to_datetime(df["valuation_date"], errors="coerce")
        df["date"] = df["valuation_date"]

    # Xử lí player_id và valuation_date
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df = df.dropna(subset=["player_id"])
    df["player_id"] = df["player_id"].astype(int)

    df = df.dropna(subset=["valuation_date"])
    df = df.drop_duplicates(subset=["player_id", "valuation_date"])

    # Xử lí giá trị chuyển nhượng
    df["market_value_in_eur"] = pd.to_numeric(df["market_value_in_eur"], errors="coerce")
    df = df.dropna(subset=["market_value_in_eur"])
    df = df[df["market_value_in_eur"] > 0]

    # Giữ lại các cột hữu ích (bao gồm cả date và valuation_date)
    keep_cols = [
        "player_id",
        "date",
        "valuation_date",
        "market_value_in_eur",
        "current_club_name",
        "current_club_id",
        "player_club_domestic_competition_id",
    ]
    cols_to_use = [col for col in keep_cols if col in df.columns]
    return df[cols_to_use].reset_index(drop=True)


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
