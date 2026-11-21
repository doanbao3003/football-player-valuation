"""Tiền xử lý lịch sử định giá. Phụ trách: Phát."""

from pathlib import Path

import pandas as pd


def load_valuations(path: str | Path) -> pd.DataFrame:
    """Đọc player_valuations.csv."""
    return pd.read_csv(path)


def assign_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xác định season từ valuation_date theo season bóng đá châu Âu.
    - Tháng 7 đến tháng 12: Season = năm hiện tại
    - Tháng 1 đến tháng 6: Season = năm hiện tại - 1
    Ví dụ: season 2022 = từ 01/07/2022 đến 30/06/2023.
    """
    df = df.copy()
    val_date = pd.to_datetime(df["valuation_date"], format="mixed", errors="coerce")
    is_second_half = val_date.dt.month >= 7
    df["season"] = val_date.dt.year.where(is_second_half, val_date.dt.year - 1).astype("Int64")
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

    date_col = "date" if "date" in df else "valuation_date"
    df["valuation_date"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce").dt.normalize()
    df["date"] = df["valuation_date"]

    keys = pd.to_numeric(df["player_id"], errors="coerce")
    values = pd.to_numeric(df["market_value_in_eur"], errors="coerce")
    valid_key = keys.gt(0) & keys.lt(2**63) & keys.eq(keys.round())
    valid_row = valid_key & df["valuation_date"].notna() & values.gt(0) & values.lt(float("inf"))
    df = df.loc[valid_row].copy()
    df["player_id"] = keys.loc[valid_row].astype("int64")
    df["market_value_in_eur"] = values.loc[valid_row]
    df = df.drop_duplicates(subset=["player_id", "valuation_date"])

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
    data_dir = Path(__file__).resolve().parents[1] / "data"
    raw_path = data_dir / "raw" / "player_valuations.csv"
    out_path = data_dir / "processed" / "valuations_clean.csv"

    df = load_valuations(raw_path)
    print(f"[valuations] Rows loaded: {len(df)}")

    df_clean = clean_valuations(df)
    df_clean = assign_season(df_clean)
    print(f"[valuations] Rows after cleaning: {len(df_clean)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_clean.to_csv(out_path, index=False)
    print(f"[valuations] Saved to {out_path}")


if __name__ == "__main__":
    main()
