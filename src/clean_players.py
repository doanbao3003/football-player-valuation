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
    Các bước làm sạch:
    - Xử lý missing values
    - Xử lý duplicate
    - Chuẩn hóa kiểu dữ liệu
    - Chuẩn hóa cột position
    - Chuẩn hóa cột age
    """
    df = df.copy()
    # Xử lí id
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df = df.dropna(subset=["player_id"])
    df["player_id"] = df["player_id"].astype(int)
    df = df.drop_duplicates(subset=["player_id"])

    # Xử lí ngày tháng
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    df["contract_expiration_date"] = pd.to_datetime(df["contract_expiration_date"], errors="coerce")

    # Xử lí chuỗi
    df["name"] = df["name"].fillna("Unknown").str.strip().str.title()
    df["position"] = df["position"].fillna("Unknown").str.strip().str.title()
    df["sub_position"] = df["sub_position"].fillna("Unknown").str.strip().str.title()
    df["foot"] = df["foot"].fillna("Unknown").str.strip().str.title()
    df["country_of_citizenship"] = df["country_of_citizenship"].fillna("Unknown").str.strip().str.title()

    # Xử lí số
    number_cols = ["height_in_cm", "market_value_in_eur", "highest_market_value_in_eur"]
    for col in number_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Xử lí cột age
    current_year = pd.Timestamp.now().year
    df["age"] = current_year - df["date_of_birth"].dt.year

    # Giữ các cột cần thiết
    keep_cols = [
        "player_id",
        "name",
        "date_of_birth",
        "age",
        "position",
        "sub_position",
        "foot",
        "height_in_cm",
        "country_of_citizenship",
        "current_club_id",
        "market_value_in_eur",
        "highest_market_value_in_eur",
    ]

    cols_to_use = [col for col in keep_cols if col in df.columns]
    return df[cols_to_use].reset_index(drop=True)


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
