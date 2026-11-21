"""Tiền xử lý hồ sơ cầu thủ. Phụ trách: Phát."""

from pathlib import Path

import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-06-12")


def load_players(path: str | Path) -> pd.DataFrame:
    """Đọc players.csv."""
    return pd.read_csv(path)


def clean_players(df: pd.DataFrame, as_of: pd.Timestamp = SNAPSHOT_DATE) -> pd.DataFrame:
    """Chuẩn hóa hồ sơ, tính tuổi tròn tại ngày tham chiếu của bộ dữ liệu."""
    df = df.copy()
    keys = pd.to_numeric(df["player_id"], errors="coerce")
    valid_key = keys.gt(0) & keys.lt(2**63) & keys.eq(keys.round())
    df = df.loc[valid_key].copy()
    df["player_id"] = keys.loc[valid_key].astype("int64")
    df = df.drop_duplicates(subset="player_id")

    as_of = pd.Timestamp(as_of)
    birth = pd.to_datetime(df["date_of_birth"], format="mixed", errors="coerce")
    birth = birth.where(birth.le(as_of))
    df["date_of_birth"] = birth
    not_yet_birthday = (birth.dt.month * 100 + birth.dt.day).gt(as_of.month * 100 + as_of.day)
    df["age"] = (as_of.year - birth.dt.year - not_yet_birthday).astype("Int64")

    df["name"] = df["name"].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
    for col in ["position", "sub_position", "foot", "country_of_citizenship"]:
        values = df[col].astype("string").str.strip().str.title()
        df[col] = values.replace(["", "Missing"], pd.NA).fillna("Unknown")

    if "height_in_cm" in df:
        height = pd.to_numeric(df["height_in_cm"], errors="coerce")
        df["height_in_cm"] = height.where(height.between(140, 220))

    for col in ["market_value_in_eur", "highest_market_value_in_eur"]:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values.where(values.gt(0) & values.lt(float("inf")))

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
    data_dir = Path(__file__).resolve().parents[1] / "data"
    raw_path = data_dir / "raw" / "players.csv"
    out_path = data_dir / "processed" / "players_clean.csv"

    df = load_players(raw_path)
    print(f"[players] Rows loaded: {len(df)}")

    df_clean = clean_players(df)
    print(f"[players] Rows after cleaning: {len(df_clean)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_clean.to_csv(out_path, index=False)
    print(f"[players] Saved to {out_path}")


if __name__ == "__main__":
    main()
