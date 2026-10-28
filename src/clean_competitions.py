"""
clean_competitions.py
---------------------
Tiền xử lý và chuẩn hóa competitions.csv.

Phụ trách: Bảo (Giai đoạn 1)

Nhiệm vụ:
- Kiểm tra missing values, duplicates trên competition_id (PK).
- Xử lý khuyết: 12 giải cúp quốc tế / liên đoàn thiếu country_name -> điền 'International'.
- Tạo các trường chuẩn hóa phục vụ phân tích Q3 (Competition / League) và ML (Q6):
    + is_top_5_league: boolean (GB1, ES1, IT1, L1, FR1)
    + tier_group: phân loại cấp độ giải đấu (top_5_european, other_first_tier, cup_competition, national_team, other)
- Output: data/processed/competitions_clean.csv
"""

import sys
import pandas as pd
import numpy as np

# Đảm bảo UTF-8 khi chạy trên terminal Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

RAW_PATH = "data/raw/competitions.csv"
OUT_PATH = "data/processed/competitions_clean.csv"

# Danh sách Top 5 giải VĐQG hàng đầu châu Âu
TOP_5_LEAGUE_IDS = {"GB1", "ES1", "IT1", "L1", "FR1"}


def load_competitions(path: str = RAW_PATH) -> pd.DataFrame:
    """Đọc dữ liệu raw competitions.csv."""
    df = pd.read_csv(path, low_memory=False)
    print(f"[load] competitions: {len(df):,} dòng, {df.shape[1]} cột")
    return df


def categorize_tier(row: pd.Series) -> str:
    """Phân loại nhóm giải đấu phục vụ so sánh ở Q3."""
    cid = str(row["competition_id"])
    sub = str(row.get("sub_type", ""))
    ctype = str(row.get("type", ""))

    if cid in TOP_5_LEAGUE_IDS:
        return "top_5_european"
    elif sub == "first_tier":
        return "other_first_tier"
    elif "cup" in sub or "cup" in ctype or "super_cup" in sub:
        return "cup_competition"
    elif ctype == "national_team_competition":
        return "national_team"
    else:
        return "other"


def clean_competitions(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch và làm giàu thuộc tính giải đấu."""
    n_before = len(df)

    # 1. Deduplicate trên Primary Key: competition_id
    df = df.drop_duplicates(subset=["competition_id"]).copy()
    print(f"[clean] Bỏ duplicates: {n_before - len(df):,} dòng")

    # 2. Xử lý missing values
    # country_name khuyết ở các giải đấu cấp liên đoàn / châu lục
    n_missing_country = df["country_name"].isna().sum()
    if n_missing_country > 0:
        print(f"[clean] {n_missing_country} giải đấu thiếu country_name (giải quốc tế) -> điền 'International'")
        df["country_name"] = df["country_name"].fillna("International")

    # 3. Tạo các cờ phân loại
    df["is_top_5_league"] = df["competition_id"].isin(TOP_5_LEAGUE_IDS)
    df["tier_group"] = df.apply(categorize_tier, axis=1)

    # 4. Chuẩn hóa chuỗi ký tự
    for col in ["name", "sub_type", "type", "confederation"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    print(f"[clean] Hoàn tất competitions: {len(df):,} dòng sạch")
    print(f"[clean] Phân loại tier_group:\n{df['tier_group'].value_counts().to_string()}")
    return df


def main():
    df = load_competitions(RAW_PATH)
    df_clean = clean_competitions(df)
    df_clean.to_csv(OUT_PATH, index=False)
    print(f"[save] Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
