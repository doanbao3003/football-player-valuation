"""
clean_clubs.py
--------------
Tiền xử lý và chuẩn hóa clubs.csv.

Phụ trách: Bảo (Giai đoạn 1)

Nhiệm vụ:
- Kiểm tra missing values, duplicates trên club_id (PK).
- Phân tích và xử lý:
    + total_market_value: ghi nhận rỗng 100% trong raw data từ Transfermarkt.
    + net_transfer_record: parse chuỗi tiền tệ (+£500k, £-2.00m, +-0) thành số thực (EUR/GBP).
    + average_age: chuyển giá trị 0.0 hoặc bất thường thành NaN.
    + squad_size, foreigners_number, stadium_seats: chuẩn hóa kiểu số nguyên.
- Kiểm tra tính nhất quán với competitions:
    + Cờ has_domestic_competition (776/796 CLB khớp; 20 CLB Colombia COL1 không nằm trong competitions tracked).
    + Cờ is_top_5_league_club (CLB thuộc Top 5 giải châu Âu: GB1, ES1, IT1, L1, FR1).
- Output: data/processed/clubs_clean.csv
"""

import sys
import re
import pandas as pd
import numpy as np

# Đảm bảo UTF-8 khi chạy trên terminal Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

RAW_PATH = "data/raw/clubs.csv"
COMPS_PATH = "data/raw/competitions.csv"
OUT_PATH = "data/processed/clubs_clean.csv"

TOP_5_LEAGUE_IDS = {"GB1", "ES1", "IT1", "L1", "FR1"}


def parse_net_transfer(val) -> float:
    """Chuyển đổi chuỗi chuyển nhượng ròng (+£500k, £-2.00m, +-0) sang số thực."""
    if pd.isna(val):
        return 0.0
    val_str = str(val).strip()
    if val_str in ["+-0", "0", "-", ""]:
        return 0.0

    sign = -1.0 if "-" in val_str else 1.0
    clean_digits = re.sub(r"[^0-9.]", "", val_str)
    if not clean_digits:
        return 0.0
    try:
        num = float(clean_digits)
    except ValueError:
        return 0.0

    val_lower = val_str.lower()
    if "m" in val_lower:
        num *= 1_000_000.0
    elif "k" in val_lower or "th." in val_lower:
        num *= 1_000.0

    return sign * num


def load_clubs(path: str = RAW_PATH) -> pd.DataFrame:
    """Đọc dữ liệu raw clubs.csv."""
    df = pd.read_csv(path, low_memory=False)
    print(f"[load] clubs: {len(df):,} dòng, {df.shape[1]} cột")
    return df


def clean_clubs(df: pd.DataFrame, comps_path: str = COMPS_PATH) -> pd.DataFrame:
    """Làm sạch và làm giàu thuộc tính câu lạc bộ."""
    n_before = len(df)

    # 1. Deduplicate trên Primary Key: club_id
    df = df.drop_duplicates(subset=["club_id"]).copy()
    print(f"[clean] Bỏ duplicates: {n_before - len(df):,} dòng")

    # 2. Xử lý missing & kiểu dữ liệu
    # average_age: 0.0 là phi thực tế đối với độ tuổi trung bình đội hình -> chuyển sang NaN
    df["average_age"] = pd.to_numeric(df["average_age"], errors="coerce")
    df.loc[df["average_age"] <= 0, "average_age"] = np.nan

    # Parse net_transfer_record
    df["net_transfer_record_numeric"] = df["net_transfer_record"].apply(parse_net_transfer)

    # Ép kiểu các cột số nguyên
    int_cols = ["squad_size", "foreigners_number", "national_team_players", "stadium_seats", "last_season"]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # 3. Liên kết với competitions
    try:
        comps = pd.read_csv(comps_path, low_memory=False)
        valid_comp_ids = set(comps["competition_id"].dropna().unique())
        df["has_domestic_competition"] = df["domestic_competition_id"].isin(valid_comp_ids)
        n_unmatched_comps = (~df["has_domestic_competition"]).sum()
        print(f"[clean] Khớp domestic_competition_id: {len(df) - n_unmatched_comps}/{len(df)} CLB "
              f"({n_unmatched_comps} CLB ngoại lệ thuộc giải COL1)")
    except Exception as e:
        print(f"[clean] Không thể đọc competitions: {e}")
        df["has_domestic_competition"] = True

    # Cờ CLB thuộc Top 5 giải châu Âu
    df["is_top_5_league_club"] = df["domestic_competition_id"].isin(TOP_5_LEAGUE_IDS)

    # 4. Chuẩn hóa chuỗi ký tự
    for col in ["name", "stadium_name", "domestic_competition_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    print(f"[clean] Hoàn tất clubs: {len(df):,} dòng sạch (CLB Top 5: {df['is_top_5_league_club'].sum()})")
    return df


def main():
    df = load_clubs(RAW_PATH)
    df_clean = clean_clubs(df, COMPS_PATH)
    df_clean.to_csv(OUT_PATH, index=False)
    print(f"[save] Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
