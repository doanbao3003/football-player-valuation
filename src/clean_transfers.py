"""
clean_transfers.py
------------------
Tiền xử lý transfers.csv.

Phụ trách: Thoại

Công việc:
- Kiểm tra: player_id, transfer_date, old_club, new_club, transfer_fee.
- Xử lý: missing transfer fee, free transfer, loan, giao dịch không có phí.
- Kiểm tra JOIN với các bảng khác.
- Output: data/processed/transfers_clean.csv
"""


import os
import sys
import numpy as np
import pandas as pd

# Đảm bảo UTF-8 khi chạy trên terminal Windows (tránh lỗi charmap cp1252)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Giới hạn mốc thời gian thu thập dữ liệu (khớp với games.csv và valuations_clean.csv)
MAX_COLLECTION_DATE = "2026-07-06"
MAX_VALID_SEASON = 2025

def load_transfers(path: str) -> pd.DataFrame:
    """Đọc dữ liệu raw từ transfers.csv."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file: {path}. Vui lòng kiểm tra lại thư mục data/raw/."
        )
    return pd.read_csv(path, low_memory=False)


def parse_season_str(val):
    """
    Quy đổi transfer_season dạng chuỗi ("23/24", "2023/24", "2023-24", "99/00") 
    về năm bắt đầu mùa giải dạng số nguyên (ví dụ: "23/24" -> 2023, "99/00" -> 1999).
    """
    if pd.isna(val):
        return np.nan

    val_str = str(val).strip()
    for sep in ["/", "-"]:
        if sep in val_str:
            part = val_str.split(sep)[0].strip()
            if len(part) == 2 and part.isdigit():
                yr = int(part)
                # Nếu số năm > 50 thì là thế kỷ 20 (19xx), ngược lại là thế kỷ 21 (20xx)
                return 1900 + yr if yr > 50 else 2000 + yr
            elif len(part) == 4 and part.isdigit():
                return int(part)

    try:
        return int(val_str)
    except ValueError:
        return np.nan


def date_to_season(dates):
    """
    Quy đổi ngày sang mùa giải bóng đá châu Âu (fallback nếu transfer_season bị thiếu):
    Tháng 7 năm Y đến tháng 6 năm Y+1 -> season = Y.
    """
    dt = pd.to_datetime(dates, errors="coerce")
    # Nếu tháng >= 7: mùa giải là năm hiện tại; nếu tháng < 7: mùa giải là năm trước
    season = np.where(dt.dt.month >= 7, dt.dt.year, dt.dt.year - 1)
    return pd.Series(season, index=dates.index).where(dt.notna(), np.nan)


def clean_transfers(df: pd.DataFrame) -> pd.DataFrame:
    """Hàm xử lý làm sạch chính cho transfers.csv."""
    df_clean: pd.DataFrame = df.copy()
    initial_rows = len(df_clean)

    # 1. Loại bỏ bản ghi thiếu player_id
    df_clean = df_clean.dropna(subset=["player_id", "from_club_id", "to_club_id"])
    df_clean["player_id"] = df_clean["player_id"].astype(int)
    df_clean["from_club_id"] = df_clean["from_club_id"].astype(int)
    df_clean["to_club_id"] = df_clean["to_club_id"].astype(int)

    # 2. Xử lý ngày tháng transfer_date
    df_clean["transfer_date"] = pd.to_datetime(df_clean["transfer_date"], errors="coerce")
    df_clean = df_clean.dropna(subset=["transfer_date"])

    # 3. Xác định mùa giải (season)
    if "transfer_season" in df_clean.columns:
        df_clean["season"] = df_clean["transfer_season"].apply(parse_season_str)

        # Nếu dòng nào bị thiếu season thì mới quy đổi từ transfer_date
        missing_season = df_clean["season"].isna()
        if missing_season.any():
            fallback_seasons = date_to_season(df_clean.loc[missing_season, "transfer_date"])
            df_clean.loc[missing_season, "season"] = fallback_seasons
    else:
        df_clean["season"] = date_to_season(df_clean["transfer_date"])

    df_clean = df_clean.dropna(subset=["season"])
    df_clean["season"] = df_clean["season"].astype(int)

    # 4. Lọc bỏ các thương vụ diễn ra sau mốc thu thập dữ liệu
    future_mask = (df_clean["transfer_date"] > MAX_COLLECTION_DATE) | (df_clean["season"] > MAX_VALID_SEASON)
    future_count = int(future_mask.sum())
    df_clean = df_clean.loc[~future_mask].copy()

    # 5. Phân loại và bóc tách transfer_fee
    if "transfer_fee" in df_clean.columns:
        df_clean["transfer_fee"] = pd.to_numeric(df_clean["transfer_fee"], errors="coerce")
    else:
        df_clean["transfer_fee"] = np.nan

    # Phân loại chuyển nhượng:
    # - 'free': chuyển nhượng tự do (phí = 0.0)
    # - 'paid': chuyển nhượng có trả phí (phí > 0.0)
    # - 'undisclosed': không công bố phí (NaN)
    conditions = [
        df_clean["transfer_fee"] == 0.0,
        df_clean["transfer_fee"] > 0.0,
        df_clean["transfer_fee"].isna(),
    ]
    choices = ["free", "paid", "undisclosed"]
    df_clean["transfer_type"] = np.select(conditions, choices, default="undisclosed")
    df_clean["is_free"] = df_clean["transfer_type"] == "free"
    df_clean["is_loan"] = False  # Dataset Transfermarkt gộp hoặc không cung cấp trường loan riêng
    
    # Chuẩn hóa market_value_in_eur tại thời điểm chuyển nhượng nếu có
    if "market_value_in_eur" in df_clean.columns:
        df_clean["market_value_in_eur"] = pd.to_numeric(df_clean["market_value_in_eur"], errors="coerce")

    # 6. Loại bỏ duplicate (trùng lặp theo cầu thủ, ngày chuyển nhượng và CLB đến)
    subset_keys = ["player_id", "transfer_date", "to_club_id"]

    duplicates_count = int(df_clean.duplicated(subset=subset_keys).sum())
    df_clean = df_clean.drop_duplicates(subset=subset_keys, keep="first")

    # Chuẩn hóa thứ tự các cột đầu ra
    output_cols = [
        "player_id", "player_name", "transfer_date", "season",
        "from_club_id", "to_club_id", "from_club_name", "to_club_name",
        "transfer_fee", "transfer_type", "is_free", "is_loan", "market_value_in_eur"
    ]
    output_cols = [c for c in output_cols if c in df_clean.columns]
    df_clean = df_clean[output_cols].reset_index(drop=True)

    # 7. Báo cáo tiền xử lý
    type_counts = df_clean["transfer_type"].value_counts()
    print("\n" + "=" * 60)
    print(" BÁO CÁO TIỀN XỬ LÝ TRANSFERS ")
    print("=" * 60)
    print(f"Số dòng ban đầu                       : {initial_rows:,}")
    print(f"Số dòng bị loại do tương lai (> 2026) : {future_count:,}")
    print(f"Số dòng duplicate đã xóa              : {duplicates_count:,}")
    print(f"Số dòng sạch sau xử lý                : {len(df_clean):,}")
    print("-" * 60)
    print(f"Chuyển nhượng tự do (free, fee = 0)   : {type_counts.get('free', 0):,}")
    print(f"Chuyển nhượng có phí (paid, fee > 0)  : {type_counts.get('paid', 0):,}")
    print(f"Không tiết lộ phí (undisclosed, NaN)  : {type_counts.get('undisclosed', 0):,}")
    print(f"Tỷ lệ missing transfer_fee            : {df_clean['transfer_fee'].isna().mean() * 100:.2f}%")
    print("=" * 60 + "\n")
    return df_clean

def main():
    raw_path = "data/raw/transfers.csv"
    out_dir = "data/processed"
    out_path = os.path.join(out_dir, "transfers_clean.csv")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[transfers] Đang đọc file từ {raw_path}...")
    try:
        df = load_transfers(raw_path)
        print(f"[transfers] Đọc thành công {len(df):,} dòng.")

        df_clean = clean_transfers(df)
        
        df_clean.to_csv(out_path, index=False)
        print(f"[transfers] Đã lưu dữ liệu làm sạch tại: {out_path}")
    except FileNotFoundError as e:
        print(f"[LỖI] {e}")

if __name__ == "__main__":
    main()
