"""
build_player_season.py
----------------------
Xây dựng player_season.csv — dataset trung tâm cho phân tích và ML.

Phụ trách: Thoại

=== SCHEMA THỰC TẾ (transfermarkt-datasets / Kaggle: davidcariboo/player-scores) ===

players.csv               PK: player_id
    player_id, date_of_birth, position, sub_position, foot,
    height_in_cm, country_of_birth, country_of_citizenship,
    current_club_id, market_value_in_eur, highest_market_value_in_eur, last_season, ...

player_valuations.csv     PK: (player_id, date)
    player_id, date, market_value_in_eur, player_club_id,
    player_club_domestic_competition_id

transfers.csv             PK: (player_id, transfer_date, to_club_id)
    player_id, transfer_date, transfer_season,
    from_club_id, to_club_id, from_club_name, to_club_name,
    transfer_fee, market_value_in_eur, is_free, is_loan

games.csv                 PK: game_id
    game_id, competition_id, season, date, ...

appearances.csv           PK: appearance_id = f"{game_id}_{player_id}"
    appearance_id, game_id, player_id, player_club_id,
    date, competition_id,
    goals, assists, yellow_cards, red_cards, minutes_played

(performances_by_player_season được tạo bởi clean_appearances.py)
    player_id, season,
    appearances, minutes_played, goals, assists,
    yellow_cards, red_cards, goals_per_90, assists_per_90,
    top_competition_id, player_club_id

clubs.csv                 PK: club_id
    club_id, name, domestic_competition_id, ...

competitions.csv          PK: competition_id
    competition_id, name, sub_type, type, country_name, confederation

=== CHIẾN LƯỢC JOIN (không dùng (player_id, season) cùng lúc cho tất cả) ===

BƯỚC 1 — player_valuations → season
    player_valuations.date → season (mùa = năm bắt đầu, ví dụ date 2023-10 → season 2023)
    Nếu có nhiều valuation trong một season: lấy valuation gần nhất cuối season (tháng 6).
    Khóa kết quả: (player_id, season)

BƯỚC 2 — LEFT JOIN với players (tĩnh, chỉ cần player_id)
    Lấy: date_of_birth → tính age tại mùa đó, position, sub_position,
          country_of_citizenship, height_in_cm, foot

BƯỚC 3 — LEFT JOIN với performance_by_player_season (player_id, season)
    Khóa: player_id + season (do clean_appearances.py đã JOIN qua games.season)

BƯỚC 4 — LEFT JOIN với transfers (player_id, transfer_season)
    transfer_season dạng "23/24" → cần chuẩn hóa sang int (2023)
    Nếu một player có nhiều transfer trong season: lấy chuyển nhượng phí cao nhất
    (hoặc lần cuối cùng, tuỳ quyết định nhóm — ghi rõ lý do).

BƯỚC 5 — LEFT JOIN với competitions (via top_competition_id từ performance)
    Lấy: tên giải, sub_type, country_name

BƯỚC 6 — Kiểm tra toàn bộ, ghi JOIN report

=== OUTPUT ===
data/processed/player_season.csv
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict

# 1. Đảm bảo UTF-8 khi in log trên terminal Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
RAW_DIR = "data/raw"
OUT_DIR = "data/processed"

# Tháng dùng để xác định "cuối season" (tháng 6 = kết thúc mùa châu Âu)
SEASON_END_MONTH = 6

# Cột bắt buộc phải có sau mỗi bước JOIN
REQUIRED_AFTER_STEP = {
    "valuations": {"player_id", "date", "market_value_in_eur"},
    "players":    {"player_id", "date_of_birth", "position"},
    "performance":{"player_id", "season", "minutes_played"},
    "transfers":  {"player_id", "transfer_date", "transfer_fee"},
    "competitions":{"competition_id", "name", "sub_type"},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_schema(df: pd.DataFrame, required: set, label: str) -> None:
    """Kiểm tra sự hiện diện của các cột bắt buộc."""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[{label}] Thiếu cột bắt buộc: {missing} | Thực tế: {list(df.columns)}")
    print(f"[schema OK] {label}")


def log_join(label: str, before: int, after: int, unmatched: int, duplicates: int = 0) -> None:
    """In báo cáo định lượng sau mỗi bước JOIN."""
    print(
        f"\n[JOIN REPORT] {label}\n"
        f"  Trước JOIN : {before:>10,} dòng\n"
        f"  Sau  JOIN  : {after:>10,} dòng\n"
        f"  Unmatched  : {unmatched:>10,}\n"
        f"  Duplicate  : {duplicates:>10,}"
    )


def count_unmatched(left: pd.DataFrame, right: pd.DataFrame, key: str) -> int:
    """Đếm số giá trị khóa trong left không tồn tại trong right."""
    return int((~left[key].isin(right[key])).sum())


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_all(processed_dir: str, raw_dir: str) -> Dict[str, pd.DataFrame]:
    files = {
        # Processed (output từ các bước trước)
        "valuations_clean":     f"{processed_dir}/valuations_clean.csv",
        "transfers_clean":      f"{processed_dir}/transfers_clean.csv",
        "performance":          f"{processed_dir}/performance_by_player_season.csv",
        # Raw (chỉ đọc, không cần cleaned version riêng)
        "players":              f"{raw_dir}/players.csv",
        "competitions":         f"{raw_dir}/competitions.csv",
    }
    dfs = {}
    for key, path in files.items():
        try:
            df = pd.read_csv(path, low_memory=False)
            print(f"[load] {key}: {len(df):,} rows")
            dfs[key] = df
        except FileNotFoundError:
            print(f"[WARN] Không tìm thấy: {path} — bỏ qua.")
            dfs[key] = pd.DataFrame()
    return dfs


# ---------------------------------------------------------------------------
# BƯỚC 1 — Valuation → season (khóa trung tâm)
# ---------------------------------------------------------------------------

def build_valuation_season(val_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Từ valuations_clean, lấy một đợt định giá đại diện cho mỗi (player_id, season).
    Chiến lược: Lấy đợt định giá mới nhất (cuối mùa) của mùa giải đó.
    """
    check_schema(val_clean, {"player_id", "date", "market_value_in_eur", "season"}, "valuations_clean")

    val = val_clean.copy()
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["player_id", "date", "season"])
    val["player_id"] = val["player_id"].astype(int)
    val["season"] = val["season"].astype(int)

    # Sắp xếp theo ngày tăng dần và giữ lại đợt định giá cuối cùng của mùa
    val = (
        val.sort_values(["player_id", "season", "date"])
           .drop_duplicates(subset=["player_id", "season"], keep="last")
           .reset_index(drop=True)
    )

    keep_cols = [
        "player_id", "season", "date", "market_value_in_eur",
        "current_club_id", "player_club_domestic_competition_id"
    ]
    keep_cols = [c for c in keep_cols if c in val.columns]
    val = val[keep_cols].rename(columns={"date": "valuation_date"})

    print(f"[step 1] Bảng nền (player_id x season) từ valuations: {len(val):,} dòng")
    return val


# ---------------------------------------------------------------------------
# BƯỚC 2 — Gắn thông tin tĩnh từ players
# ---------------------------------------------------------------------------

def join_players(base: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base <- players trên player_id.
    Tính biến dẫn xuất age tại thời điểm kết thúc mùa giải (30/06).
    """
    check_schema(players, {"player_id", "date_of_birth", "position"}, "players_clean")

    p = players.drop_duplicates(subset=["player_id"]).copy()
    p["player_id"] = p["player_id"].astype(int)

    cols_keep = [
        "player_id", "name", "date_of_birth", "position", "sub_position",
        "foot", "height_in_cm", "country_of_citizenship"
    ]
    cols_keep = [c for c in cols_keep if c in p.columns]

    before = len(base)
    n_unmatched = count_unmatched(base, p, "player_id")
    merged = base.merge(p[cols_keep], on="player_id", how="left")

    # Tính age tại thời điểm 30/06 kết thúc mùa giải (chỉ giữ giá trị hợp lệ [14, 60])
    merged["date_of_birth"] = pd.to_datetime(merged["date_of_birth"], errors="coerce")
    season_end = pd.to_datetime(merged["season"].astype(str) + "-06-30", errors="coerce")
    age_calc = ((season_end - merged["date_of_birth"]).dt.days / 365.25).round(1)
    merged["age"] = age_calc.where(age_calc.between(14, 60))

    log_join("base <- players (player_id)", before, len(merged), n_unmatched, duplicates=len(merged) - before)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 3 — JOIN performance (player_id, season)
# ---------------------------------------------------------------------------

def join_performance(base: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base <- performance_by_player_season trên (player_id, season).
    """
    if perf.empty:
        print("[WARN] performance trống — bỏ qua bước 3.")
        return base

    check_schema(perf, {"player_id", "season", "minutes_played"}, "performance_by_player_season")
    
    p = perf.drop_duplicates(subset=["player_id", "season"]).copy()
    p["player_id"] = p["player_id"].astype(int)
    p["season"] = p["season"].astype(int)

    perf_cols = [
        "player_id", "season", "appearances", "minutes_played",
        "goals", "assists", "yellow_cards", "red_cards",
        "goals_per_90", "assists_per_90", "top_competition_id", "player_club_id"
    ]
    perf_cols = [c for c in perf_cols if c in p.columns]

    before = len(base)
    # Kiểm tra unmatched khóa ghép (player_id, season)
    indicator_check = base[["player_id", "season"]].merge(
        p[["player_id", "season"]], on=["player_id", "season"], how="left", indicator=True
    )
    n_unmatched = int((indicator_check["_merge"] == "left_only").sum())

    merged = base.merge(p[perf_cols], on=["player_id", "season"], how="left")
    dupes = len(merged) - before

    log_join("base <- performance (player_id x season)", before, len(merged), n_unmatched, duplicates=dupes)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 4 — JOIN transfers (player_id, season từ transfer_season)
# ---------------------------------------------------------------------------

def join_transfers(base: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base <- transfers_clean trên (player_id, season).
    Nếu cầu thủ chuyển nhượng nhiều lần trong mùa: ưu tiên thương vụ có phí cao nhất.
    """
    if transfers.empty:
        print("[WARN] transfers_clean trống — bỏ qua bước 4.")
        return base

    check_schema(transfers, {"player_id", "season", "transfer_fee", "transfer_type"}, "transfers_clean")
    
    tr = transfers.copy()
    tr["player_id"] = tr["player_id"].astype(int)
    tr["season"] = tr["season"].astype(int)

    # Sắp xếp để lấy thương vụ lớn nhất trong mùa
    tr_agg = (
        tr.sort_values(["player_id", "season", "transfer_fee", "transfer_date"], na_position="first")
          .drop_duplicates(subset=["player_id", "season"], keep="last")
          .reset_index(drop=True)
    )

    if "market_value_in_eur" in tr_agg.columns:
        tr_agg = tr_agg.rename(columns={"market_value_in_eur": "transfer_market_value_in_eur"})

    tr_cols = [
        "player_id", "season", "transfer_date", "transfer_fee",
        "transfer_market_value_in_eur",
        "transfer_type", "is_free", "from_club_id", "to_club_id",
        "from_club_name", "to_club_name"
    ]
    tr_cols = [c for c in tr_cols if c in tr_agg.columns]

    before = len(base)
    indicator_check = base[["player_id", "season"]].merge(
        tr_agg[["player_id", "season"]], on=["player_id", "season"], how="left", indicator=True
    )
    n_unmatched = int((indicator_check["_merge"] == "left_only").sum())
    
    merged = base.merge(tr_agg[tr_cols], on=["player_id", "season"], how="left")
    dupes = len(merged) - before
    
    log_join("base <- transfers (player_id x season)", before, len(merged), n_unmatched, duplicates=dupes)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 5 — JOIN competitions (lấy tên giải, sub_type)
# ---------------------------------------------------------------------------

def join_competitions(base: pd.DataFrame, comps: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base <- competitions_clean trên top_competition_id = competition_id.
    """
    if comps.empty or "top_competition_id" not in base.columns:
        print("[WARN] Thiếu top_competition_id — bỏ qua bước 5.")
        return base

    check_schema(comps, {"competition_id", "tier_group"}, "competitions_clean")

    c = comps.drop_duplicates(subset=["competition_id"]).copy()
    rename_dict = {
        "name": "competition_name",
        "sub_type": "competition_sub_type",
        "type": "competition_type_broad",
        "country_name": "competition_country",
    }
    c = c.rename(columns=rename_dict)

    keep_cols = [
        "competition_id", "competition_name", "competition_sub_type",
        "competition_country", "tier_group", "is_top_5_league"
    ]
    keep_cols = [col for col in keep_cols if col in c.columns]

    before = len(base)
    merged = base.merge(
        c[keep_cols], left_on="top_competition_id", right_on="competition_id", how="left"
    )
    if "competition_id" in merged.columns:
        merged = merged.drop(columns=["competition_id"])

    has_comp = base["top_competition_id"].notna()
    n_unmatched = int((has_comp & (~base["top_competition_id"].isin(c["competition_id"]))).sum())

    log_join("base <- competitions (top_competition_id)", before, len(merged), n_unmatched, duplicates=len(merged) - before)
    return merged

# ---------------------------------------------------------------------------
# BƯỚC 6 — Kiểm tra cuối & lưu
# ---------------------------------------------------------------------------

def validate_player_season(df: pd.DataFrame) -> None:
    """Kiểm tra tính nhất quán trước khi lưu bảng trung tâm."""
    print("\n" + "=" * 60)
    print(" BÁO CÁO KIỂM TRA TOÀN VẸN DATASET TRUNG TÂM (player_season) ")
    print("=" * 60)
    print(f"Tổng số dòng quan sát (player-season): {len(df):,}")
    print(f"Số lượng cầu thủ duy nhất (player_id): {df['player_id'].nunique():,}")
    print(f"Khoảng mùa giải ghi nhận             : {df['season'].min()} -> {df['season'].max()}")

    n_dup = int(df.duplicated(subset=["player_id", "season"]).sum())
    print(f"Số dòng trùng lặp (player_id, season): {n_dup:,}")
    if n_dup > 0:
        print("[CẢNH BÁO NGUY HIỂM] Xuất hiện duplicate khóa chính!")
    else:
        print("[XÁC NHẬN] Khóa chính (player_id, season) duy nhất 100%.")

    print("-" * 60)
    print("Tỷ lệ Missing trên các biến cốt lõi:")
    core_cols = ["market_value_in_eur", "age", "position", "minutes_played", "transfer_fee"]
    for col in core_cols:
        if col in df.columns:
            pct = df[col].isna().mean() * 100
            print(f"  - {col:25s}: {pct:5.2f}%")
    print("=" * 60 + "\n")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("[main] Đang nạp các tập dữ liệu sạch từ data/processed/...")
    
    val_clean = pd.read_csv(f"{OUT_DIR}/valuations_clean.csv", low_memory=False)
    players_clean = pd.read_csv(f"{OUT_DIR}/players_clean.csv", low_memory=False)
    perf_clean = pd.read_csv(f"{OUT_DIR}/performance_by_player_season.csv", low_memory=False)
    transfers_clean = pd.read_csv(f"{OUT_DIR}/transfers_clean.csv", low_memory=False)
    comps_clean = pd.read_csv(f"{OUT_DIR}/competitions_clean.csv", low_memory=False)

    # 1. Bảng nền từ Valuations
    base = build_valuation_season(val_clean)

    # 2. Ghép Players
    base = join_players(base, players_clean)

    # 3. Ghép Performance
    base = join_performance(base, perf_clean)

    # 4. Ghép Transfers
    base = join_transfers(base, transfers_clean)

    # 5. Ghép Competitions
    base = join_competitions(base, comps_clean)

    # 6. Kiểm tra & Lưu kết quả
    validate_player_season(base)

    out_file = f"{OUT_DIR}/player_season.csv"
    base.to_csv(out_file, index=False)
    print(f"[THÀNH CÔNG] Đã lưu dataset trung tâm tại: {out_file} ({len(base):,} dòng, {base.shape[1]} cột)")


if __name__ == "__main__":
    main()