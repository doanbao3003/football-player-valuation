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

import pandas as pd
import numpy as np
from typing import Dict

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
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[{label}] Thiếu cột: {missing} | Có: {list(df.columns)}")
    print(f"[schema OK] {label}")


def log_join(label: str, before: int, after: int, unmatched: int, duplicates: int = 0) -> None:
    print(
        f"\n[JOIN REPORT] {label}\n"
        f"  Trước JOIN : {before:>10,} dòng\n"
        f"  Sau  JOIN  : {after:>10,} dòng\n"
        f"  Unmatched  : {unmatched:>10,}\n"
        f"  Duplicate  : {duplicates:>10,}"
    )


def count_unmatched(left: pd.DataFrame, right: pd.DataFrame, key: str) -> int:
    """Đếm số key trong left không có trong right."""
    return (~left[key].isin(right[key])).sum()


def transfer_season_to_int(s: pd.Series) -> pd.Series:
    """
    Chuyển transfer_season dạng "23/24" → 2023 (năm bắt đầu mùa).
    Cũng xử lý "2023/24" và "2023-24".
    """
    def parse(val):
        if pd.isna(val):
            return pd.NA
        val = str(val).strip()
        # "23/24" hoặc "2023/24" hoặc "2023-24"
        for sep in ["/", "-"]:
            if sep in val:
                year_part = val.split(sep)[0].strip()
                if len(year_part) == 2:          # "23" → 2023
                    return int("20" + year_part)
                elif len(year_part) == 4:         # "2023" → 2023
                    return int(year_part)
        # Fallback: thử parse thẳng
        try:
            return int(val)
        except ValueError:
            return pd.NA
    return s.map(parse)


def date_to_season(dates: pd.Series) -> pd.Series:
    """
    Quy đổi date → season (int).
    Mùa bóng đá châu Âu: tháng 7 năm Y đến tháng 6 năm Y+1 → season = Y.
    Ví dụ: 2023-10-15 → 2023 | 2024-04-20 → 2023
    """
    dates = pd.to_datetime(dates, errors="coerce")
    return dates.apply(
        lambda d: d.year if (not pd.isna(d) and d.month >= 7) else (d.year - 1 if not pd.isna(d) else pd.NA)
    )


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
    Từ valuations_clean, chọn một valuation đại diện cho mỗi (player_id, season).

    Chiến lược: lấy valuation có date gần cuối season nhất (tháng 6)
    → tức là valuation mới nhất trong season đó.
    Nếu player có nhiều valuation trong season: giữ dòng max(date).
    """
    check_schema(val_clean, {"player_id", "date", "market_value_in_eur"}, "valuations_clean")

    val = val_clean.copy()
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["player_id", "date"])
    val["season"] = date_to_season(val["date"])
    val = val.dropna(subset=["season"])
    val["season"] = val["season"].astype(int)

    # Chỉ giữ valuation cuối season (max date)
    val = (
        val.sort_values("date")
           .drop_duplicates(subset=["player_id", "season"], keep="last")
    )
    print(f"[step1] player_id × season sau dedup: {len(val):,}")
    return val


# ---------------------------------------------------------------------------
# BƯỚC 2 — Gắn thông tin tĩnh từ players
# ---------------------------------------------------------------------------

def join_players(base: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base ← players trên player_id.
    Tính age_at_season_end = tuổi tính đến 30/6 của season.
    """
    check_schema(players, {"player_id", "date_of_birth", "position"}, "players")

    cols_keep = [
        "player_id", "date_of_birth", "position", "sub_position",
        "foot", "height_in_cm",
        "country_of_citizenship", "country_of_birth",
    ]
    cols_keep = [c for c in cols_keep if c in players.columns]
    p = players[cols_keep].drop_duplicates(subset=["player_id"])

    n_unmatched = count_unmatched(base, p, "player_id")
    before = len(base)
    merged = base.merge(p, on="player_id", how="left")

    # Tính age tại thời điểm 30/6 cuối season
    merged["date_of_birth"] = pd.to_datetime(merged["date_of_birth"], errors="coerce")
    merged["season_end_date"] = pd.to_datetime(
        merged["season"].astype(str) + "-06-30", errors="coerce"
    )
    merged["age"] = (
        (merged["season_end_date"] - merged["date_of_birth"]).dt.days / 365.25
    ).round(1)

    log_join("base ← players", before, len(merged), n_unmatched,
             duplicates=len(merged) - before)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 3 — JOIN performance (player_id, season)
# ---------------------------------------------------------------------------

def join_performance(base: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base ← performance_by_player_season.
    Khóa: (player_id, season) — cả hai bên đều có sẵn cột này.
    """
    if perf.empty:
        print("[WARN] performance_by_player_season trống — bỏ qua bước 3.")
        return base

    check_schema(perf, {"player_id", "season"}, "performance")

    perf_cols = [
        "player_id", "season",
        "appearances", "minutes_played", "goals", "assists",
        "yellow_cards", "red_cards",
        "goals_per_90", "assists_per_90",
        "top_competition_id",
    ]
    perf_cols = [c for c in perf_cols if c in perf.columns]
    p = perf[perf_cols].drop_duplicates(subset=["player_id", "season"])

    n_unmatched_left = count_unmatched(base, p.rename(columns={"player_id": "p"}), "player_id")
    before = len(base)
    merged = base.merge(p, on=["player_id", "season"], how="left")
    dupes = len(merged) - before

    log_join("base ← performance (player_id × season)", before, len(merged),
             unmatched=base[["player_id", "season"]].merge(
                 p[["player_id", "season"]], how="left", indicator=True
             )["_merge"].eq("left_only").sum(),
             duplicates=dupes)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 4 — JOIN transfers (player_id, season từ transfer_season)
# ---------------------------------------------------------------------------

def join_transfers(base: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base ← transfers.

    Khóa: player_id + season (chuyển đổi từ transfer_season sang int).
    Nếu một player có nhiều transfer trong một season:
    → Lấy dòng có transfer_fee cao nhất (quyết định nhóm: đại diện cho chuyển nhượng
      quan trọng nhất; ghi lại ở đây để cả nhóm biết).

    Cột lấy: transfer_fee, market_value_in_eur (tại thời điểm transfer),
              from_club_id, to_club_id, is_free, is_loan.
    """
    if transfers.empty:
        print("[WARN] transfers_clean trống — bỏ qua bước 4.")
        return base

    check_schema(transfers, {"player_id", "transfer_date", "transfer_fee"}, "transfers_clean")

    tr = transfers.copy()

    # Chuẩn hóa transfer_season → season_int
    if "transfer_season" in tr.columns:
        tr["season"] = transfer_season_to_int(tr["transfer_season"])
    else:
        # Fallback: dùng transfer_date
        tr["transfer_date"] = pd.to_datetime(tr["transfer_date"], errors="coerce")
        tr["season"] = date_to_season(tr["transfer_date"])

    tr = tr.dropna(subset=["player_id", "season"])
    tr["season"] = tr["season"].astype(int)
    tr["transfer_fee"] = pd.to_numeric(tr["transfer_fee"], errors="coerce")

    # Nếu nhiều transfer trong season: lấy fee cao nhất
    tr_agg = (
        tr.sort_values("transfer_fee", na_position="last")
          .drop_duplicates(subset=["player_id", "season"], keep="last")
    )

    transfer_cols = [
        "player_id", "season", "transfer_fee",
        "from_club_id", "to_club_id",
        "from_club_name", "to_club_name",
        "is_free", "is_loan",
    ]
    transfer_cols = [c for c in transfer_cols if c in tr_agg.columns]

    n_before = len(base)
    merged = base.merge(tr_agg[transfer_cols], on=["player_id", "season"], how="left")
    dupes = len(merged) - n_before

    unmatched = base[["player_id", "season"]].merge(
        tr_agg[["player_id", "season"]], how="left", indicator=True
    )["_merge"].eq("left_only").sum()

    log_join("base ← transfers (player_id × season)", n_before, len(merged),
             unmatched=unmatched, duplicates=dupes)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 5 — JOIN competitions (lấy tên giải, sub_type)
# ---------------------------------------------------------------------------

def join_competitions(base: pd.DataFrame, comps: pd.DataFrame) -> pd.DataFrame:
    """
    LEFT JOIN base ← competitions trên top_competition_id = competition_id.
    Cột top_competition_id đến từ performance_by_player_season.
    """
    if comps.empty or "top_competition_id" not in base.columns:
        print("[WARN] competitions trống hoặc thiếu top_competition_id — bỏ qua bước 5.")
        return base

    check_schema(comps, {"competition_id", "name"}, "competitions")

    comp_cols = [c for c in ["competition_id", "name", "sub_type", "type",
                              "country_name", "confederation"] if c in comps.columns]
    c = comps[comp_cols].drop_duplicates(subset=["competition_id"])
    c = c.rename(columns={
        "name": "competition_name",
        "sub_type": "competition_sub_type",
        "type": "competition_type_broad",
        "country_name": "competition_country",
    })

    before = len(base)
    merged = base.merge(
        c, left_on="top_competition_id", right_on="competition_id", how="left"
    )
    # Bỏ cột competition_id trùng
    if "competition_id" in merged.columns and "top_competition_id" in merged.columns:
        merged = merged.drop(columns=["competition_id"])

    unmatched = base["top_competition_id"].notna() & \
                (~base["top_competition_id"].isin(c["competition_id"]))
    log_join("base ← competitions (top_competition_id)", before, len(merged),
             unmatched=int(unmatched.sum()), duplicates=len(merged) - before)
    return merged


# ---------------------------------------------------------------------------
# BƯỚC 6 — Kiểm tra cuối & lưu
# ---------------------------------------------------------------------------

def validate_player_season(df: pd.DataFrame) -> None:
    """Kiểm tra cơ bản trước khi lưu."""
    print("\n[validate] === KIỂM TRA CUỐI ===")
    print(f"  Tổng dòng        : {len(df):,}")
    print(f"  Unique player_id : {df['player_id'].nunique():,}")
    print(f"  Unique season    : {sorted(df['season'].dropna().unique().tolist())}")

    # Duplicate theo (player_id, season)
    n_dup = df.duplicated(subset=["player_id", "season"]).sum()
    print(f"  Duplicate (player_id, season): {n_dup:,}")
    if n_dup > 0:
        print("  [WARN] Có duplicate — cần kiểm tra lại logic JOIN!")

    # Missing rate các cột quan trọng
    for col in ["market_value_in_eur", "age", "position", "minutes_played", "transfer_fee"]:
        if col in df.columns:
            pct = df[col].isna().mean() * 100
            print(f"  Missing {col:30s}: {pct:.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    dfs = load_all(OUT_DIR, RAW_DIR)

    # BƯỚC 1
    base = build_valuation_season(dfs["valuations_clean"])

    # BƯỚC 2
    if not dfs["players"].empty:
        base = join_players(base, dfs["players"])

    # BƯỚC 3
    if not dfs["performance"].empty:
        base = join_performance(base, dfs["performance"])

    # BƯỚC 4
    if not dfs["transfers_clean"].empty:
        base = join_transfers(base, dfs["transfers_clean"])

    # BƯỚC 5
    if not dfs["competitions"].empty:
        base = join_competitions(base, dfs["competitions"])

    # BƯỚC 6
    validate_player_season(base)

    out_path = f"{OUT_DIR}/player_season.csv"
    base.to_csv(out_path, index=False)
    print(f"\n[save] {out_path} — {len(base):,} dòng, {base.shape[1]} cột")


if __name__ == "__main__":
    main()
