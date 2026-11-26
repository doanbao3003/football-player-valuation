"""
clean_appearances.py
--------------------
Tiền xử lý appearances.csv, và JOIN với games.csv để lấy thông tin season/competition.

Phụ trách: Bảo

=== SCHEMA THỰC TẾ (transfermarkt-datasets / Kaggle: davidcariboo/player-scores) ===

appearances.csv
    appearance_id           str  — PK (thường = f"{game_id}_{player_id}")
    game_id                 int  — FK → games.game_id
    player_id               int  — FK → players.player_id
    player_club_id          int  — FK → clubs.club_id (club thi đấu trong trận này)
    player_current_club_id  int  — club hiện tại lúc dataset được tạo (KHÔNG dùng để JOIN)
    date                    date — ngày thi đấu (YYYY-MM-DD)
    player_name             str
    competition_id          str  — FK → competitions.competition_id
    yellow_cards            int
    red_cards               int
    goals                   int
    assists                 int
    minutes_played          int

games.csv
    game_id                 int  — PK
    competition_id          str  — FK → competitions.competition_id
    season                  int  — ví dụ: 2023 = mùa 2023/24
    round                   str
    date                    date
    home_club_id            int
    away_club_id            int
    home_club_goals         int
    away_club_goals         int
    (và các cột khác không dùng ở đây)

competitions.csv
    competition_id          str  — PK
    name                    str
    sub_type                str  — "first_tier", "domestic_cup", ...
    type                    str  — "domestic_league", "international"
    country_name            str
    confederation           str

clubs.csv
    club_id                 int  — PK
    name                    str
    domestic_competition_id str  — FK → competitions.competition_id

=== JOIN PATH ===
appearances ──[game_id]──► games          → lấy season
appearances ──[competition_id]──► competitions → lấy tên giải / sub_type
appearances ──[player_club_id]──► clubs   → lấy tên club (tuỳ chọn)

Tất cả JOIN làm bằng pd.merge(..., how='left') và phải kiểm tra unmatched keys.

=== OUTPUT ===
data/processed/appearances_clean.csv   — appearances đã sạch + cột season
data/processed/performance_by_player_season.csv — tổng hợp theo (player_id, season)
"""

import sys
import pandas as pd
import numpy as np

# Đảm bảo UTF-8 khi chạy trên terminal Windows (tránh lỗi charmap cp1252)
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

# Ngưỡng phút tối thiểu để tính per-90 (thống nhất cả nhóm trước khi thay đổi)
MIN_MINUTES_FOR_PER90 = 90

# Các cột bắt buộc phải có trong appearances.csv
REQUIRED_COLS_APPEARANCES = {
    "appearance_id", "game_id", "player_id", "player_club_id",
    "date", "competition_id",
    "yellow_cards", "red_cards", "goals", "assists", "minutes_played",
}

# Các cột bắt buộc phải có trong games.csv
REQUIRED_COLS_GAMES = {"game_id", "season"}


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_raw(path: str, table_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    print(f"[load] {table_name}: {len(df):,} rows, {df.shape[1]} cols")
    return df


def check_required_columns(df: pd.DataFrame, required: set, table_name: str) -> None:
    """Kiểm tra các cột bắt buộc; in cảnh báo nếu thiếu."""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"[{table_name}] Thiếu cột bắt buộc: {missing}\n"
            f"Cột thực tế có: {list(df.columns)}"
        )
    print(f"[schema] {table_name}: OK — tất cả cột bắt buộc đều có mặt.")


# ---------------------------------------------------------------------------
# 2. Làm sạch appearances
# ---------------------------------------------------------------------------

def clean_appearances(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch appearances.csv dựa trên schema đã xác nhận.

    Thay đổi:
    - Xoá duplicate theo appearance_id (PK).
    - Parse cột date sang datetime.
    - Ép kiểu các cột số nguyên (có thể bị float do NaN).
    - Xử lý missing: yellow_cards, red_cards, goals, assists → điền 0 nếu NaN
      (hợp lý vì thiếu thường nghĩa là không có sự kiện).
    - minutes_played NaN → KHÔNG điền 0, đánh dấu riêng.
    - Loại bỏ dòng có player_id hoặc game_id bị null (không thể JOIN).
    """
    n_before = len(df)

    # --- Xoá duplicate theo PK ---
    if "appearance_id" in df.columns:
        df = df.drop_duplicates(subset=["appearance_id"])
        print(f"[clean] Sau drop_duplicates(appearance_id): {len(df):,} (bỏ {n_before - len(df):,})")

    # --- Loại dòng thiếu key JOIN ---
    key_cols = ["player_id", "game_id"]
    before = len(df)
    df = df.dropna(subset=key_cols)
    print(f"[clean] Sau dropna(player_id, game_id): {len(df):,} (bỏ {before - len(df):,})")

    # --- Parse date ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # --- Điền 0 cho các cột event (không có sự kiện = 0) ---
    for col in ["yellow_cards", "red_cards", "goals", "assists"]:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                print(f"[clean] {col}: {n_missing:,} NaN → điền 0")
            df[col] = df[col].fillna(0).astype(int)

    # --- minutes_played: KHÔNG điền, đánh flag ---
    if "minutes_played" in df.columns:
        n_mp_null = df["minutes_played"].isna().sum()
        print(f"[clean] minutes_played: {n_mp_null:,} NaN (giữ nguyên, sẽ loại khi tính per-90)")
        df["minutes_played"] = pd.to_numeric(df["minutes_played"], errors="coerce")

    # --- Ép kiểu ID ---
    for col in ["player_id", "game_id", "player_club_id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    print(f"[clean] appearances: {n_before:,} → {len(df):,} dòng")
    return df


# ---------------------------------------------------------------------------
# 3. JOIN appearances ← games (lấy season)
# ---------------------------------------------------------------------------

def join_season_from_games(
    appearances: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """
    JOIN appearances với games để lấy cột season.

    appearances.game_id ──► games.game_id
    season trong games: int, ví dụ 2023 = mùa 2023/24.

    Dùng how='left' để giữ tất cả appearances; kiểm tra unmatched.
    """
    check_required_columns(games, REQUIRED_COLS_GAMES, "games")

    game_cols = ["game_id", "season"] + (["date"] if "date" in games.columns else [])
    games_slim = games[game_cols].drop_duplicates(subset=["game_id"]).rename(columns={"date": "game_date"})

    before = len(appearances)
    merged = appearances.merge(games_slim, on="game_id", how="left")

    unmatched = merged["season"].isna().sum()
    print(f"[join] appearances ← games: {before:,} → {len(merged):,} dòng | "
          f"unmatched game_id: {unmatched:,}")

    return merged


# ---------------------------------------------------------------------------
# 4. Tổng hợp performance theo (player_id, season)
# ---------------------------------------------------------------------------

def aggregate_performance(df: pd.DataFrame, min_minutes: int = MIN_MINUTES_FOR_PER90) -> pd.DataFrame:
    """
    Tổng hợp appearances đã có season theo (player_id, season).

    Chỉ tính goals_per_90 / assists_per_90 khi tổng minutes_played >= min_minutes.
    Cột competition_id lấy giải đấu xuất hiện nhiều nhất trong season đó.

    Các cột đầu ra:
        player_id, season,
        appearances,        — số trận thi đấu
        minutes_played,     — tổng phút
        goals,              — tổng bàn
        assists,            — tổng kiến tạo
        yellow_cards,       — tổng thẻ vàng
        red_cards,          — tổng thẻ đỏ
        goals_per_90,       — NaN nếu minutes_played < min_minutes
        assists_per_90,     — NaN nếu minutes_played < min_minutes
        top_competition_id, — giải đấu chiếm nhiều trận nhất
        player_club_id,     — club chiếm nhiều trận nhất trong season
    """
    if "season" not in df.columns:
        raise ValueError("Thiếu cột 'season'; chạy join_season_from_games() trước.")

    # Loại dòng không có season (unmatched game_id) và cắt mốc 30/06 cuối mùa (anti-leakage)
    df_valid = df.dropna(subset=["season"]).copy()
    df_valid["season"] = df_valid["season"].astype(int)
    date_col = "game_date" if "game_date" in df_valid.columns else ("date" if "date" in df_valid.columns else None)
    if date_col is not None:
        df_valid[date_col] = pd.to_datetime(df_valid[date_col], errors="coerce")
        season_cutoff = pd.to_datetime((df_valid["season"] + 1).astype(str) + "-06-30")
        post_mask = df_valid[date_col] > season_cutoff
        n_post = int(post_mask.sum())
        if n_post > 0:
            print(f"[agg] Loại {n_post:,} trận diễn ra sau mốc 30/06 cuối mùa (anti-leakage)")
            df_valid = df_valid.loc[~post_mask].copy()

    agg = df_valid.groupby(["player_id", "season"], as_index=False).agg(
        appearances=("game_id", "count"),
        minutes_played=("minutes_played", "sum"),
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        yellow_cards=("yellow_cards", "sum"),
        red_cards=("red_cards", "sum"),
        top_competition_id=("competition_id", lambda x: x.mode().iloc[0] if len(x) > 0 else pd.NA),
        player_club_id=("player_club_id", lambda x: x.mode().iloc[0] if len(x) > 0 else pd.NA),
    )

    # Per-90: chỉ tính nếu đủ phút
    mask = agg["minutes_played"] >= min_minutes
    agg["goals_per_90"] = np.where(
        mask, (agg["goals"] / agg["minutes_played"]) * 90, np.nan
    )
    agg["assists_per_90"] = np.where(
        mask, (agg["assists"] / agg["minutes_played"]) * 90, np.nan
    )

    n_below = (~mask).sum()
    print(f"[agg] {n_below:,} player-season có minutes_played < {min_minutes} "
          f"→ goals_per_90 / assists_per_90 = NaN")
    print(f"[agg] performance_by_player_season: {len(agg):,} dòng")
    return agg


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    # --- Load ---
    appearances = load_raw(f"{RAW_DIR}/appearances.csv", "appearances")
    games       = load_raw(f"{RAW_DIR}/games.csv", "games")

    # --- Kiểm tra schema trước khi làm gì ---
    check_required_columns(appearances, REQUIRED_COLS_APPEARANCES, "appearances")
    check_required_columns(games, REQUIRED_COLS_GAMES, "games")

    # --- Clean ---
    appearances_clean = clean_appearances(appearances)

    # --- Gán season từ games ---
    appearances_clean = join_season_from_games(appearances_clean, games)

    # --- Lưu appearances sạch ---
    out_app = f"{OUT_DIR}/appearances_clean.csv"
    appearances_clean.to_csv(out_app, index=False)
    print(f"[save] {out_app}")

    # --- Tổng hợp performance ---
    perf = aggregate_performance(appearances_clean)
    out_perf = f"{OUT_DIR}/performance_by_player_season.csv"
    perf.to_csv(out_perf, index=False)
    print(f"[save] {out_perf}")


if __name__ == "__main__":
    main()
