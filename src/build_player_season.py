"""
build_player_season.py
----------------------
JOIN các bảng đã làm sạch → player_season.csv.

Phụ trách: Thoại

Công việc:
- JOIN players_clean + valuations_clean + appearances_clean + transfers_clean.
- Kiểm tra unmatched keys, duplicate sau JOIN.
- Ghi JOIN report.
- Output: data/processed/player_season.csv

Schema mục tiêu (player_season.csv):
    player_id
    season
    age
    position
    market_value
    valuation_date
    appearances
    minutes_played
    goals
    assists
    yellow_cards
    red_cards
    goals_per_90       (optional)
    assists_per_90     (optional)
    competition        (top competition of season)
    club               (club at time of valuation)
    transfer_fee       (nếu có chuyển nhượng trong season)
"""

import pandas as pd


def load_cleaned(processed_dir: str) -> dict:
    """Đọc các file đã cleaned."""
    dfs = {}
    files = {
        "players":     "players_clean.csv",
        "valuations":  "valuations_clean.csv",
        "appearances": "appearances_clean.csv",
        "transfers":   "transfers_clean.csv",
    }
    for key, fname in files.items():
        path = f"{processed_dir}/{fname}"
        dfs[key] = pd.read_csv(path)
        print(f"[load] {fname}: {len(dfs[key])} rows")
    return dfs


def build_player_season(dfs: dict) -> pd.DataFrame:
    """
    TODO: JOIN các bảng theo (player_id, season).
    Ghi log:
    - Số dòng trước/sau mỗi JOIN
    - Số unmatched keys
    - Số duplicate phát sinh
    """
    # Placeholder
    player_season = pd.DataFrame()
    return player_season


def generate_join_report(report: dict) -> None:
    """
    TODO: In/lưu JOIN report.
    """
    pass


def main():
    processed_dir = "data/processed"
    out_path = f"{processed_dir}/player_season.csv"

    dfs = load_cleaned(processed_dir)

    player_season = build_player_season(dfs)
    print(f"[player_season] Final rows: {len(player_season)}")

    player_season.to_csv(out_path, index=False)
    print(f"[player_season] Saved to {out_path}")


if __name__ == "__main__":
    main()
