"""
clean_appearances.py
--------------------
Tiền xử lý appearances.csv, games.csv, clubs.csv, competitions.csv.

Phụ trách: Bảo

Công việc:
- Làm sạch appearances.csv.
- Kiểm tra games.csv.
- Chuẩn hóa clubs.csv, competitions.csv.
- Kiểm tra khóa: player_id, game_id, club_id, competition_id.
- Tổng hợp performance theo player-season.
- Tạo goals_per_90, assists_per_90 (có điều kiện số phút).
- Output: data/processed/appearances_clean.csv
"""

import pandas as pd


def load_appearances(path: str) -> pd.DataFrame:
    """Đọc appearances.csv."""
    df = pd.read_csv(path)
    return df


def clean_appearances(df: pd.DataFrame) -> pd.DataFrame:
    """
    TODO: Thêm các bước làm sạch:
    - Kiểm tra missing values
    - Kiểm tra duplicate (player_id, game_id)
    - Kiểm tra datatype
    - Kiểm tra giá trị bất thường (minutes_played < 0, v.v.)
    """
    return df


def aggregate_performance(df: pd.DataFrame, min_minutes: int = 90) -> pd.DataFrame:
    """
    TODO: Tổng hợp theo player-season:
    - appearances (số trận)
    - minutes_played
    - goals, assists, yellow_cards, red_cards
    - goals_per_90, assists_per_90 (chỉ khi minutes_played >= min_minutes)
    """
    return df


def main():
    raw_path = "data/raw/appearances.csv"
    out_path = "data/processed/appearances_clean.csv"

    df = load_appearances(raw_path)
    print(f"[appearances] Rows loaded: {len(df)}")

    df_clean = clean_appearances(df)
    print(f"[appearances] Rows after cleaning: {len(df_clean)}")

    df_perf = aggregate_performance(df_clean)
    print(f"[appearances] Player-season rows: {len(df_perf)}")

    df_clean.to_csv(out_path, index=False)
    print(f"[appearances] Saved to {out_path}")


if __name__ == "__main__":
    main()
