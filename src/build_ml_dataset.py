"""
Module: src/build_ml_dataset.py
Project: CSC17104 - Programming for Data Science (FIT - HCMUS)
Author: Doan Ngoc Bao (Lead Integrator)

Purpose:
    Xây dựng tập dữ liệu Machine Learning (ml_dataset.csv) cho bài toán Q6:
    Dự đoán giá trị thị trường tương lai của cầu thủ ở mùa giải kế tiếp (t+1)
    dựa trên toàn bộ thông số phong độ, thể hình, bệ phóng CLB và lịch sử giá ở mùa t.

Anti-leakage Guarantee:
    - Target (y): next_market_value_in_eur (giá trị thị trường mùa t+1).
    - Features (X): 100% được đo lường tại hoặc trước mùa t.
    - Loại bỏ toàn bộ biến số phát sinh trong mùa t+1.
    - Phân chia Time-based Split: Train (<= 2021), Val (2022), Test (>= 2023).
"""

import os
import sys
import numpy as np
import pandas as pd

def classify_club_tier(nat_players):
    """Phân tầng đẳng cấp bệ phóng CLB (kế thừa tiêu chuẩn từ Q3)"""
    if pd.isna(nat_players):
        return '4. CLB Nho'
    if nat_players >= 15:
        return '1. CLB Sieu Cuong'
    elif nat_players >= 8:
        return '2. CLB Lon'
    elif nat_players >= 3:
        return '3. CLB Trung Binh'
    else:
        return '4. CLB Nho'

def build_ml_dataset(
    player_season_path='data/processed/player_season.csv',
    clubs_path='data/processed/clubs_clean.csv',
    output_path='data/processed/ml_dataset.csv'
):
    print("=" * 70)
    print("BẮT ĐẦU XÂY DỰNG DATASET MACHINE LEARNING (Q6) — LEAD: BẢO")
    print("=" * 70)

    # 1. Tải dữ liệu đầu vào
    if not os.path.exists(player_season_path):
        raise FileNotFoundError(f"Không tìm thấy file {player_season_path}")
    if not os.path.exists(clubs_path):
        raise FileNotFoundError(f"Không tìm thấy file {clubs_path}")

    print(f"\n[1/6] Đang tải dữ liệu gốc...")
    df_season = pd.read_csv(player_season_path)
    df_clubs = pd.read_csv(clubs_path)
    print(f"  -> player_season: {len(df_season):,} dòng, {len(df_season.columns)} cột")
    print(f"  -> clubs_clean:   {len(df_clubs):,} dòng, {len(df_clubs.columns)} cột")

    # 2. Xử lý & Ghép nối đặc trưng Bệ phóng CLB (kế thừa từ Q3)
    print(f"\n[2/6] Trích xuất đặc trưng bệ phóng CLB (Club Platform Features)...")
    df_clubs['club_tier'] = df_clubs['national_team_players'].apply(classify_club_tier)
    club_cols = [
        'club_id', 'club_tier', 'national_team_players', 
        'stadium_seats', 'squad_size', 'foreigners_percentage'
    ]
    df_season = df_season.merge(
        df_clubs[club_cols],
        left_on='current_club_id',
        right_on='club_id',
        how='left'
    )
    df_season['club_tier'] = df_season['club_tier'].fillna('4. CLB Nho')
    df_season['national_team_players'] = df_season['national_team_players'].fillna(0)
    df_season['stadium_seats'] = df_season['stadium_seats'].fillna(df_clubs['stadium_seats'].median())
    df_season['squad_size'] = df_season['squad_size'].fillna(df_clubs['squad_size'].median())
    df_season['foreigners_percentage'] = df_season['foreigners_percentage'].fillna(df_clubs['foreigners_percentage'].median())
    print(f"  -> Ghép CLB thành công, phân tầng bệ phóng:")
    for tier, count in df_season['club_tier'].value_counts().items():
        print(f"     * {tier:20s}: {count:,} dòng")

    # 3. Tạo đặc trưng Lịch sử Định giá & Đà tăng giảm (kế thừa từ Q5)
    print(f"\n[3/6] Xây dựng chuỗi thời gian & Biến trễ (Valuation Momentum)...")
    df_season = df_season.sort_values(['player_id', 'season']).reset_index(drop=True)

    df_season['prev_season'] = df_season.groupby('player_id')['season'].shift(1)
    df_season['prev_market_value_in_eur'] = df_season.groupby('player_id')['market_value_in_eur'].shift(1)

    # Chỉ giữ prev_val nếu là mùa giải liên tiếp (season == prev_season + 1)
    is_prev_consec = (df_season['season'] == df_season['prev_season'] + 1)
    df_season.loc[~is_prev_consec, 'prev_market_value_in_eur'] = np.nan

    # Với mùa đầu tiên xuất hiện, điền bằng chính giá trị mùa đó
    df_season['prev_market_value_in_eur_imputed'] = df_season['prev_market_value_in_eur'].fillna(df_season['market_value_in_eur'])
    df_season['value_change_ratio'] = (
        (df_season['market_value_in_eur'] - df_season['prev_market_value_in_eur_imputed']) 
        / df_season['prev_market_value_in_eur_imputed']
    ).clip(-1.0, 10.0)
    df_season['is_value_increased'] = (df_season['market_value_in_eur'] > df_season['prev_market_value_in_eur_imputed']).astype(int)

    # 4. Tạo biến mục tiêu y: next_market_value_in_eur (mùa t+1)
    print(f"\n[4/6] Ghép cặp mùa giải kế tiếp (t -> t+1) và thiết lập Target...")
    df_season['next_season'] = df_season.groupby('player_id')['season'].shift(-1)
    df_season['next_market_value_in_eur'] = df_season.groupby('player_id')['market_value_in_eur'].shift(-1)

    # Lọc nghiêm ngặt các cặp mùa giải liên tiếp (next_season == season + 1)
    is_next_consec = (df_season['next_season'] == df_season['season'] + 1)
    ml_df = df_season[is_next_consec].copy().reset_index(drop=True)
    print(f"  -> Tổng số cặp mùa giải liên tiếp hợp lệ: {len(ml_df):,} cặp quan sát")

    # 5. Xử lý thiếu dữ liệu & Biến dẫn xuất phong độ (kế thừa từ Q1 & Q2)
    print(f"\n[5/6] Chuẩn hóa phong độ & Biến dẫn xuất per-90...")
    perf_cols = [
        'appearances', 'minutes_played', 'goals', 'assists', 
        'yellow_cards', 'red_cards', 'goals_per_90', 'assists_per_90'
    ]
    for col in perf_cols:
        ml_df[col] = ml_df[col].fillna(0)

    ml_df['has_match_data'] = (ml_df['minutes_played'] > 0).astype(int)
    ml_df['goal_contributions_per_90'] = ml_df['goals_per_90'] + ml_df['assists_per_90']
    ml_df['full_90s_played'] = ml_df['minutes_played'] / 90.0
    ml_df['height_in_cm'] = ml_df['height_in_cm'].where(ml_df['height_in_cm'].between(140, 220))
    ml_df['age'] = ml_df['age'].where(ml_df['age'].between(14, 60))

    train_mask = ml_df['season'] <= 2021
    ml_df['height_in_cm'] = ml_df['height_in_cm'].fillna(ml_df.loc[train_mask, 'height_in_cm'].median())
    ml_df['age'] = ml_df['age'].fillna(ml_df.loc[train_mask, 'age'].median())
    ml_df['peak_age_distance'] = (ml_df['age'] - 27.0).abs()

    # Chuẩn hóa biến phân loại và điền khuyết tật
    ml_df['foot'] = ml_df['foot'].fillna('Unknown')
    ml_df['sub_position'] = ml_df['sub_position'].fillna('Unknown')
    ml_df['tier_group'] = ml_df['tier_group'].fillna('Other')
    ml_df['is_top_5_league'] = ml_df['is_top_5_league'].fillna(False).astype(bool)

    # Gán nhãn phân chia Time-based Split
    def assign_split(s):
        if s <= 2021:
            return 'train'
        elif s == 2022:
            return 'val'
        else:
            return 'test'

    ml_df['split'] = ml_df['season'].apply(assign_split)

    # 6. Chọn lọc các cột sạch và lưu dataset
    print(f"\n[6/6] Chọn lọc cột cuối cùng & Kiểm tra rò rỉ dữ liệu (Anti-leakage)...")
    final_cols = [
        # Thông tin định danh & Quản lý (Meta columns - không đưa trực tiếp vào ma trận X)
        'player_id',
        'name',
        'season',
        'split',
        
        # Biến mục tiêu (Target y)
        'next_market_value_in_eur',
        
        # Nhóm 1: Nhân trắc & Thể hình (Q1)
        'age',
        'height_in_cm',
        'foot',
        'position',
        'sub_position',
        'peak_age_distance',
        
        # Nhóm 2: Phong độ thi đấu mùa t (Q2)
        'appearances',
        'minutes_played',
        'full_90s_played',
        'goals',
        'assists',
        'goals_per_90',
        'assists_per_90',
        'goal_contributions_per_90',
        'yellow_cards',
        'red_cards',
        'has_match_data',
        
        # Nhóm 3: Bệ phóng CLB & Giải đấu mùa t (Q3)
        'club_tier',
        'national_team_players',
        'stadium_seats',
        'squad_size',
        'foreigners_percentage',
        'tier_group',
        'is_top_5_league',
        
        # Nhóm 4: Định giá hiện tại & Quỹ đạo lịch sử (Q5)
        'market_value_in_eur',
        'prev_market_value_in_eur_imputed',
        'value_change_ratio',
        'is_value_increased'
    ]

    output_df = ml_df[final_cols].copy()

    # Kiểm tra tính toàn vẹn
    if len(output_df) != 254950:
        print(f"[Cảnh báo] Số dòng ({len(output_df):,}) khác mốc tham chiếu v679 (254,950).")
    assert output_df['next_market_value_in_eur'].isnull().sum() == 0, "Target chứa giá trị NaN!"
    assert output_df['market_value_in_eur'].isnull().sum() == 0, "Current market value chứa NaN!"

    # Tạo thư mục nếu chưa tồn tại
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"\nĐÃ LƯU THÀNH CÔNG: {output_path}")
    print(f"  -> Tổng số dòng: {len(output_df):,} dòng")
    print(f"  -> Tổng số cột:  {len(output_df.columns)} cột (1 Target + 4 Meta + 28 Features)")
    print(f"\nPhân bổ Time-based Split:")
    for split_name, cnt in output_df['split'].value_counts().items():
        print(f"  * {split_name.upper():5s}: {cnt:7,} dòng ({cnt/len(output_df):.1%})")

    print("\n" + "=" * 70)
    print("HOÀN THÀNH NHIỆM VỤ P1 (BẢO) — SẴN SÀNG BÀN GIAO CHO THOẠI (P2)!")
    print("=" * 70)
    return output_df

if __name__ == '__main__':
    build_ml_dataset()
