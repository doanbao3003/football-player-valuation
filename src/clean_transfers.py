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

import pandas as pd


def load_transfers(path: str) -> pd.DataFrame:
    """Đọc transfers.csv."""
    df = pd.read_csv(path)
    return df


def clean_transfers(df: pd.DataFrame) -> pd.DataFrame:
    """
    TODO: Thêm các bước làm sạch:
    - Xử lý missing transfer_fee
    - Phân loại: free transfer, loan, paid transfer
    - Parse transfer_date sang datetime
    - Xác định season từ transfer_date
    - Kiểm tra duplicate
    """
    return df


def main():
    raw_path = "data/raw/transfers.csv"
    out_path = "data/processed/transfers_clean.csv"

    df = load_transfers(raw_path)
    print(f"[transfers] Rows loaded: {len(df)}")

    df_clean = clean_transfers(df)
    print(f"[transfers] Rows after cleaning: {len(df_clean)}")

    df_clean.to_csv(out_path, index=False)
    print(f"[transfers] Saved to {out_path}")


if __name__ == "__main__":
    main()
