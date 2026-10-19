# Football Player Valuation

## Đồ án CSC17104 — Định giá và chuyển nhượng cầu thủ bóng đá

### Giới thiệu

Project phân tích mối quan hệ giữa **market value**, **transfer fee**, hiệu suất thi đấu, tuổi, vị trí, câu lạc bộ, giải đấu và sự thay đổi giá trị cầu thủ theo thời gian. Mục tiêu cuối cùng là xây dựng một mô hình Machine Learning để dự đoán `future_market_value`.

Dữ liệu được lấy từ **Transfermarkt** thông qua Kaggle:

> 📦 **Dataset:** [Player Scores — davidcariboo](https://www.kaggle.com/datasets/davidcariboo/player-scores)
>
> Gồm 7 file CSV: `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv`.
>
> ⚠️ **Lưu ý:** Dataset không được commit lên repository. Tải về từ Kaggle và đặt vào `data/raw/`.

---

### Cấu trúc thư mục

```
football-player-valuation/
├── README.md
├── TASK.md
├── task_phase1.md
├── environment.yml
├── LLM_USAGE.md
├── .gitignore
├── data/
│   ├── raw/              # Dữ liệu gốc (không commit lên Git)
│   └── processed/        # Dữ liệu sau tiền xử lý
├── src/                  # Script Python tiền xử lý
├── notebooks/            # Jupyter Notebooks phân tích
└── results/
    ├── figures/          # Biểu đồ
    └── tables/           # Bảng kết quả
```

---

### Các câu hỏi nghiên cứu

| # | Câu hỏi |
|---|---------|
| Q1 | Tuổi và Market Value |
| Q2 | Performance và Market Value |
| Q3 | Competition / League |
| Q4 | Market Value và Transfer Fee |
| Q5 | Career Valuation |
| Q6 | Machine Learning dự đoán Market Value |

Chi tiết xem trong [TASK.md](TASK.md) và [task_phase1.md](task_phase1.md).

---

### Cài đặt môi trường

```bash
conda env create -f environment.yml
conda activate football-valuation
```

---

### Tải dataset

1. Đăng nhập [Kaggle](https://www.kaggle.com) và vào trang dataset:
   **[Player Scores — davidcariboo](https://www.kaggle.com/datasets/davidcariboo/player-scores)**
2. Click **Download** → giải nén vào `data/raw/`.
3. Kiểm tra có đủ 7 file: `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv`.

> ⚠️ Không commit CSV lên Git (đã có trong `.gitignore`).

---

### Thành viên nhóm

- **Phát** — Players + Valuations
- **Bảo** — Appearances + Games + Clubs + Competitions
- **Thoại** — Transfers + Integration

---

### Giai đoạn

- **Giai đoạn 1**: Tiền xử lý dữ liệu *(đang thực hiện)*
- **Giai đoạn 2**: Phân tích (Q1–Q5)
- **Giai đoạn 3**: Machine Learning (Q6)
