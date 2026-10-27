# Football Player Valuation

## Đồ án CSC17104 — Định giá và chuyển nhượng cầu thủ bóng đá

### Giới thiệu

Project phân tích mối quan hệ giữa **market value**, **transfer fee**, hiệu suất thi đấu, tuổi, vị trí, câu lạc bộ, giải đấu và sự thay đổi giá trị cầu thủ theo thời gian. Mục tiêu cuối cùng là xây dựng một mô hình Machine Learning để dự đoán `future_market_value`.

---

### Dataset

> 📦 **Football Data from Transfermarkt**
> - **Nguồn:** [Kaggle — davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)
> - **Tác giả:** David Cariboo
> - **License:** [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)
> - **Phiên bản:** v679
> - **Cập nhật lần cuối:** 05/09/2026 (dữ liệu hiện tại đến ngày 06/07/2026)
> - **Kích thước:** ~234 MB (file zip) / **~900 MB – 1 GB sau khi giải nén**
>
> ⚠️ **Lưu ý về trạng thái dữ liệu:** Pipeline thu thập tự động đã tạm dừng từ giữa tháng 7/2026.
> Dữ liệu hiện tại: `games` đến 06/07/2026, `appearances` đến 28/06/2026, `player_valuations` đến 12/06/2026.
> Dữ liệu trước thời điểm đó **không bị ảnh hưởng**.

#### Quy mô dataset

| Thực thể | Số lượng |
|----------|----------|
| Games | 88,000+ |
| Clubs | 790+ |
| Players | 50,000+ |
| Player market valuations | 650,000+ |
| Player appearances | 1,890,000+ |
| Transfer records | 175,000+ |
| Game events | 1,270,000+ |

#### Danh sách file CSV đầy đủ

| File | Mô tả |
|------|-------|
| `competitions.csv` | Các giải đấu và giải vô địch được theo dõi |
| `games.csv` | Một dòng/trận đấu: tỷ số, khán giả, trọng tài |
| `clubs.csv` | Thông tin CLB: quy mô đội hình, sân vận động |
| `players.csv` | Hồ sơ cầu thủ: vị trí, giá trị thị trường |
| `player_valuations.csv` | Lịch sử giá trị thị trường theo từng cầu thủ |
| `appearances.csv` | Một dòng/cầu thủ/trận: bàn thắng, kiến tạo, thẻ |
| `game_events.csv` | Sự kiện trong trận: bàn thắng, thẻ, thay người |
| `game_lineups.csv` | Đội hình xuất phát và dự bị theo từng trận |
| `club_games.csv` | Thống kê cấp CLB theo từng trận |
| `transfers.csv` | Chuyển nhượng cầu thủ giữa các CLB kèm phí |
| `countries.csv` | Quốc gia với liên đoàn và thống kê tổng hợp |
| `national_teams.csv` | ĐTQG với xếp hạng FIFA và thông tin đội hình |

> 📌 **7 file được sử dụng trong đồ án này:** `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv`.
>
> ⚠️ **Không commit CSV lên repository** (đã có trong `.gitignore`).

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
   **[Football Data from Transfermarkt — davidcariboo](https://www.kaggle.com/datasets/davidcariboo/player-scores)**
2. Click **Download** (~246 MB) → giải nén vào `data/raw/`.
3. Kiểm tra có đủ 7 file cần dùng: `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv`.

Hoặc dùng Kaggle CLI:

```bash
kaggle datasets download -d davidcariboo/player-scores
unzip player-scores.zip -d data/raw/
```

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
