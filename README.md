# Football Player Valuation

## Đồ án CSC17104 — Lập trình cho Khoa học Dữ liệu (FIT - HCMUS)

Phân tích các yếu tố định giá cầu thủ bóng đá (thể hình, độ tuổi, hiệu suất thi đấu, bệ phóng câu lạc bộ, chuyển nhượng thực tế, quỹ đạo sự nghiệp) và xây dựng mô hình Machine Learning dự đoán giá trị thị trường của cầu thủ ở mùa giải kế tiếp ($t+1$).

---

## 1. Thành viên nhóm & Phân công nhiệm vụ

| Thành viên | MSSV | Câu hỏi sở hữu (2 câu/người) | Đóng góp kỹ thuật theo giai đoạn |
| :--- | :---: | :--- | :--- |
| **Đoàn Ngọc Bảo** | `[Điền MSSV]` | **Q2**, **Q3** | • **Phase 1:** `clean_appearances.py`, `clean_clubs.py`, `clean_competitions.py`<br>• **Phase 2:** Phân tích Q2, Q3 & tích hợp `02_analysis.ipynb`<br>• **Phase 3:** Chuẩn bị `build_ml_dataset.py` (P1) & tích hợp `03_ml_question.ipynb` (P4) |
| **Nguyễn Quang Phát** | `[Điền MSSV]` | **Q1**, **Q5** | • **Phase 1:** `clean_players.py`, `clean_valuations.py`<br>• **Phase 2:** Phân tích Q1, Q5<br>• **Phase 3:** Kiểm thử độc lập Test set, cắt mốc 30/06, Error Analysis & XAI (P3) |
| **Huỳnh Chí Thoại** | `[Điền MSSV]` | **Q4**, **Q6** | • **Phase 1:** `clean_transfers.py`, `build_player_season.py`<br>• **Phase 2:** Phân tích Q4<br>• **Phase 3:** Thiết kế Pipeline, Baseline & huấn luyện mô hình Q6 (P2) |

---

## 2. Dữ liệu & Công trình tham khảo (Dataset & Existing Work)

### 2.1. Thông tin Dataset
* **Tên bộ dữ liệu:** Football Data from Transfermarkt (`davidcariboo/player-scores`)
* **Nguồn:** [Kaggle — davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)
* **Tác giả:** David Cariboo
* **License:** [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)
* **Phiên bản:** v679 (cập nhật dữ liệu đến tháng 06–07/2026)
* **7 file CSV sử dụng từ `data/raw/`:** `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv` *(tổng hợp thành `player_season.csv` gồm **313,494** dòng $\times$ **38** cột; không commit CSV lên Git)*.

### 2.2. Khai báo các công trình / notebook công khai liên quan (Related Public Notebooks)
* `[Điền tên & link Kaggle notebook 1 đã tham khảo, nếu có]` — Mô tả ngắn cách tiếp cận của họ.
* `[Điền tên & link Kaggle notebook 2 đã tham khảo, nếu có]` — Mô tả ngắn cách tiếp cận của họ.
* **Điểm khác biệt của đồ án nhóm:**
  1. Không phân tích rời rạc trên từng bảng đơn lẻ mà tích hợp chuẩn hóa theo từng mùa giải `(player_id, season)` kèm kiểm soát khóa ngoại.
  2. Dùng định giá ghi cùng giao dịch (Q4), theo dõi cùng nhóm cầu thủ quanh đỉnh quan sát (Q5) và giới hạn biến đầu vào theo mốc `30/06` (Q6).
  3. Giới hạn mẫu tiền đạo theo bàn thắng và số phút ở Q3 và lượng hóa bất định bằng Bootstrap CI & kiểm định phi tham số.

---

## 3. Danh sách 6 câu hỏi nghiên cứu

| # | Câu hỏi nghiên cứu | Tiêu chí / Phương pháp chính |
| :---: | :--- | :--- |
| **Q1** | Giá trị thị trường của cầu thủ thay đổi thế nào theo **tuổi, vị trí, chiều cao và chân thuận**? | Tính tuổi tại ngày định giá, Bootstrap 95% CI, kiểm soát tuổi 25–28 & $\ge 900$ phút (`D3, D4, D5`) |
| **Q2** | Định giá trung vị khác nhau thế nào giữa các nhóm số phút và **G/90**, và giữa các nhóm phong cách đóng góp bàn thắng? | Bốn nhóm theo ngưỡng, loại G/90 thiếu, kiểm tra độ nhạy và đối chiếu nhóm $<450$p vs $\ge 1,800$p, tương quan Spearman (`D3, D5, D6`) |
| **Q3** | Trong nhóm tiền đạo ghi **6–10 bàn** và chơi từ **900 phút**, định giá trung vị khác nhau thế nào giữa các nhóm CLB? | Ghép theo CLB tại lần định giá, đối chiếu theo CLB thi đấu trong mùa, thống kê trung vị và kiểm định hạng (`D1, D3, D4, D5, D6`) |
| **Q4** | Định giá Transfermarkt tại thời điểm chuyển nhượng phản ánh sát phí chuyển nhượng thực tế đến mức nào, và tỷ số phí trên định giá của **Ngoại Hạng Anh** so với các giải khác ra sao? | Dùng `transfer_market_value_in_eur` tại ngày chuyển nhượng, ghép giải theo CLB mua và tách nhóm chưa rõ giải (`D1, D3, D5, D6`) |
| **Q5** | Giá trị cầu thủ biến động thế nào quanh năm đỉnh cao (**balanced cohort**) và qua các nhóm tuổi liên tiếp? | Cohort cân bằng 7 mùa (`[-3, +3]`), chuỗi mùa liên tiếp (`D2, D3, D5`) |
| **Q6** | *(Machine Learning)* Có thể dự đoán giá trị thị trường ở mùa giải kế tiếp ($t+1$) dựa trên thông tin có sẵn trước mốc `30/06` của mùa $t$ hay không? | Chia tập và bốn fold CV theo mùa, `Ridge (Log-Log)` vs `HistGradientBoosting` vs Trivial Baseline, Error Analysis & Permutation Importance |

---

## 4. Các phát hiện then chốt (Key Findings)

1. **Đỉnh tuổi & thể hình (Q1):** Định giá trung vị đạt đỉnh sớm nhất ở **tuổi 27** với Tiền đạo và Tiền vệ (`0.80M EUR`) và **tuổi 28** với Hậu vệ (`0.75M`) và Thủ môn (`0.50M`). Trong nhóm tuổi 25–28 đủ 900 phút, Tiền đạo chân trái (`2.20M`) nhỉnh hơn chân phải (`2.00M`), còn Thủ môn cao $\ge 186\text{cm}$ (`1.50M`) cao hơn nhóm `178–185cm` (`1.20M`).
2. **Số phút và G/90 (Q2):** Nhóm "Cày ải bền bỉ" ($\ge 1,350$p, `2.50M EUR`) có trung vị gấp **2.5 lần** nhóm "Bùng nổ ngắn hạn" (`1.00M EUR`). Cầu thủ có `G/90 >= 0.8` nhưng đá $<450$p chỉ đạt `0.75M`, thấp hơn **53.3 lần** so với nhóm duy trì $\ge 1,800$p (`40.00M EUR`).
3. **Định giá theo nhóm CLB (Q3):** Trong **3.889 cặp cầu thủ–mùa** của tiền đạo ghi 6–10 bàn và chơi từ 900 phút, trung vị là **18,00 so với 1,25 triệu EUR** (14,4×). Khi ghép theo CLB thi đấu trong mùa, tỷ số là 15,0×. Phân tầng dùng bản chụp CLB năm 2026.
4. **EPL Tax & Độ sát định giá (Q4):** Đối chiếu `15,687` thương vụ có định giá tại thời điểm chuyển nhượng, giá chuyên gia tương quan chặt với phí thực tế ($\rho = 0.8151, r = 0.8849$, tỷ số trung vị `0.95x`). Có **24,63%** giao dịch trong biên ±20%. Tỷ số trung vị EPL là **1,35×** và là **1,33×** khi đối chiếu trên 16.285 giao dịch đủ dữ liệu ở cấp thương vụ. Các giao dịch chưa rõ giải của CLB mua được hiển thị riêng.
5. **Quỹ đạo sự nghiệp & Dự báo ML (Q5 & Q6):** Trên cohort cân bằng `2,627` cầu thủ quanh đỉnh (`[-3, +3]`), tỷ trọng giữ giá sau 3 năm (`40.0%`) cao hơn 3 năm trước đỉnh (`27.8%`); từ tuổi 29 trở lên, ~70% cặp mùa giảm giá (`-20%` đến `-33.3%`). Ở bài toán ML cắt mốc `30/06` trên tập Test `2023–2024` (`34,423` dòng), **Ridge Regression (Log-Log, alpha = 100)** có MAE thấp nhất (`R²: 0.8264` vs `0.8168`, **MAE giảm `7.49%`** từ `1.1617M` xuống `1.0747M EUR`).

---

## 5. Cấu trúc thư mục

```text
football-player-valuation/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── slides.pdf                        # Slide thuyết trình (Phase 4)
├── data/
│   ├── raw/                          # 7 file CSV gốc từ Kaggle (không commit)
│   └── processed/                    # Dữ liệu đã xử lý (không commit CSV) + ML_FEATURE_SCHEMA.md
├── src/                              # Module tiền xử lý & tạo dataset ML
│   ├── clean_players.py
│   ├── clean_valuations.py
│   ├── clean_appearances.py
│   ├── clean_clubs.py
│   ├── clean_competitions.py
│   ├── clean_transfers.py
│   ├── build_player_season.py
│   └── build_ml_dataset.py
├── notebooks/
│   ├── 01_collection_exploration.ipynb
│   ├── 02_analysis.ipynb
│   └── 03_ml_question.ipynb
└── results/
    └── figures/                      # Các biểu đồ phân tích Q6
```

---

## 6. Hướng dẫn cài đặt và chạy lại toàn bộ dự án

### Bước 1: Tạo môi trường Conda
```bash
conda env create -f environment.yml
conda activate football-valuation
```

### Bước 2: Tải dữ liệu gốc
Tải dataset [Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) và giải nén 7 file CSV (`players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv`) vào `data/raw/`.

### Bước 3: Chạy pipeline tiền xử lý (`src/`) theo đúng thứ tự
```bash
python src/clean_players.py
python src/clean_valuations.py
python src/clean_clubs.py
python src/clean_competitions.py
python src/clean_transfers.py
python src/clean_appearances.py
python src/build_player_season.py
python src/build_ml_dataset.py
```

### Bước 4: Mở và chạy tuần tự 3 Jupyter Notebooks
1. `notebooks/01_collection_exploration.ipynb`
2. `notebooks/02_analysis.ipynb`
3. `notebooks/03_ml_question.ipynb`
