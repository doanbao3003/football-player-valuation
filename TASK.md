# TASK.md — Tổng quan đồ án

## Đồ án CSC17104 — Định giá và chuyển nhượng cầu thủ bóng đá

---

## Mục tiêu

Project phân tích mối quan hệ giữa `market_value`, `transfer_fee`, hiệu suất thi đấu, tuổi, vị trí, câu lạc bộ, giải đấu và sự thay đổi giá trị cầu thủ theo thời gian. Mục tiêu cuối cùng là xây dựng một mô hình ML để dự đoán `future_market_value`.

**Nguồn dữ liệu:** [Player Scores — davidcariboo (Kaggle)](https://www.kaggle.com/datasets/davidcariboo/player-scores)\
Dữ liệu gồm 7 file CSV từ Transfermarkt. **Không commit CSV lên Git.**

---

## Sáu câu hỏi nghiên cứu

### Q1 — Tuổi và Market Value
Tuổi tác ảnh hưởng như thế nào đến giá trị thị trường của cầu thủ và mối quan hệ này có khác nhau giữa các vị trí không?

### Q2 — Performance và Market Value
Hiệu suất thi đấu có liên quan như thế nào đến giá trị thị trường của cầu thủ?

### Q3 — Competition / League
Thi đấu ở các giải đấu khác nhau có liên quan đến giá trị thị trường cao hơn hay không, sau khi xem xét tuổi và vị trí?

### Q4 — Market Value và Transfer Fee
Giá trị ước tính của các chuyên gia định giá quốc tế có phản ánh sát số tiền mua bán cầu thủ thực tế hay không: Liệu các câu lạc bộ ở các giải đấu lớn hàng đầu châu Âu (đặc biệt là Ngoại Hạng Anh) có xu hướng phải mua đắt hơn so với giá định giá, và các vị trí thi đấu khác nhau (như Tiền đạo so với Hậu vệ, Thủ môn) có mức độ chênh lệch giá mua khác nhau như thế nào?

### Q5 — Career Valuation
Giá trị thị trường của cầu thủ thay đổi như thế nào trong sự nghiệp, và những giai đoạn nào thường đi kèm với mức tăng/giảm lớn?

### Q6 — Machine Learning
Có thể dự đoán giá trị thị trường tương lai của cầu thủ dựa trên thông tin đã có trước thời điểm định giá hay không?

---

## Phân công

| Thành viên | Phần việc |
|-----------|-----------|
| **Phát** | Players + Valuations (`clean_players.py`, `clean_valuations.py`) |
| **Bảo** | Appearances + Games + Clubs + Competitions (`clean_appearances.py`) |
| **Thoại** | Transfers + Integration (`clean_transfers.py`, `build_player_season.py`) |

---

## Các giai đoạn

### Giai đoạn 1 — Tiền xử lý
- Xem chi tiết: [task_phase1.md](task_phase1.md)
- Output chính: `data/processed/player_season.csv`

### Giai đoạn 2 — Phân tích (Q1–Q5)
- Notebook: `notebooks/02_analysis.ipynb`

### Giai đoạn 3 — Machine Learning (Q6)
- Notebook: `notebooks/03_ml_question.ipynb`
