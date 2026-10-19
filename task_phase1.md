# TASK.md — Giai đoạn 1: Tiền xử lý dữ liệu
## Đồ án CSC17104 — Định giá và chuyển nhượng cầu thủ bóng đá

---

# 1. Mục tiêu cuối của project

Project tập trung vào mối quan hệ giữa `market_value`, `transfer_fee`, hiệu suất thi đấu,
tuổi, vị trí, CLB, giải đấu và sự thay đổi giá trị cầu thủ theo thời gian; cuối cùng xây
dựng một mô hình ML để dự đoán `future_market_value`.

Giai đoạn 1 **không phải là phân tích kết quả**. Mục tiêu của giai đoạn này là biến dữ liệu
raw thành dữ liệu sạch, nhất quán, có thể JOIN và có cấu trúc phù hợp để giai đoạn 2 trả lời
Q1–Q5 và giai đoạn 3 xây dựng Q6.

---

# 2. Sáu câu hỏi nghiên cứu của project

> Các câu hỏi dưới đây là câu hỏi do nhóm xây dựng dựa trên dataset; đề môn không cung cấp
> sẵn Q1–Q6.

### Q1 — Tuổi và Market Value
Tuổi tác ảnh hưởng như thế nào đến giá trị thị trường của cầu thủ và mối quan hệ này
có khác nhau giữa các vị trí không?

### Q2 — Performance và Market Value
Hiệu suất thi đấu có liên quan như thế nào đến giá trị thị trường của cầu thủ?

### Q3 — Competition / League
Thi đấu ở các giải đấu khác nhau có liên quan đến giá trị thị trường cao hơn hay không,
sau khi xem xét tuổi và vị trí?

### Q4 — Market Value và Transfer Fee
Giá trị thị trường của Transfermarkt phản ánh phí chuyển nhượng thực tế đến mức nào?

### Q5 — Career Valuation
Giá trị thị trường của cầu thủ thay đổi như thế nào trong sự nghiệp, và những giai đoạn nào
thường đi kèm với mức tăng/giảm lớn?

### Q6 — Machine Learning
Có thể dự đoán giá trị thị trường tương lai của cầu thủ dựa trên thông tin đã có trước
thời điểm định giá hay không?

---

# 3. Vai trò của Giai đoạn 1

Tất cả công việc ở giai đoạn 1 phải hướng tới một mục tiêu chung:

```text
RAW DATA
   ↓
CLEAN + STANDARDIZE
   ↓
CHECK KEYS + DATES + MISSING + DUPLICATES
   ↓
AGGREGATE / DERIVE NECESSARY VARIABLES
   ↓
JOIN
   ↓
PLAYER-SEASON DATASET
   ↓
READY FOR Q1–Q5
   ↓
READY TO CONSTRUCT ML DATA FOR Q6
```

---

# 4. Phân công Giai đoạn 1


## Phát — Players + Valuations

### Công việc

- Làm sạch `players.csv`.
- Làm sạch `player_valuations.csv`.
- Kiểm tra:
  - missing values;
  - duplicate;
  - datatype;
  - date;
  - `player_id`.
- Chuẩn hóa:
  - `age`;
  - `position`;
  - `market_value`;
  - `valuation_date`.
- Xác định cách quy đổi valuation về `season`.
- Tạo dữ liệu nền ở cấp `player-season` gồm các thông tin cần thiết:

```text
player_id
season
age
position
market_value
valuation_date
```

### Deliverables

```text
players_clean.csv
valuations_clean.csv
code/notebook preprocessing
```

Kèm theo:

- row count trước → sau;
- các quyết định xử lý missing/duplicate;
- các quyết định xử lý datatype/date;
- cách xác định `season`;
- giải thích các trường hợp dữ liệu bất thường.

### Hướng tới các câu hỏi

Phần dữ liệu này đặc biệt quan trọng cho:

```text
Q1 → age + position + market_value
Q5 → market_value + valuation_date + season
Q6 → previous/current market_value + age + position
```

---

# 5. Bảo — Appearances + Games + Clubs + Competitions

### Công việc

- Làm sạch `appearances.csv`.
- Kiểm tra `games.csv`.
- Chuẩn hóa `clubs.csv`.
- Chuẩn hóa `competitions.csv`.
- Kiểm tra các khóa:

```text
player_id
game_id
club_id
competition_id
```

- Kiểm tra sự nhất quán giữa các bảng.
- Tổng hợp performance theo `player-season`.

Các biến chính:

```text
appearances
minutes_played
goals
assists
yellow_cards
red_cards
```

- Nếu dữ liệu phù hợp, tạo:

```text
goals_per_90
assists_per_90
```

- Kiểm tra cầu thủ có quá ít phút thi đấu trước khi sử dụng các chỉ số `per_90`.

### Deliverables

```text
appearances_clean.csv
performance_by_player_season
code/notebook preprocessing
```

Kèm theo:

- row count trước → sau;
- các quyết định cleaning;
- định nghĩa/công thức của từng biến performance;
- kiểm tra khóa JOIN;
- cách xử lý dữ liệu thiếu hoặc bất thường.

### Hướng tới các câu hỏi

```text
Q2 → performance + player-season
Q3 → competition/league + player-season
Q6 → performance features
```

---

# 6. Thoại — Transfers + Integration

### Công việc

- Làm sạch `transfers.csv`.
- Kiểm tra:

```text
player_id
transfer_date
old_club
new_club
transfer_fee
```

- Xác định rõ cách xử lý:
  - missing transfer fee;
  - free transfer;
  - loan;
  - giao dịch không có phí rõ ràng.
- Kiểm tra JOIN giữa:

```text
players
valuations
appearances
transfers
clubs
competitions
```

- Kiểm tra:
  - unmatched keys;
  - duplicate sau JOIN;
  - row count trước/sau JOIN;
  - vấn đề về thời gian giữa valuation, performance và transfer.
- Xây dựng phiên bản đầu của `player_season.csv`.

### Deliverables

```text
transfers_clean.csv
player_season.csv
JOIN report
code/notebook preprocessing
```

JOIN report cần ghi:

```text
bảng A + bảng B
→ số dòng trước JOIN
→ số dòng sau JOIN
→ số unmatched keys
→ số duplicate phát sinh (nếu có)
→ cách xử lý
```

### Hướng tới các câu hỏi

```text
Q4 → transfer_fee + market_value
Q5 → transfer/time information
Q6 → historical information + temporal features
```

---

# 7. Chuẩn đầu ra chung của Giai đoạn 1

Sau khi mỗi thành viên hoàn thành phần riêng, cả nhóm phải thống nhất một schema chung.

Dataset trung tâm:

```text
data/processed/
├── players_clean.csv
├── valuations_clean.csv
├── transfers_clean.csv
├── appearances_clean.csv
└── player_season.csv
```

Trong đó `player_season.csv` là dataset quan trọng nhất để bước sang phân tích.

Mục tiêu khái quát:

```text
player_id + season
        ↓
 ┌─────────────────────┐
 │ age                 │
 │ position            │
 │ market_value        │
 │ performance         │
 │ competition         │
 │ club                │
 │ transfer information│
 └─────────────────────┘
```

Không nhất thiết mọi cột phải nằm trong một bảng ngay từ đầu. Điều quan trọng là các bảng
phải có khóa và định nghĩa thống nhất để có thể xây dựng dataset phân tích.

---

# 8. Các nguyên tắc bắt buộc khi preprocessing


## 8.1. Không tự ý thay đổi định nghĩa biến

Cả nhóm phải thống nhất định nghĩa của:

```text
player
season
appearance
market_value
transfer_fee
```

Nếu một thành viên thay đổi cách tính, phải thông báo cho cả nhóm.

---

## 8.2. Kiểm tra JOIN bằng ID

Không được mặc định rằng JOIN thành công chỉ vì code chạy không báo lỗi.

Phải kiểm tra:

```text
player_id
game_id
club_id
competition_id
```

và thống kê unmatched keys.

---

## 8.3. Thời gian phải được thống nhất

Các bảng có thể sử dụng những mốc thời gian khác nhau:

```text
valuation_date
transfer_date
game_date
season
```

Phải xác định cách đưa chúng về cùng đơn vị thời gian để sau này có thể phân tích
`player-season`.

Đặc biệt không được dùng thông tin của tương lai để tạo feature cho quá khứ.

---

## 8.4. Per-90 phải có điều kiện

Không nên tính và sử dụng `goals_per_90` hoặc `assists_per_90` một cách máy móc cho
cầu thủ có số phút thi đấu quá thấp.

Cần thống nhất một quy tắc xử lý và ghi lại lý do.

---


# 9. Kết quả mong muốn Giai đoạn 1


Mục tiêu:

```text
RAW DATA
   ↓
DỮ LIỆU SẠCH
   ↓
ĐỊNH NGHĨA THỐNG NHẤT
   ↓
JOIN ĐƯỢC
   ↓
PLAYER-SEASON
   ↓
         ┌───────────────┐
         ↓               ↓
      Q1–Q5             Q6
      Analysis           ML
```

