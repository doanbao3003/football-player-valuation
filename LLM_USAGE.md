# Nhật ký sử dụng AI trong đồ án (LLM_USAGE.md)

Nhật ký ghi lại quá trình sử dụng công cụ AI hỗ trợ học tập, gỡ lỗi, rà soát quy trình và cách các thành viên tự kiểm chứng kết quả theo quy định liêm chính học thuật của môn CSC17104.

---

## Đoàn Ngọc Bảo

### Giai đoạn 1 & 2 (31/10/2026 – 08/11/2026)
* **Công cụ:** Gemini / Antigravity
* **Đã hỏi gì:** Giải thích nguyên nhân và cách xử lý lỗi encoding UTF-8 trên terminal Windows, cảnh báo `FutureWarning` của `seaborn` (`palette` khi không truyền `hue`) và `Pandas4Warning` (`inplace`), cũng như cú pháp các hàm kiểm định phi tham số trong `scipy.stats` (`kruskal`, `mannwhitneyu`, `spearmanr`) và biểu thức chính quy `re` để chuẩn hóa chuỗi tiền tệ (`+£500k`, `£-2.00m`).
* **Cách áp dụng & tự chỉnh sửa:** Tự viết hàm xử lý cho `clean_clubs.py`, `clean_appearances.py` và các cell phân tích Q3, Q4 trong `02_analysis.ipynb`; tự chọn ngưỡng lọc (`900` phút, `6–10` bàn thắng), kiểm chứng lại số liệu sau khi chạy toàn bộ notebook từ đầu đến cuối.

### Giai đoạn 3 (10/11/2026 – 26/11/2026)
* **Công cụ:** Gemini / Antigravity
* **Đã hỏi gì:** Giải thích khái niệm chống rò rỉ dữ liệu theo mốc thời gian (`time-based split` và quy tắc chỉ `fit` tiền xử lý trên tập Train), nguyên lý biến đổi `log1p`/`expm1` cho dữ liệu giá trị lệch phải, và cách dùng các lớp `ColumnTransformer`, `TransformedTargetRegressor`, `TimeSeriesSplit` trong `scikit-learn`.
* **Cách áp dụng & tự chỉnh sửa:** Tự thiết kế hàm ghép cặp mùa `(t, t+1)` trong `build_ml_dataset.py`, bổ sung logic lọc mốc `30/06` trong `clean_appearances.py`, lọc ngưỡng tuổi/chiều cao trong `build_player_season.py`, và sửa Q5 (phần đối chiếu chuyển nhượng) sang dùng `transfer_market_value_in_eur` tại thời điểm chuyển nhượng; kiểm chứng lại toàn bộ kết quả chạy trên `03_ml_question.ipynb`.

---

## Nguyễn Quang Phát

### 18/11/2026 — Gemini qua Google Antigravity
Tham khảo cách tổ chức phần kiểm thử Q6, gồm biểu đồ phần dư, so sánh sai số theo nhóm và hoán vị đặc trưng. Gemini hỗ trợ viết một số đoạn mã cho notebook `03_q6_phat.ipynb` *(nay đã được tích hợp vào `notebooks/03_ml_question.ipynb`)* và gợi ý cách xử lý lỗi nạp thư viện trên Windows. Các chỉ số trong báo cáo được đối chiếu với kết quả chạy trên tập kiểm thử.

### 21/11/2026 — Codex
Tham khảo cách kiểm tra khóa và ngày trong dữ liệu, so sánh định giá theo tuổi và kiểm tra thời điểm có thể sử dụng các đặc trưng dự báo. Codex hỗ trợ sửa mã tiền xử lý, notebook Q1, Q5 và phần kiểm thử Q6, đồng thời cập nhật báo cáo Phase 3. Kết quả được kiểm tra bằng cách chạy mã trên dữ liệu đồ án; sửa cách tổng hợp số liệu thi đấu theo ngày chốt dự báo và cập nhật biểu đồ Q1.

---

## Huỳnh Chí Thoại

### Giai đoạn 1 (31/10/2026) - Gemini qua Google Antigravity
Hỏi về cách xử lý phí chuyển nhượng bị thiếu hoặc bằng 0, lọc dữ liệu vượt mốc thời gian và nguyên tắc kiểm tra trùng khóa chính khi ghép nhiều bảng dữ liệu.

### Giai đoạn 2 (05/11/2026 - 06/11/2026) - Gemini qua Google Antigravity
Hỏi về lý thuyết chọn kiểm định phi tham số (Spearman, Wilcoxon) cho dữ liệu lệch phải, cách dùng thang logarit khi vẽ biểu đồ phân tán và cách kiểm soát biến nhiễu theo giải đấu, vị trí.

### Giai đoạn 3 (11/11/2026) - Gemini qua Google Antigravity
Hỏi về nguyên tắc chống rò rỉ dữ liệu theo mốc thời gian, lý thuyết biến đổi log-log cho biến tài chính và sự khác biệt giữa hồi quy tuyến tính Ridge với mô hình cây HistGradientBoosting.

---

## Rà soát chung

### 26/11/2026 — Codex
Yêu cầu rà soát sáu câu hỏi theo đề môn học, kiểm tra các khác biệt giữa mã, output và `README.md`, đồng thời hỗ trợ sửa các lỗi trong quy trình kiểm chứng (xử lý `G/90` thiếu, kiểm tra độ nhạy theo khóa ghép, chia kiểm định chéo theo mùa). Kết quả được kiểm chứng bằng việc chạy tuần tự các ô notebook và đối chiếu tệp dự đoán.
