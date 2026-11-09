# KẾ HOẠCH CHI TIẾT GIAI ĐOẠN 3: MACHINE LEARNING (Q6)
## Đồ án CSC17104 — Lập trình Khoa học Dữ liệu (FIT - HCMUS)
### Thời gian thực hiện: **08:00 ngày 10/11/2026 — 23:59 ngày 14/11/2026 (5 ngày)**
### File thực hiện chính: `notebooks/03_ml_question.ipynb`
*(Lưu ý: Giai đoạn 3 chỉ tập trung xây dựng mô hình ML Q6 và hoàn thiện notebook 03; slide thuyết trình và luyện tập vấn đáp sẽ tách thành Giai đoạn 4 riêng).*

---

## 1. Mục tiêu Giai đoạn 3

Giai đoạn 3 tập trung giải quyết câu hỏi nghiên cứu số 6 (**Q6 — Machine Learning**): Xây dựng mô hình học máy dự đoán giá trị thị trường của cầu thủ ở mùa giải kế tiếp (`future_market_value` tại mùa $t+1$) dựa trên dữ liệu phong độ, thể hình, bệ phóng CLB và lịch sử định giá tại mùa $t$.

### Tiêu chuẩn chất lượng bắt buộc (theo đề cương môn học):
1. **Bài toán thực tế & Chống rò rỉ dữ liệu (Anti-leakage):**
   * Định nghĩa rõ người dùng: Giám đốc thể thao / Tuyển trạch viên cần dự báo giá tương lai để săn tài năng hoặc gia hạn hợp đồng.
   * Chỉ sử dụng dữ liệu có sẵn tại mùa giải $t$. Tuyệt đối không dùng bất kỳ thông tin nào phát sinh trong mùa $t+1$ ngoài nhãn mục tiêu ($y$).
2. **Phân chia tập dữ liệu theo thời gian (Time-based Split):**
   * Dữ liệu bóng đá mang tính chuỗi thời gian, không dùng random split.
   * Train set ($\le 2021$), Validation set ($2022$), Test set độc lập ($2023 - 2024$).
3. **So sánh tối thiểu 2 mô hình và 1 Trivial Baseline trong Scikit-learn Pipeline:**
   * Trivial Baseline: $\hat{y}_{t+1} = y_t$ (dự đoán bằng đúng giá mùa hiện tại làm ngưỡng cơ sở).
   * Mô hình 1 (Tuyến tính): `Ridge Regression` (kèm log1p target transform).
   * Mô hình 2 (Phi tuyến / Cây quyết định): `LightGBM Regressor` (hoặc `HistGradientBoostingRegressor`).
   * Toàn bộ tiền xử lý (Imputer, Scaler, OneHot) đóng gói 100% trong `sklearn.pipeline.Pipeline`.
4. **Thước đo đánh giá đa chiều (Justified Metrics):**
   * Đánh giá qua $R^2$, MAE (triệu EUR), RMSE, MedAE; chứng minh vượt trội hơn baseline.
5. **Phân tích sai số chuyên sâu (Error Analysis):**
   * Vẽ biểu đồ phân bố phần dư (Residual plot) và tương quan Thực tế vs Dự đoán ($y=x$).
   * Phân tích sai số theo nhóm tuổi (`<21`, `21-24`, `25-28`, `29-32`, `33+`) và theo vị trí thi đấu; mổ xẻ 3 ca ngoại lệ (Extreme Outliers).
6. **Giải thích mô hình (Interpretability):**
   * Áp dụng `Permutation Feature Importance` xác định Top các biến số chi phối giá trị và rút ra khuyến nghị thực tiễn.

---

## 2. Phân công Nhiệm vụ & Mốc Giờ Bàn giao Cụ thể

### 2.1. Bảng phân công & Lịch trình bàn giao chi tiết

| Quá trình | Nhiệm vụ chính | Thành viên phụ trách | Điều kiện bắt đầu | Khung thời gian thực hiện | Mốc bàn giao sản phẩm (DoD) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **P1** | **Chuẩn bị Dữ liệu & Bộ Đặc trưng ML** | **Bảo** | Dữ liệu `player_season.csv` (313k dòng) | **08:00 11/11/2026** | **08:00 ngày 11/11/2026:**<br>Bàn giao `ml_dataset.csv`, Feature Schema, xác nhận 0 data leakage |
| **P2** | **Thiết kế Pipeline, Baseline & Modeling** | **Thoại** *(Chủ trì Q6)* | Nhận dataset sạch từ **P1** | **20:00 12/11/2026** | **20:00 ngày 12/11/2026:**<br>Bàn giao Model Pipeline (Ridge, LightGBM), Bảng CV, file predictions |
| **P3** | **Đánh giá Test, Error Analysis & XAI** | **Phát** *(Phối hợp cùng Thoại)* | Nhận model & predictions từ **P2** | **20:00 13/11/2026** | **20:00 ngày 13/11/2026:**<br>Bàn giao Test metrics, 2 biểu đồ phần dư, Permutation Importance, văn bản nhận xét |
| **P4** | **Master Integration & Kiểm thử Toàn vẹn** | **Bảo** *(Lead Integrator)* | Nhận toàn bộ code/kết quả từ **P2** và **P3** | **20:00 14/11/2026** *(1 ngày riêng)* | **20:00 ngày 14/11/2026:**<br>Master `notebooks/03_ml_question.ipynb` hoàn thiện 100%, chạy in-place 0 lỗi, 0 warning |
| **P5** | **Rà soát Cuối chặng & Commit Master** | **Cả nhóm** | Master Notebook từ **P4** | **23:59 14/11/2026** | **23:59 ngày 14/11/2026:**<br>Chốt nghiệm thu toàn bộ Phase 3, push lên GitHub `master` |

---

### 2.2. Quy ước phối hợp công việc

> 1. **Dữ liệu chung:** Cả 3 thành viên thống nhất dùng tập dữ liệu `data/processed/ml_dataset.csv` do Bảo chuẩn bị ở Quá trình 1.
> 2. **Tránh xung đột Git (Conflict Prevention):** Để không bị xung đột cấu trúc JSON của notebook, Thoại và Phát triển khai code trên file nháp riêng (`03_q6_thoai.ipynb`, `03_q6_phat.ipynb`) hoặc branch riêng.
> 3. **Thời gian đệm bàn giao (Handoff Buffers):** Thoại có 36 giờ (từ 08:00 11/11 đến 20:00 12/11) để vừa dựng pipeline, vừa chạy tuning CV; Phát có 24 giờ (từ 20:00 12/11 đến 20:00 13/11) để đọc hiểu code mô hình từ Thoại trước khi chạy đánh giá và phân tích lỗi.
> 4. **Bảo làm Lead Integrator:** Từ 20:00 13/11 đến 20:00 14/11, Bảo tiếp quản toàn bộ code và kết quả từ Thoại và Phát để ghép vào notebook chính thức `notebooks/03_ml_question.ipynb`, chuẩn hóa thẩm mỹ, đảm bảo không dùng dấu `===`, chạy in-place đạt tiêu chuẩn **0 Error, 0 Stderr/Warning** trước khi merge vào `master`.
