# KẾ HOẠCH CHI TIẾT GIAI ĐOẠN 2: PHÂN TÍCH DỮ LIỆU (Q1 – Q5)
## Đồ án CSC17104 — Lập trình Khoa học Dữ liệu (FIT - HCMUS)
### Thời hạn hoàn thành: **4 ngày** (Từ ngày **03/11/2026** đến **07/11/2026**)
### File thực hiện chính: `notebooks/02_analysis.ipynb`

---

## 1. Mục tiêu Giai đoạn 2

Giai đoạn 2 tập trung trả lời trọn vẹn **5 câu hỏi nghiên cứu thống kê (Q1 đến Q5)** dựa trên tập dữ liệu trung tâm `data/processed/player_season.csv` kết hợp các bảng bổ trợ đã được làm sạch ở Phase 1.

### Tiêu chuẩn chất lượng bắt buộc (theo đề cương môn học):
1. **Tiêu chuẩn chiều sâu (Depth Criteria):** Mỗi câu hỏi phải thỏa mãn ít nhất **2 tiêu chí** trong bộ tiêu chí `D1 – D6`, và toàn bộ 5 câu hỏi cùng nhau phải bao phủ ít nhất **4/6 tiêu chí**:
   * `D1 (Combining data)`: Kết hợp bảng dữ liệu (như `clubs_clean.csv`, `transfers_clean.csv`), kiểm soát số dòng và khóa ngoại.
   * `D2 (Reshaping & time)`: Chuỗi thời gian, biến trễ (lag), so sánh qua các chu kỳ/năm.
   * `D3 (Derived variables)`: Tạo các biến dẫn xuất có cơ sở lý giải (tỷ số, phân nhóm, per-90, phong cách thi đấu).
   * `D4 (Controlling confounder)`: Kiểm soát biến gây nhiễu qua phân tích nhóm con ghép cặp (Matched Subgroups / Đồng năng lực).
   * `D5 (Quantifying uncertainty)`: Đo lường độ bất định bằng khoảng tin cậy (Bootstrap CI), kiểm định thống kê (Kruskal-Wallis, Mann-Whitney U, Spearman correlation).
   * `D6 (Robustness check)`: Kiểm tra độ bền vững với các ngưỡng lọc khác nhau (ngưỡng số phút, bẫy cỡ mẫu nhỏ).
2. **Tiêu chuẩn trực quan hóa:** Mỗi câu hỏi phải có **tối thiểu 2 biểu đồ hoàn chỉnh** (rõ nhãn trục, đơn vị tính, tiêu đề in đậm, chú thích legend, không có cảnh báo rác màu hồng).
3. **Tiêu chuẩn kết luận:** Trả lời trực diện câu hỏi bằng **con số định lượng cụ thể** (phần trăm, mức chênh lệch, giá trị trung vị), nêu rõ ý nghĩa thực tiễn, điểm bất ngờ và hạn chế của phương pháp.

---

## 2. Phân công nhiệm vụ & Mốc bàn giao (Handoff Timeline)

### 2.1. Bảng phân công tổng thể

| Thành viên | Câu hỏi phụ trách | Tiêu chí chiều sâu | Biểu đồ yêu cầu | File thực hiện nháp |
| :--- | :--- | :---: | :--- | :--- |
| **Phát** | **Q1** — Tuổi, Vị trí & Thể hình (Chiều cao/Chân thuận)<br>**Q5** — Career Trajectory (Độ bền sự nghiệp) | `D3`, `D4`, `D5`<br>`D2`, `D3`, `D5` | • Q1: Lineplot (Peak Age) + Boxplot nhóm tuổi & thể hình theo vị trí.<br>• Q5: Trajectory Curves theo năm nghề + Barplot $\Delta\text{Value}$. | `notebooks/02_q1_q5_phat.ipynb` |
| **Bảo** | **Q2** — Nghịch lý "Bùng nổ vs Bền bỉ" & Cân cân Finisher vs Playmaker<br>**Q3** — Hiệu ứng "Bệ phóng" Câu lạc bộ (Club Platform Effect) | `D3`, `D5`, `D6`<br>`D1`, `D3`, `D4`, `D5` | • Q2: Scatter/Quadrant ma trận (Per-90 vs Minutes) + Grouped Barplot Bàn thắng vs Kiến tạo.<br>• Q3: Scatterplot Tương quan Quy mô CLB vs Định giá + Stratified Boxplot Đồng năng lực. | `notebooks/02_q2_q3_bao.ipynb` |
| **Thoại** | **Q4** — Định giá Transfermarkt vs Phí Chuyển nhượng Thực tế (EPL Tax)<br>*(Đã hoàn thành sơ bộ)* | `D1`, `D3`, `D6` | • Q4: Scatterplot đường chéo $y=x$ (log scale) + Barplot Tỷ số chênh lệch theo giải đấu. | `notebooks/02_q4_thoai.ipynb` |

---

### 2.2. Quy ước phối hợp công việc

> 1. **Dữ liệu chung:** Cả 3 dùng chung `data/processed/player_season.csv` (313.494 dòng) kết hợp các bảng bổ trợ (`clubs_clean.csv`, `transfers_clean.csv`).
> 2. **Tránh conflict Git:** Để không bị xung đột cấu trúc JSON của Jupyter Notebook, mỗi thành viên code trên file nháp riêng (`02_q1_q5_phat.ipynb`, `02_q2_q3_bao.ipynb`, `02_q4_thoai.ipynb`).
> 3. **Hạn chót nộp phần cá nhân:** **Phát và Thoại hoàn thành toàn bộ code, biểu đồ và kết luận trước 23:59 ngày 06/11 (Ngày 3).**
> 4. **Bảo làm Lead Integrator:** Bảo sẽ tiếp quản kết quả từ Phát và Thoại từ tối 06/11 để ghép tất cả vào file chính thức `notebooks/02_analysis.ipynb`, chuẩn hóa giao diện trực quan và chạy kiểm thử toàn diện trước khi push lên `master` vào ngày 07/11.

---

## 3. Thiết kế Chi tiết & Kế hoạch Triển khai của Bảo (Q2 & Q3)

### 3.1. Thiết kế Chi tiết Câu hỏi Q2
* **Tên câu hỏi chính thức:**
  > **"Nghịch lý giữa 'Bùng nổ' và 'Bền bỉ', cùng Cân cân Finisher vs Playmaker: Thị trường chuyển nhượng chuộng hiệu suất per-90 hay tính cày ải ổn định, và giữa Chân sút tự ghi bàn với Nhạc trưởng kiến tạo thì phong cách nào mang lại giá trị cao hơn?"**
* **Mục tiêu nghiên cứu:**
  1. *Luận điểm 1 (Bùng nổ vs Bền bỉ):* Làm rõ thị trường định giá cao cầu thủ "bùng nổ per-90" (hiệu suất bàn thắng cao trên 90 phút nhưng số phút thi đấu ít do chấn thương/dự bị) hay cầu thủ "cày ải bền bỉ" (số phút thi đấu trọn vẹn cả mùa $\ge 1.350$ phút dù per-90 ở mức vừa phải).
  2. *Kiểm tra bẫy mẫu nhỏ (`D6`):* Chứng minh hiện tượng "ngôi sao ảo" khi không lọc số phút thi đấu tối thiểu (cầu thủ đá $< 450$ phút có $\text{G/90} \ge 0.8$ có định giá thấp hơn tới 53 lần so với cầu thủ cày $\ge 1.800$ phút).
  3. *Luận điểm 2 (Finisher vs Playmaker):* So sánh mức độ tác động của Bàn thắng (`goals`) vs Kiến tạo (`assists`) lên giá trị thị trường ở Tiền đạo và Tiền vệ; đối chiếu giá trị giữa các phong cách đóng góp (Chân sút thuần túy vs Nhạc trưởng kiến tạo vs Toàn diện).
* **Tiêu chí chiều sâu thỏa mãn:** `D3` (Biến dẫn xuất `goals_per_90`, `quadrant`, `style`), `D5` (Tương quan Spearman), `D6` (Robustness check trước/sau khi lọc ngưỡng phút).
* **Các biểu đồ thực hiện:**
  * **Biểu đồ 1 (Plot 1):** *Quadrant Scatter / Bubble Plot* thể hiện ma trận 4 góc phân vị ($X = \text{minutes\_played}$, $Y = \text{goals\_per\_90}$, màu sắc theo `market_value_in_eur`) kết hợp Barplot định giá trung vị của 4 nhóm phân vị.
  * **Biểu đồ 2 (Plot 2):** *Subplots kết hợp:* Grouped Barplot so sánh tương quan Spearman của Bàn thắng vs Kiến tạo theo vị trí (Tiền đạo vs Tiền vệ) và Barplot định giá trung vị của các phong cách đóng góp (Chân sút vs Toàn diện vs Nhạc trưởng).

---

### 3.2. Thiết kế Chi tiết Câu hỏi Q3
* **Tên câu hỏi chính thức:**
  > **"Hiệu ứng 'Bệ phóng' Câu lạc bộ (Club Platform Effect): Liệu quy mô và đẳng cấp của Câu lạc bộ (Số lượng tuyển thủ quốc gia trong đội hình, Sức chứa sân vận động) có tự động nâng tầm định giá của một cầu thủ vượt trên năng lực cá nhân thực tế?"**
* **Mục tiêu nghiên cứu:**
  1. *Luận điểm 1 (Bệ phóng CLB nâng tầm giá trị):* Khảo sát mức độ tương quan giữa quy mô và đẳng cấp của CLB (số lượng tuyển thủ quốc gia trong đội hình, sức chứa sân vận động) đối với giá trị thị trường của từng cầu thủ cá nhân.
  2. *Luận điểm 2 (Kiểm soát biến gây nhiễu qua Ghép cặp Đồng năng lực - `D4`):* Để chứng minh hiệu ứng này không phải do cầu thủ ở CLB lớn giỏi hơn, tiến hành cô lập năng lực cá nhân: **Chỉ so sánh các Tiền đạo CÙNG GHI 6 – 10 BÀN THẮNG trong mùa** và thi đấu $\ge 900$ phút.
  3. *Lượng hóa tỷ số bệ phóng (Platform Multiplier) & Kiểm định thống kê (`D5`):* Đo lường tỷ số chênh lệch giữa CLB Siêu cường và CLB Nhỏ, thực hiện kiểm định phi tham số Kruskal-Wallis $H$-test ($p < 10^{-200}$) và Mann-Whitney U test.
* **Tiêu chí chiều sâu thỏa mãn:** `D1` (Ghép nối bảng `clubs_clean.csv` với `player_season.csv`), `D3` (Tạo biến phân tầng `club_tier`), `D4` (Kiểm soát Confounder bằng Subgroups cùng số bàn thắng), `D5` (Kiểm định Kruskal-Wallis & Mann-Whitney U).
* **Các biểu đồ thực hiện:**
  * **Biểu đồ 1 (Plot 1):** *Scatterplot tương quan* giữa Số tuyển thủ quốc gia của CLB và Giá trị thị trường cầu thủ kèm đường xu hướng trung vị kết hợp Barplot so sánh định giá trung vị của 4 tầng CLB.
  * **Biểu đồ 2 (Plot 2):** *Stratified Boxplot so sánh Cầu thủ Cùng Trình độ Ghi bàn (6–10 bàn)*: Minh chứng trực quan cho thấy cùng ghi 6–10 bàn, cầu thủ ở CLB Siêu cường được định giá cao gấp 14.6 lần so với cầu thủ ở CLB Nhỏ.

---

### 3.3. Kế hoạch Hành động Từng Bước của Bảo (Action Plan)

| Bước | Nhiệm vụ | Sản phẩm bàn giao | Trạng thái |
| :---: | :--- | :--- | :---: |
| **Bước 1** | Cập nhật và chốt chính thức tài liệu `plan_phase2.md` trên repo | File `plan_phase2.md` đã cập nhật | **Đã hoàn thành** |
| **Bước 2** | Triển khai hoàn thiện Câu Q2 (Bùng nổ vs Bền bỉ & Finisher vs Playmaker) | Code & 2 cụm biểu đồ Q2 hoàn tất | **Đã hoàn thành** |
| **Bước 3** | Triển khai hoàn thiện Câu Q3 (Hiệu ứng Bệ phóng CLB & Ghép cặp đồng năng lực) | Code & 2 cụm biểu đồ Q3 hoàn tất | **Đã hoàn thành** |
| **Bước 4** | Kiểm thử độc lập file `02_q2_q3_bao.ipynb` (`Restart & Run All`: 0 lỗi, 0 cảnh báo rác) | File notebook của Bảo hoàn thiện 100% | **Đã hoàn thành** |
| **Bước 5** | **Tích hợp tổng thể (Lead Integrator):**<br>• Tiếp nhận `02_q1_q5_phat.ipynb` từ Phát và `02_q4_thoai.ipynb` từ Thoại<br>• Ghép trọn vẹn 5 câu hỏi vào `notebooks/02_analysis.ipynb`<br>• Rà soát toàn bộ tiêu chuẩn D1–D6 và định dạng hiển thị<br>• Kiểm thử toàn bộ notebook từ đầu đến cuối (`Restart & Run All`) | `notebooks/02_analysis.ipynb` hoàn thiện 100% | **06/11 – 07/11** |
| **Bước 6** | Commit và push toàn bộ sản phẩm Giai đoạn 2 lên branch `master` và `Bao_phase2` | Code & báo cáo Phase 2 sẵn sàng nộp | **07/11 (Khi người dùng duyệt)** |
