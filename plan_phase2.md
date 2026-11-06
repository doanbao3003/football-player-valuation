# KẾ HOẠCH CHI TIẾT GIAI ĐOẠN 2: PHÂN TÍCH DỮ LIỆU (Q1 – Q5)
## Đồ án CSC17104 — Lập trình Khoa học Dữ liệu (FIT - HCMUS)
### Thời hạn hoàn thành: **4 ngày** (Từ ngày **03/11/2026** đến **07/11/2026**)
### File thực hiện chính: `notebooks/02_analysis.ipynb`

---

## 1. Mục tiêu Giai đoạn 2

Giai đoạn 2 tập trung trả lời trọn vẹn **5 câu hỏi nghiên cứu thống kê (Q1 đến Q5)** dựa trên tập dữ liệu trung tâm `data/processed/player_season.csv`.

### Tiêu chuẩn chất lượng bắt buộc (theo đề cương môn học):
1. **Tiêu chuẩn chiều sâu (Depth Criteria):** Mỗi câu hỏi phải thỏa mãn ít nhất **2 tiêu chí** trong bộ tiêu chí `D1 – D6`, và toàn bộ 5 câu hỏi cùng nhau phải bao phủ ít nhất **4/6 tiêu chí**:
   * `D1 (Combining data)`: Kết hợp bảng dữ liệu, kiểm soát số dòng và khóa ngoại.
   * `D2 (Reshaping & time)`: Chuỗi thời gian, biến trễ (lag), so sánh qua các chu kỳ/năm.
   * `D3 (Derived variables)`: Tạo các biến dẫn xuất có cơ sở lý giải (tỷ số, phân nhóm, per-90).
   * `D4 (Controlling confounder)`: Kiểm soát biến gây nhiễu qua phân tích nhóm con (subgroups / matched pairs).
   * `D5 (Quantifying uncertainty)`: Đo lường độ bất định bằng khoảng tin cậy (Bootstrap CI), kiểm định thống kê (Mann-Whitney U, Spearman correlation, ANOVA).
   * `D6 (Robustness check)`: Kiểm tra độ bền vững với các ngưỡng lọc khác nhau (ngưỡng số phút, bẫy mẫu nhỏ).
2. **Tiêu chuẩn trực quan hóa:** Mỗi câu hỏi phải có **tối thiểu 2 biểu đồ hoàn chỉnh** (rõ nhãn trục, đơn vị tính, tiêu đề in đậm, chú thích legend, không có cảnh báo rác).
3. **Tiêu chuẩn kết luận:** Trả lời trực diện câu hỏi bằng **con số định lượng cụ thể** (phần trăm, mức chênh lệch, giá trị trung vị), nêu rõ ý nghĩa thực tiễn, điểm bất ngờ và hạn chế của phương pháp.

---

## 2. Phân công nhiệm vụ & Mốc bàn giao (Handoff Timeline)

### 2.1. Bảng phân công tổng thể

| Thành viên | Câu hỏi phụ trách | Tiêu chí chiều sâu | Biểu đồ yêu cầu | File thực hiện nháp |
| :--- | :--- | :---: | :--- | :--- |
| **Phát** | **Q1** — Tuổi, Vị trí & Định giá<br>**Q5** — Career Trajectory (Độ bền sự nghiệp) | `D3`, `D4`, `D5`<br>`D2`, `D3`, `D5` | • Q1: Lineplot (Peak Age) + Boxplot nhóm tuổi theo vị trí.<br>• Q5: Trajectory Curves theo năm nghề + Barplot $\Delta\text{Value}$. | `notebooks/02_q1_q5_phat.ipynb` |
| **Bảo** | **Q2** — Nghịch lý "Bùng nổ vs Bền bỉ" & Sự thiên vị Bàn thắng<br>**Q3** — Năng lực thực tế hay Thương hiệu Giải đấu Top 5 | `D3`, `D5`, `D6`<br>`D1`, `D4`, `D5` | • Q2: Scatter/Bubble 4 góc phân vị (Per-90 vs Minutes) + Barplot Độ co giãn bàn thắng theo vị trí.<br>• Q3: Stratified Boxplot đồng trình độ (Top 5 vs Non-Top 5) + Barplot Hệ số Thương hiệu (Brand Multiplier). | `notebooks/02_q2_q3_bao.ipynb` |
| **Thoại** | **Q4** — Định giá Transfermarkt vs Phí Chuyển nhượng Thực tế<br>*(Đã hoàn thành sơ bộ)* | `D1`, `D3`, `D6` | • Q4: Scatterplot đường chéo $y=x$ (log scale) + Barplot Tỷ số chênh lệch theo giải đấu (EPL Tax). | `notebooks/02_q4_thoai.ipynb` |

---

### 2.2. Quy ước phối hợp công việc

> 1. **Dữ liệu chung:** Cả 3 dùng chung `data/processed/player_season.csv` (313.494 dòng, 37 cột).
> 2. **Tránh conflict Git:** Để không bị xung đột cấu trúc JSON của Jupyter Notebook, mỗi thành viên code trên file nháp riêng (`02_q1_q5_phat.ipynb`, `02_q2_q3_bao.ipynb`, `02_q4_thoai.ipynb`).
> 3. **Hạn chót nộp phần cá nhân:** **Phát và Thoại hoàn thành toàn bộ code, biểu đồ và kết luận trước 23:59 ngày 06/11 (Ngày 3).**
> 4. **Bảo làm Lead Integrator:** Bảo sẽ tiếp quản kết quả từ Phát và Thoại từ tối 06/11 để ghép tất cả vào file chính thức `notebooks/02_analysis.ipynb`, chuẩn hóa giao diện trực quan và chạy kiểm thử toàn diện trước khi push lên `master` vào ngày 07/11.

---

## 3. Thiết kế Chi tiết & Kế hoạch Triển khai của Bảo (Q2 & Q3)

### 3.1. Thiết kế Chi tiết Câu hỏi Q2
* **Tên câu hỏi chính thức:**
  > **"Nghịch lý giữa 'Bùng nổ' và 'Bền bỉ', cùng Sự thiên vị Bàn thắng: Thị trường chuyển nhượng chuộng hiệu suất per-90 hay tính cày ải ổn định, và giá trị của một bàn thắng lấn át sự đóng góp phòng ngự như thế nào?"**
* **Mục tiêu nghiên cứu:**
  1. *Luận điểm 1 (Bùng nổ vs Bền bỉ):* Làm rõ thị trường định giá cao cầu thủ "bùng nổ per-90" (hiệu suất bàn thắng/kiến tạo cao trên 90 phút nhưng số phút thi đấu ít do chấn thương/dự bị) hay cầu thủ "cày ải bền bỉ" (số phút thi đấu trọn vẹn cả mùa $\ge 2.500$ phút dù per-90 ở mức trung bình).
  2. *Luận điểm 2 (Attacking Bias - Thiên vị hàng công):* So sánh mức độ tác động của 1 bàn thắng ghi được ở hàng công đối với mức tăng giá trị thị trường so với 900 phút cày ải giữ sạch lưới của hàng phòng ngự (Hậu vệ / Thủ môn).
  3. *Kiểm tra bẫy mẫu nhỏ (`D6`):* Chứng minh hiện tượng "ngôi sao ảo" khi không lọc số phút thi đấu tối thiểu (cầu thủ đá 10 phút ghi 1 bàn có $\text{goals\_per\_90} = 9.0$).
* **Tiêu chí chiều sâu thỏa mãn:** `D3` (Biến dẫn xuất `goals_per_90`, `minutes_played_bin`), `D5` (Tương quan Spearman, kiểm định phân vị), `D6` (Robustness check trước/sau khi lọc ngưỡng $\ge 900$ phút).
* **Các biểu đồ thực hiện:**
  * **Biểu đồ 1 (Plot 1):** *Quadrant Scatter / Bubble Plot* thể hiện ma trận 4 góc phân vị: Trục hoành $X = \text{minutes\_played}$, Trục tung $Y = \text{goals\_per\_90}$, màu sắc thể hiện `market_value_in_eur`, so sánh trực quan giữa mẫu đầy đủ và mẫu đã lọc ngưỡng $\ge 900$ phút.
  * **Biểu đồ 2 (Plot 2):** *Barplot so sánh Độ co giãn định giá (Valuation Elasticity / Sensitivity)*: Mức tăng giá trị trung bình cho mỗi 1 bàn thắng (vị trí Tiền đạo) so với mỗi 900 phút thi đấu (vị trí Hậu vệ / Thủ môn).

---

### 3.2. Thiết kế Chi tiết Câu hỏi Q3
* **Tên câu hỏi chính thức:**
  > **"Năng lực thực tế hay Thương hiệu Giải đấu: Cầu thủ cùng trình độ thi đấu ở Top 5 giải VĐQG Châu Âu được định giá cao hơn bao nhiêu lần so với phần còn lại của thế giới?"**
* **Mục tiêu nghiên cứu:**
  1. *Luận điểm 1 (Kiểm soát biến gây nhiễu - Matched Subgroups `D4`):* Khắc phục thiên lệch bằng cách ghép cặp các nhóm cầu thủ có **cùng trình độ năng lực thực tế** (cùng nhóm tuổi $21-25$, cùng vị trí thi đấu, cùng dải hiệu suất bàn thắng: Tier 1: $0-5$ bàn, Tier 2: $6-10$ bàn, Tier 3: $11-15$ bàn, Tier 4: $15+$ bàn).
  2. *Luận điểm 2 (Brand Multiplier & Thống kê `D5`):* Đo lường hệ số thổi phồng thương hiệu $\text{Brand Multiplier} = \frac{\text{Median Value}_{\text{Top5}}}{\text{Median Value}_{\text{Non-Top5}}}$, tính khoảng tin cậy 95% (Bootstrap CI) và thực hiện kiểm định phi tham số Mann-Whitney U test ($p$-value) để chứng minh chênh lệch có ý nghĩa thống kê.
  3. *Liên kết giải thích cho Q4:* Kết quả này là cơ sở lý thuyết giải thích trực tiếp tại sao ở câu Q4, các CLB Premier League (EPL) sẵn sàng chi trả mức phí chuyển nhượng đắt đỏ (EPL Tax) vì giá trị thương hiệu giải đấu đã bị thổi phồng từ trước.
* **Tiêu chí chiều sâu thỏa mãn:** `D1` (Ghép nối dữ liệu giải đấu), `D4` (Kiểm soát Confounder bằng Matched Subgroups), `D5` (Khoảng tin cậy Bootstrap 95% và kiểm định Mann-Whitney U).
* **Các biểu đồ thực hiện:**
  * **Biểu đồ 1 (Plot 1):** *Stratified Violin / Boxplot* so sánh phân phối giá trị thị trường giữa Top 5 giải VĐQG và Ngoài Top 5 xuyên suốt 4 tầng năng lực bàn thắng.
  * **Biểu đồ 2 (Plot 2):** *Barplot Hệ số Thương hiệu (Brand Multiplier)* phân tách chi tiết theo từng giải đấu cụ thể (Premier League, La Liga, Serie A, Bundesliga, Ligue 1 vs Eredivisie, Liga Portugal, Belgian Pro League, Süper Lig) kèm khoảng tin cậy Error Bars (CI 95%).

---

### 3.3. Kế hoạch Hành động Từng Bước của Bảo (Action Plan)

| Bước | Nhiệm vụ | Sản phẩm bàn giao | Dự kiến hoàn thành |
| :---: | :--- | :--- | :---: |
| **Bước 1** | Cập nhật và chốt chính thức tài liệu `plan_phase2.md` trên repo | File `plan_phase2.md` đã cập nhật | **Đã hoàn thành** |
| **Bước 2** | Khởi tạo Notebook `notebooks/02_q2_q3_bao.ipynb`, tải `player_season.csv` và kiểm tra kiểu dữ liệu | File notebook nháp sẵn sàng | **04/11 (Sáng)** |
| **Bước 3** | **Triển khai hoàn thiện Câu Q2:**<br>• Lập trình ma trận 4 góc phân vị (Per-90 vs Minutes)<br>• Lập trình phân tích bẫy mẫu nhỏ và kiểm tra tính bền vững (D6)<br>• Lập trình phân tích sự thiên vị bàn thắng hàng công (Attacking Bias)<br>• Viết 2 hàm vẽ biểu đồ Seaborn chuẩn hóa<br>• Viết nhận xét định lượng và kết luận trực diện cho Q2 | Code & biểu đồ Q2 hoàn tất | **04/11 (Chiều & Tối)** |
| **Bước 4** | **Triển khai hoàn thiện Câu Q3:**<br>• Lập trình thuật toán ghép cặp đồng năng lực (Matched-pair groups)<br>• Tính toán Brand Multiplier kèm Bootstrap 95% CI và Mann-Whitney U test<br>• Viết 2 hàm vẽ biểu đồ Stratified Boxplot và Multiplier Barplot<br>• Viết nhận xét định lượng, phân tích sự thiên vị thương hiệu và liên kết với Q4 | Code & biểu đồ Q3 hoàn tất | **05/11 (Cả ngày)** |
| **Bước 5** | Chạy kiểm thử độc lập file `02_q2_q3_bao.ipynb` (`Restart & Run All`), đảm bảo 0 lỗi, 0 cảnh báo rác | File notebook của Bảo hoàn thiện 100% | **05/11 (Tối)** |
| **Bước 6** | **Tích hợp tổng thể (Lead Integrator):**<br>• Tiếp nhận `02_q1_q5_phat.ipynb` từ Phát và `02_q4_thoai.ipynb` từ Thoại<br>• Ghép trọn vẹn 5 câu hỏi vào `notebooks/02_analysis.ipynb`<br>• Rà soát toàn bộ tiêu chuẩn D1–D6 và định dạng hiển thị<br>• Kiểm thử toàn bộ notebook từ đầu đến cuối (`Restart & Run All`) | `notebooks/02_analysis.ipynb` hoàn thiện 100% | **06/11 – 07/11** |
| **Bước 7** | Commit và push toàn bộ sản phẩm Giai đoạn 2 lên branch `master` và `Bao_phase1` | Code & báo cáo Phase 2 sẵn sàng nộp | **07/11 (Trước DL)** |
