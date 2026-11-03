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
   * `D4 (Controlling confounder)`: Kiểm soát biến gây nhiễu qua phân tích nhóm con (subgroups).
   * `D5 (Quantifying uncertainty)`: Đo lường độ bất định bằng khoảng tin cậy (Bootstrap CI), kiểm định thống kê (t-test, Mann-Whitney U, ANOVA, tương quan).
   * `D6 (Robustness check)`: Kiểm tra độ bền vững với các ngưỡng lọc khác nhau (ngưỡng số phút, ngưỡng giá trị).
2. **Tiêu chuẩn trực quan hóa:** Mỗi câu hỏi phải có **tối thiểu 2 biểu đồ hoàn chỉnh** (rõ nhãn trục, đơn vị tính, tiêu đề in đậm, chú thích legend).
3. **Tiêu chuẩn kết luận:** Trả lời trực diện câu hỏi bằng **con số cụ thể** (phần trăm, mức chênh lệch, giá trị trung vị), nêu rõ ý nghĩa thực tiễn, điểm bất ngờ và hạn chế của phương pháp.

---

## 2. Phân công nhiệm vụ & Mốc bàn giao (Handoff Timeline)

### 2.1. Phân công câu hỏi

| Thành viên | Câu hỏi phụ trách | Tiêu chí chiều sâu | Biểu đồ yêu cầu |
| :--- | :--- | :---: | :--- |
| **Phát** | **Q1** — Tuổi, Vị trí & Định giá<br>**Q5** — Career Valuation (Thời gian) | `D3`, `D4`, `D5`<br>`D2`, `D3`, `D5` | • Q1: Lineplot (Peak Age) + Boxplot nhóm tuổi theo vị trí.<br>• Q5: Trajectory Curves theo năm nghề + Barplot $\Delta\text{Value}$. |
| **Bảo** | **Q2** — Hiệu suất (Performance) & Giá trị<br>**Q3** — Giải đấu Top 5 & Giá trị | `D3`, `D5`, `D6`<br>`D1`, `D4`, `D5` | • Q2: Scatterplot hồi quy per-90 + Heatmap tương quan.<br>• Q3: Violin plot so sánh Top 5 vs khác + Barplot Premium (%). |
| **Thoại** | **Q4** — Định giá Transfermarkt vs Phí thực tế<br>*Hỗ trợ rà soát tiêu chí D1–D6 toàn bộ* | `D1`, `D3`, `D6` | • Q4: Scatterplot đường chéo $y=x$ + Barplot tỷ số lệch theo giải đấu. |

---

### 2.2. Lưu ý giữa các thành viên

> **Quy ước phối hợp công việc:**
> 1. **Dữ liệu chung:** Cả 3 dùng chung `data/processed/player_season.csv`
> 2. **Tránh conflict Git:** Để không bị xung đột file JSON của Jupyter Notebook, mỗi bạn code trên file nháp riêng:
>    * Phát: `notebooks/02_q1_q5_phat.ipynb`
>    * Bảo: `notebooks/02_q2_q3_bao.ipynb`
>    * Thoại: `notebooks/02_q4_thoai.ipynb`
> 3. **Hạn chót:** **Phát và Thoại cần hoàn thành toàn bộ code, biểu đồ và kết luận của Q1, Q4, Q5 trước 23:59 ngày 6/11 (Ngày 3).**
> 4. **Merge:** **Bảo sẽ tiếp quản phần kết quả của Phát và Thoại từ tối ngày 05/11** để ghép tất cả cell vào file chính thức `notebooks/02_analysis.ipynb`, rà soát chuẩn hóa biểu đồ và chạy kiểm thử toàn diện trong ngày 06/11 – 07/11 trước khi chốt push lên `master`.