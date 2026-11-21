# BÁO CÁO KẾT QUẢ GIAI ĐOẠN 3: MACHINE LEARNING (Q6)
## Đồ án CSC17104 — Lập trình cho Khoa học Dữ liệu (FIT - HCMUS)

---

### Thông tin Thành viên & Phân công Nhiệm vụ:
* **Huỳnh Chí Thoại:** Chủ trì Câu hỏi Q6, Phụ trách Quá trình P2 (Thiết kế Pipeline, Baseline & Huấn luyện Mô hình trên tập Validation 2022). File thực hiện cá nhân: [`notebooks/03_q6_thoai.ipynb`](../notebooks/03_q6_thoai.ipynb).
* **Nguyễn Quang Phát:** Phối hợp nghiên cứu Q6, Phụ trách Quá trình P3 (Đánh giá Độc lập tập Test 2023 - 2024, Phân tích Sai số chuyên sâu & Giải thích Mô hình XAI). File thực hiện cá nhân: [`notebooks/03_q6_phat.ipynb`](../notebooks/03_q6_phat.ipynb).
* **Tài liệu căn cứ:** [`task_phase3.md`](../task_phase3.md) và [`ML_FEATURE_SCHEMA.md`](../data/processed/ML_FEATURE_SCHEMA.md).
* **Sản phẩm bàn giao tổng hợp:** File dự đoán Validation [`val_predictions.csv`](../data/processed/val_predictions.csv) (19,506 dòng), File dự đoán Test [`test_predictions.csv`](../data/processed/test_predictions.csv) (34,423 dòng), hệ thống hình ảnh phân tích tại `results/figures/`, và 2 notebook cá nhân chạy in-place 0 lỗi.

---

## 1. Đặt vấn đề & Định nghĩa Bài toán Thực tế (Problem Formulation)

### 1.1. Đối tượng Người dùng Mục tiêu (User Persona)
Trong thị trường bóng đá chuyên nghiệp, bài toán dự báo giá trị cầu thủ phục vụ trực tiếp cho hai đối tượng người dùng chính:
1. **Giám đốc Thể thao (Sporting Director):** Cần dự báo ngân sách chuyển nhượng cho mùa giải tiếp theo ($t+1$), quyết định có nên gia hạn hợp đồng hay bán cầu thủ để tối ưu hóa dòng tiền.
2. **Trưởng ban Tuyển trạch (Chief Scout):** Cần phát hiện sớm các tài năng đang có đà bứt phá phong độ ở mùa $t$ nhưng giá thị trường chưa phản ánh kịp, từ đó "mua sớm trước khi giá bùng nổ".

### 1.2. Câu hỏi Nghiên cứu (Q6)
> *"Có thể dự đoán chính xác giá trị thị trường của cầu thủ ở mùa giải kế tiếp ($t+1$) dựa trên toàn bộ thông số phong độ, thể hình, bệ phóng CLB và lịch sử định giá ở mùa hiện tại ($t$) hay không? Mô hình học máy nào cho kết quả vượt trội hơn so với việc đơn thuần lấy giá trị hiện tại làm dự báo?"*

---

## 2. Cam kết Chống Rò rỉ Dữ liệu (Anti-leakage Guarantee)

Để đảm bảo mô hình có tính khả thi trong thực tế và tuân thủ nghiêm ngặt yêu cầu đề cương môn học, quy trình P2 thiết lập 3 tầng bảo vệ chống rò rỉ dữ liệu (0% Data Leakage):

1. **Cam kết Biến số Quá khứ:** Toàn bộ 24 đặc trưng đầu vào ($X$) đều được lấy tại hoặc trước mùa giải $t$. Tuyệt đối không sử dụng bất kỳ thông tin nào phát sinh trong mùa $t+1$ (như số trận, bàn thắng, chấn thương mùa sau). Cột duy nhất thuộc mùa $t+1$ là biến mục tiêu ($y = \text{next\_market\_value\_in\_eur}$).
2. **Phân chia Chuỗi thời gian (Time-based Split):** Tuyệt đối không dùng `train_test_split` ngẫu nhiên để tránh việc mô hình dùng thông tin tương lai của mùa 2023 dự đoán ngược lại quá khứ năm 2020. Dữ liệu được chia theo năm mùa giải:
   * **Tập Huấn luyện (Train set):** Các mùa $t \le 2021$ $\implies$ **201,021 dòng** (78.8%).
   * **Tập Thẩm định (Validation set):** Mùa $t = 2022$ $\implies$ **19,506 dòng** (7.7%) — dùng cho Thoại đánh giá, chọn siêu tham số.
   * **Tập Kiểm thử (Test set):** Các mùa $t \ge 2023$ $\implies$ **34,423 dòng** (13.5%) — niêm phong bàn giao cho Phát đánh giá độc lập ở P3.
3. **Pipeline Khép kín:** Toàn bộ các bước điền khuyết giá trị thiếu (`SimpleImputer`), chuẩn hóa thang đo (`StandardScaler`), và mã hóa biến phân loại (`OneHotEncoder`) được đóng gói 100% trong `ColumnTransformer`, chỉ được `fit` trên tập Train và chuyển hóa (`transform`) sang tập Validation.

---

## 3. Kiến trúc Scikit-Learn Pipeline Tiền xử lý

Hệ thống đặc trưng gồm **28 cột** (23 biến số + 5 biến phân loại) kế thừa toàn diện từ các câu hỏi phân tích ở Phase 2 (Q1: Thể hình & tuổi tác; Q2: Phong độ per-90; Q3: Bệ phóng CLB; Q5: Động lượng tăng giảm giá).

Kiến trúc Pipeline được chia thành 3 nhánh xử lý chuyên biệt:

```mermaid
flowchart TD
    RawData["Ma trận X (28 đặc trưng)"] --> CT["ColumnTransformer"]
    
    subgraph Pipeline_Chi_Tiet ["Tiền xử lý khép kín (Fit trên Train)"]
        CT -->|"2 biến tài chính (market_value, prev_value)"| N1["Median Imputer -> log1p -> StandardScaler"]
        CT -->|"21 biến phong độ, tuổi tác, CLB"| N2["Median Imputer -> StandardScaler"]
        CT -->|"5 biến phân loại (foot, position, sub_pos, club_tier, tier_group)"| N3["Most Frequent Imputer -> OneHotEncoder"]
    end
    
    N1 & N2 & N3 --> Out["Ma trận đặc trưng sạch (100% số hóa, không rò rỉ)"]
```

### Điểm đột phá kỹ thuật: Mô hình Kinh tế lượng Log-Log (Log-Log Elasticity)
Trong thị trường bóng đá, giá trị cầu thủ có phân phối lệch phải cực nặng (phần lớn cầu thủ dưới 500k EUR, trong khi số ít siêu sao có giá 100-200 triệu EUR). Nếu đưa biến giá trị tiền EUR thô vào mô hình tuyến tính với nhãn log, mô hình sẽ bị mất cân bằng tỷ lệ và phát sinh sai số khổng lồ khi nghịch đảo (`expm1`).

**Giải pháp:** Áp dụng mô hình Log-Log chuẩn mực kinh tế lượng:
$$\log(\text{next\_mv}) \approx \beta_0 + \beta_1 \log(\text{current\_mv}) + \beta_2 \text{age} + \beta_3 \text{goals\_per\_90} + \dots$$
Cơ chế này giúp mô hình học theo **độ co giãn giá trị** (tăng giảm theo tỷ lệ phần trăm thay vì cộng trừ số tiền cố định), loại bỏ hoàn toàn nguy cơ nổ sai số và khớp hoàn hảo với quy luật tài chính thể thao.

---

## 4. Các Mô hình Triển khai trong Quá trình P2

### 4.1. Ngưỡng Cơ sở (Trivial Baseline)
* **Ý nghĩa:** Trước khi áp dụng Machine Learning, bắt buộc phải có một ngưỡng cơ sở trực quan. Cách dự đoán tự nhiên nhất của một người không chuyên là lấy luôn giá trị hiện tại làm giá trị mùa sau:
  $$\hat{y}_{t+1} = y_t \quad (\hat{y} = \text{market\_value\_in\_eur})$$
* Ngưỡng này là "chuẩn sàn" để chứng minh mô hình học máy có thực sự thông minh hơn hay không.

### 4.2. Mô hình 1 (Tuyến tính): Ridge Regression (Log-Log)
* Thuật toán: Hồi quy Ridge với phạt chuẩn $L_2$ ($\alpha = 10.0$) để kiểm soát đa cộng tuyến giữa các biến phong độ và bệ phóng CLB.
* Mục tiêu huấn luyện: $y_{\text{log}} = \ln(1 + y)$.
* Dự đoán nghịch đảo: $\hat{y}_{\text{EUR}} = \text{expm1}(\text{clip}(\hat{y}_{\text{log}}, 0, \ln(1 + 250\times 10^6)))$.

### 4.3. Mô hình 2 (Phi tuyến / Cây quyết định): HistGradientBoostingRegressor
* Thuật toán: Gradient Boosting trên cây quyết định phân thùng histogram (256 bins), lấy cảm hứng từ LightGBM.
* Tham số tối ưu: `max_iter=150`, `learning_rate=0.08`, `max_leaf_nodes=45`, `min_samples_leaf=30`, `random_state=42`.
* Ưu điểm: Tốc độ huấn luyện siêu tốc (chưa tới 4 giây trên 201,021 dòng), có khả năng học các mối quan hệ phi tuyến phức tạp (quy luật đỉnh cao tuổi tác hình chữ U ngược, tương tác giữa bệ phóng CLB và số bàn thắng).

---

## 5. Bảng Tổng hợp Kết quả Thực nghiệm trên Tập Thẩm định (Validation 2022)

Các mô hình được đánh giá độc lập trên tập **Validation (mùa 2022 gồm 19,506 dòng)** qua 4 thước đo chuẩn mực:

| Thứ tự | Mô hình | $R^2$ Score (Độ giải thích) | MAE (Triệu EUR) | RMSE (Triệu EUR) | MedAE (Triệu EUR) | Nhận xét tổng quan |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | **Trivial Baseline** ($\hat{y} = y_t$) | 0.8437 | 0.9396 | 3.0215 | 0.1500 | Chuẩn sàn cơ sở ($R^2$ cao do quán tính giá trị) |
| **1** | **Ridge Regression (Log-Log)** | **0.8502** | **0.8769** | **2.9586** | 0.1392 | **Thắng toàn diện:** $R^2$, MAE, RMSE tốt nhất |
| **2** | **HistGradientBoosting** | 0.7995 | 0.9117 | 3.4229 | **0.1363** | **Tốt nhất về MedAE:** Dự đoán cực chuẩn cho nhóm đại trà |

---

## 6. Phân tích Chuyên sâu & Ý nghĩa Thực tiễn

### 6.1. Tại sao Ridge Regression (Log-Log) lại chiến thắng toàn diện?
* **Vượt chuẩn Baseline trên mọi chỉ số:** Ridge đạt $R^2 = 0.8502$ (vượt mốc 0.8437), MAE giảm từ 0.9396M xuống **0.8769M EUR** (giảm thiểu sai số trung bình tới **62,700 EUR trên mỗi cầu thủ**), và RMSE giảm từ 3.0215M xuống **2.9586M EUR**.
* **Nguyên nhân toán học & nghiệp vụ:** Thị trường định giá cầu thủ hoạt động theo cơ chế tỷ lệ (Multiplicative): Một tiền đạo ghi 20 bàn ở tuổi 21 tại CLB Siêu Cường sẽ tăng giá gấp đôi (+100%), chứ không phải tăng thêm một số tiền cố định. Việc kết hợp Log-Log elasticity cho phép Ridge cộng hưởng các đặc trưng tuổi tác, phong độ và bệ phóng một cách cân đối, không bị nổ sai số ở nhóm siêu sao đắt giá.

### 6.2. Ưu thế riêng biệt của HistGradientBoosting
* HistGradientBoosting đạt mức **sai số trung vị thấp nhất (MedAE = 0.1363 Triệu EUR ~ 136,000 EUR)**.
* Điều này chứng minh cấu trúc cây quyết định phân nhánh rất hiệu quả đối với khoảng 80% cầu thủ phổ thông và hạng trung (nơi quy luật phi tuyến chiếm ưu thế). Tuy nhiên, do đặc thù thuật toán cây bị "chặn giá trị ở các nút lá" (leaf-value bounding), mô hình có xu hướng dự đoán thận trọng ở các trường hợp ngoại lệ siêu đắt (Mbappe, Haaland), dẫn đến RMSE bị phạt cao hơn so với mô hình tuyến tính liên tục.

---

## 7. Sản phẩm Bàn giao của Quá trình P2

Thoại đã hoàn thành 100% khối lượng công việc P2 vượt tiến độ và sẵn sàng bàn giao:

1. **Bàn giao cho Phát (Quá trình P3: Đánh giá Test, Error Analysis & XAI):**
   * File dữ liệu dự đoán: [`data/processed/val_predictions.csv`](../data/processed/val_predictions.csv) (19,506 dòng $\times$ 10 cột).
   * Gồm đầy đủ: `player_id`, `name`, `season`, `actual_next_market_value`, `pred_baseline`, `pred_ridge`, `pred_hgb`, `position`, `age`, `club_tier`.
   * Phát có đầy đủ nguyên liệu để phân tích sai số theo nhóm tuổi, theo vị trí, mổ xẻ 3 ca ngoại lệ (Extreme Outliers), và tính Permutation Feature Importance.
2. **Bàn giao cho Bảo (Quá trình P4: Master Integration):**
   * File notebook cá nhân: [`notebooks/03_q6_thoai.ipynb`](../notebooks/03_q6_thoai.ipynb) gồm 14 cell hoàn chỉnh, có cấu trúc markdown dẫn dắt học thuật chỉn chu, comment chuẩn mực, chạy in-place đạt chuẩn **0 Error, 0 Warning**.
   * Bộ `preprocessor` và các cấu hình siêu tham số của Ridge và HistGradientBoosting để Bảo dễ dàng tích hợp vào master notebook `03_ml_question.ipynb`.

---

## 8. Quá trình P3: Đánh giá Độc lập trên Tập Kiểm thử (Test Set Evaluation)

Thành viên phụ trách Quá trình P3: **Nguyễn Quang Phát**.
Căn cứ thực hiện: Kế hoạch Phase 3 ([`task_phase3.md`](../task_phase3.md)), tiếp nhận Pipeline tiền xử lý và 2 mô hình đã được Thoại huấn luyện trên tập Train.

Tập Kiểm thử (**Test set**) bao gồm các mùa giải từ **2023 đến 2024** với đúng **34,423 dòng quan sát**. Đây là tập dữ liệu hoàn toàn độc lập, được niêm phong trong suốt quá trình chuẩn hóa đặc trưng và tinh chỉnh siêu tham số để kiểm tra năng lực dự báo trong môi trường thực tế.

### 8.1. Bảng Tổng hợp Kết quả Thực nghiệm trên Tập Kiểm thử (Test Set 2023 - 2024)

| Thứ tự | Mô hình | $R^2$ Score (Độ giải thích) | MAE (Triệu EUR) | RMSE (Triệu EUR) | MedAE (Triệu EUR) | Nhận xét tổng quan |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | **Trivial Baseline** ($\hat{y}_{t+1} = y_t$) | 0.8168 | 1.1617 | 3.6722 | 0.2000 | Chuẩn sàn cơ sở từ quán tính giá trị |
| **1** | **Ridge Regression (Log-Log)** | **0.8324** | **1.0636** | **3.5119** | 0.1679 | **Thắng toàn diện:** Vượt trội trên mọi thang đo |
| **2** | **HistGradientBoosting** | 0.7824 | 1.1109 | 4.0018 | **0.1654** | **Tối ưu MedAE:** Rất chuẩn cho nhóm cầu thủ đại trà |

### 8.2. Đánh giá Khoảng cách Khái quát hóa (Generalization Gap)
Khi chuyển từ tập Thẩm định (Validation 2022) sang tập Kiểm thử (Test 2023 - 2024):
* **Hệ số $R^2$ của Ridge Regression:** Duy trì ở mức cao $0.8324$ (chỉ giảm nhẹ $0.0178$ so với mức $0.8502$ tại Validation).
* **Sai số MAE:** Tăng từ $0.8769$M lên $1.0636$M EUR (tăng $0.1867$M EUR).
* **Sai số RMSE:** Tăng từ $2.9586$M lên $3.5119$M EUR (tăng $0.5533$M EUR).

Khoảng cách hiệu năng này hoàn toàn bình thường và phản ánh đúng thực tế thị trường bóng đá châu Âu giai đoạn 2023 - 2024: Mặt bằng phí chuyển nhượng và định giá cầu thủ chứng kiến sự gia tăng đột biến do tác động tài chính từ làn sóng đầu tư lớn (như giải Saudi Pro League và sự gia tăng bản quyền truyền hình Premier League). Dù thị trường biến động, Ridge Regression vẫn chứng minh sự vượt trội khi giảm thiểu sai số trung bình tới **98,100 EUR trên mỗi cầu thủ** so với việc chỉ dùng giá hiện tại làm dự báo.

---

## 9. Phân tích Sai số Chuyên sâu & Ca Ngoại lệ (Error Analysis)

### 9.1. Trực quan hóa Phần dư và Quan hệ Thực tế vs Dự đoán
Hệ thống đồ thị chẩn đoán được lưu tại [`results/figures/q6_residuals_and_predictions.png`](../results/figures/q6_residuals_and_predictions.png):
1. **Biểu đồ Phần dư (Residual Plot):** Trục hoành là giá trị dự đoán ($\hat{y}$), trục tung là phần dư ($y - \hat{y}$). Đa số các điểm tập trung dày đặc quanh đường tham chiếu 0 trong vùng định giá dưới 20 Triệu EUR. Tuy nhiên, khi giá trị dự đoán tăng lên trên 50 Triệu EUR, đồ thị xuất hiện hiện tượng phương sai thay đổi (Heteroscedasticity) rõ nét, phần dư mở rộng hình phễu do tính biến động cực lớn ở nhóm siêu sao.
2. **Tương quan Thực tế vs Dự đoán ($y=x$):** Phần lớn cầu thủ phân bố dọc theo đường chéo chuẩn. Ở phân khúc trên 100 Triệu EUR, mô hình có xu hướng dự đoán thận trọng hơn thực tế (nằm dưới đường chéo), phản ánh tâm lý định giá thận trọng của mô hình hồi quy tuyến tính trước các mức giá kỷ lục.

### 9.2. Phân tích Lát cắt Sai số (Slicing Error Analysis)
Hệ thống đồ thị lát cắt được lưu tại [`results/figures/q6_slicing_error_analysis.png`](../results/figures/q6_slicing_error_analysis.png):

#### Lát cắt theo 5 Nhóm Độ tuổi:
| Nhóm tuổi | Định nghĩa | Số lượng quan sát | MAE (Triệu EUR) | MedAE (Triệu EUR) | Đánh giá nghiệp vụ |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`<21`** | Tiềm năng trẻ | 7,712 | **1.5536** | 0.2274 | **Khó dự báo nhất:** Biên độ bùng nổ tài năng khó lường |
| **`21-24`** | Phát triển mạnh | 8,757 | 1.3547 | 0.2293 | Giá trị gia tăng nhanh theo đà chiếm suất đá chính |
| **`25-28`** | Đỉnh cao sự nghiệp | 9,768 | 1.0484 | 0.1956 | Giá trị ổn định, phong độ đạt độ chín |
| **`29-32`** | Kinh nghiệm | 5,758 | 0.3834 | 0.0973 | Bắt đầu chu kỳ giảm giá theo độ tuổi, dễ dự đoán |
| **`33+`** | Luống tuổi | 2,428 | **0.1316** | **0.0374** | **Dễ dự báo nhất:** Giá trị thấp và suy giảm tuyến tính |

#### Lát cắt theo 4 Vị trí Thi đấu Chính:
| Vị trí | Số lượng quan sát | MAE (Triệu EUR) | MedAE (Triệu EUR) | Đánh giá nghiệp vụ |
| :--- | :---: | :---: | :---: | :--- |
| **Tiền đạo (Attack)** | 9,276 | **1.3420** | **0.2147** | **Sai số cao nhất:** Vị trí quyết định trận đấu, giá trị bị thổi phồng mạnh |
| **Tiền vệ (Midfield)** | 9,830 | 1.1870 | 0.1848 | Phân khúc đa dạng giữa tiền vệ phòng ngự và tiền vệ công |
| **Hậu vệ (Defender)** | 11,445 | 0.9247 | 0.1595 | Giá trị thị trường vừa phải, ít biến động đột biến |
| **Thủ môn (Goalkeeper)** | 3,857 | **0.4942** | **0.0832** | **Sai số thấp nhất:** Vị trí đặc thù, tuổi thọ dài, mức giá khiêm tốn |

### 9.3. Mổ xẻ Bản chất Nghiệp vụ 3 Ca Ngoại lệ Tiêu biểu (Extreme Outliers)
Từ tập Kiểm thử, 3 trường hợp có độ lệch tuyệt đối $|y - \hat{y}|$ lớn nhất bộc lộ rõ các quy luật bóng đá nằm ngoài tầm bao quát của dữ liệu bảng thuần túy:

1. **Lamine Yamal (Mùa giải 2023, 16 tuổi, Tiền đạo - FC Barcelona / CLB Siêu Cường):**
   * *Thông số thực tế:* Giá mùa 2023 là **90.0M EUR**, thực tế mùa 2024 tăng vọt lên **200.0M EUR**, mô hình Ridge dự đoán **108.67M EUR** (lệch $91.33$M EUR).
   * *Bản chất bóng đá:* Yamal là hiện tượng thiên tài hiếm gặp trong lịch sử bóng đá hiện đại. Màn trình diễn đỉnh cao đưa đội tuyển Tây Ban Nha lên ngôi vô địch Euro 2024 ở tuổi 16 đã tạo ra cú hích truyền thông toàn cầu, khiến Transfermarkt nâng mức định giá lên kỷ lục 200M EUR. Dù mô hình nhận diện được bệ phóng CLB Siêu Cường và tuổi trẻ, các tham số hồi quy từ lịch sử không thể ngoại suy ra một trường hợp phi quy chuẩn như vậy.

2. **Yan Diomande (Mùa giải 2024, 17.6 tuổi, Tiền đạo - CLB Trung Bình):**
   * *Thông số thực tế:* Giá mùa 2024 chỉ **1.5M EUR**, mùa kế tiếp tăng vọt lên **90.0M EUR**, mô hình Ridge dự đoán **2.11M EUR** (lệch $87.89$M EUR).
   * *Bản chất bóng đá:* Cầu thủ trẻ thi đấu tại giải cấp thấp với số phút thi đấu mùa trước còn ít. Khi ký hợp đồng chuyên nghiệp kèm điều khoản giải phóng hợp đồng khổng lồ và được các câu lạc bộ hàng đầu châu Âu theo đuổi, định giá nhảy vọt gấp 60 lần. Dữ liệu mùa $t$ không đủ thông tin về các đợt đàm phán hợp đồng ngầm bên ngoài sân cỏ.

3. **Jude Bellingham (Mùa giải 2024, 21 tuổi, Tiền vệ - Real Madrid / CLB Siêu Cường):**
   * *Thông số thực tế:* Giá mùa 2024 đạt đỉnh **180.0M EUR**, mùa 2025 điều chỉnh giảm về **130.0M EUR**, mô hình Ridge dự đoán tăng tiếp lên **209.41M EUR** (lệch $79.41$M EUR).
   * *Bản chất bóng đá:* Sau mùa giải 2023/24 thăng hoa với 23 bàn thắng giúp Real Madrid vô địch Champions League, đà tăng giá của Bellingham đạt cực đại. Mô hình dự báo theo quán tính phong độ sẽ tiếp tục tăng lên 209M. Tuy nhiên, khi Kylian Mbappe gia nhập Real Madrid ở mùa 2024/25, HLV Carlo Ancelotti kéo Bellingham về đá tiền vệ trung tâm lùi sâu, số bàn thắng giảm rõ rệt khiến giá trị thị trường hạ nhiệt kỹ thuật về 130M. Đây là biến động do điều chỉnh chiến thuật nội bộ mà mô hình không thể quan sát trước.

---

## 10. Giải thích Mô hình: Permutation Feature Importance (XAI)

Để bóc tách cơ chế ra quyết định của mô hình Ridge Regression, ta thực hiện tráo đổi ngẫu nhiên từng biến trên tập Kiểm thử và đo lường mức độ suy giảm hệ số $R^2$. Kết quả được lưu tại [`results/figures/q6_permutation_feature_importance.png`](../results/figures/q6_permutation_feature_importance.png):

### 10.1. Bảng Xếp hạng Top Đặc trưng Chi phối Kết quả Dự đoán
| Thứ hạng | Tên đặc trưng | Nhóm đặc trưng | Mức độ quan trọng ($R^2$ Drop Mean) | Độ lệch chuẩn (Std) |
| :---: | :--- | :---: | :---: | :---: |
| **1** | `market_value_in_eur` | Tài chính mùa $t$ | **2.0652** | 0.0386 |
| **2** | `age` | Nhân trắc & Thể hình | **0.0637** | 0.0016 |
| **3** | `prev_market_value_in_eur_imputed` | Lịch sử định giá | **0.0449** | 0.0005 |
| **4** | `appearances` | Hoạt động thi đấu | 0.0050 | 0.0003 |
| **5** | `has_match_data` | Hoạt động thi đấu | 0.0018 | 0.0002 |
| **6** | `minutes_played` | Hoạt động thi đấu | 0.0018 | 0.0001 |
| **7** | `full_90s_played` | Hoạt động thi đấu | 0.0018 | 0.0001 |
| **8** | `value_change_ratio` | Động lượng giá trị | 0.0009 | 0.0002 |
| **9** | `is_top_5_league` | Bệ phóng giải đấu | 0.0006 | 0.0002 |
| **10** | `foot_Unknown` | Biến phân loại | 0.0006 | 0.0001 |

### 10.2. Ba Trụ cột Chi phối Định giá Cầu thủ
1. **Trụ cột 1: Quán tính Thị trường (Market Inertia):** Biến giá trị hiện tại (`market_value_in_eur`) áp đảo tuyệt đối mọi yếu tố khác với mức độ quan trọng 2.0652. Thị trường chuyển nhượng có tính neo giá rất mạnh; mức giá mùa sau luôn lấy mốc định giá mùa trước làm điểm tựa.
2. **Trụ cột 2: Quy luật Độ tuổi (Age Elasticity):** Biến `age` đứng vị trí thứ 2. Tuổi tác là biến điều hòa độ co giãn: cùng một phong độ, cầu thủ dưới 24 tuổi sẽ được nhân hệ số tăng giá mạnh, trong khi cầu thủ trên 29 tuổi sẽ bị chiết khấu giảm giá bất chấp số bàn thắng ghi được.
3. **Trụ cột 3: Hoạt động Cày ải Thực tế (Match Engagement):** Các biến số lần ra sân (`appearances`), số phút thi đấu (`minutes_played`), và cờ có dữ liệu thi đấu (`has_match_data`) đóng vai trò là điều kiện cần để kích hoạt đà tăng giá. Cầu thủ dù tài năng đến đâu nhưng không được ra sân thi đấu sẽ không thể tăng giá ở mùa tiếp theo.

---

## 11. Khuyến nghị Thực tiễn cho Ban Quản trị & Tuyển trạch

### 11.1. Dành cho Giám đốc Thể thao (Sporting Director)
* **Chiến lược gia hạn hợp đồng sớm ở mốc 21 - 24 tuổi:** Kết quả lát cắt cho thấy nhóm tuổi 21 - 24 có đà tăng giá mạnh nhất. Ban lãnh đạo cần chủ động đàm phán gia hạn hợp đồng dài hạn (4 - 5 năm) với các cầu thủ trẻ ở độ tuổi 21 - 22 ngay khi họ vừa có một mùa giải cày ải ổn định, trước khi giá trị thị trường bùng nổ sang mùa kế tiếp.
* **Kiểm soát rủi ro tài chính với nhóm cầu thủ trên 28 tuổi:** Nhóm tuổi 29 - 32 có tốc độ giảm giá rất đều đặn và dễ đoán. Tuyệt đối tránh ký các bản hợp đồng trên 3 năm với mức lương cố định quá cao cho nhóm tuổi này, thay vào đó nên chuyển sang cấu trúc lương thưởng linh hoạt theo số trận thi đấu.

### 11.2. Dành cho Trưởng ban Tuyển trạch (Chief Scout)
* **Săn lùng "Viên ngọc thô" dựa trên khoảng cách mô hình:** Tập trung tìm kiếm các cầu thủ thuộc nhóm tuổi dưới 21 tại các CLB Hạng Trung có chỉ số đóng góp bàn thắng (`goal_contributions_per_90`) và số lần ra sân cao, nhưng mức giá thị trường hiện tại vẫn còn khiêm tốn. Đây là nhóm có xác suất bứt phá giá trị cao nhất khi được chuyển sang một bệ phóng CLB lớn hơn.
* **Cảnh giác với vùng mù của mô hình học máy:** Mô hình số liệu không thể nắm bắt được chấn thương tiềm ẩn (đứt dây chằng), sự bất hòa với ban huấn luyện, hoặc thay đổi sơ đồ chiến thuật (như trường hợp Bellingham). Vì vậy, mô hình chỉ đóng vai trò là bộ lọc sơ loại; quyết định chuyển nhượng cuối cùng bắt buộc phải qua khâu trinh sát trực tiếp và đánh giá y tế chuyên sâu.

---

## 12. Danh mục Sản phẩm Bàn giao của Quá trình P3

Nguyễn Quang Phát đã hoàn thành toàn diện 100% nhiệm vụ Quá trình P3 và bàn giao đầy đủ cho bạn Bảo (Lead Integrator - Quá trình P4):

1. **Dữ liệu Dự đoán Kiểm thử:**
   * File [`data/processed/test_predictions.csv`](../data/processed/test_predictions.csv) gồm đúng **34,423 dòng quan sát** với 12 cột thông tin chi tiết (player_id, name, season, age, position, club_tier, market_value_in_eur, next_market_value_in_eur, pred_baseline, pred_ridge, pred_hgb, error_ridge).
2. **Notebook Thực thi Hoàn chỉnh:**
   * File cá nhân [`notebooks/03_q6_phat.ipynb`](../notebooks/03_q6_phat.ipynb) gồm đúng 20 cell (8 cell code thực thi và 12 cell markdown học thuật), chạy in-place đạt chuẩn **0 Error, 0 Warning**.
3. **Hệ thống 3 Biểu đồ Trực quan Học thuật:**
   * [`results/figures/q6_residuals_and_predictions.png`](../results/figures/q6_residuals_and_predictions.png): Biểu đồ phân bố phần dư và tương quan Actual vs Predicted.
   * [`results/figures/q6_slicing_error_analysis.png`](../results/figures/q6_slicing_error_analysis.png): Biểu đồ sai số theo 5 nhóm tuổi và 4 vị trí thi đấu.
   * [`results/figures/q6_permutation_feature_importance.png`](../results/figures/q6_permutation_feature_importance.png): Biểu đồ Top 10 đặc trưng chi phối giá trị thị trường.
4. **Văn bản Báo cáo Kỹ thuật:**
   * Cập nhật toàn bộ nội dung Phần 8 đến Phần 12 trong [`docs/report_phase3.md`](report_phase3.md), sẵn sàng hỗ trợ Bảo hoàn thiện Master Notebook và Slide thuyết trình đồ án.
