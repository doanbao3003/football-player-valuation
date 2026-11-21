# BÁO CÁO KẾT QUẢ GIAI ĐOẠN 3: MACHINE LEARNING (Q6)
## Đồ án CSC17104 — Lập trình cho Khoa học Dữ liệu (FIT - HCMUS)

---

### Thông tin Thành viên & Phân công Nhiệm vụ:
* **Huỳnh Chí Thoại:** Chủ trì Câu hỏi Q6, Phụ trách Quá trình P2 (Thiết kế Pipeline, Baseline & Huấn luyện Mô hình trên tập Validation 2022). File thực hiện cá nhân: [`notebooks/03_q6_thoai.ipynb`](../notebooks/03_q6_thoai.ipynb).
* **Nguyễn Quang Phát** phụ trách đánh giá test mùa 2023 và 2024, phân tích sai số và giải thích mô hình. [Notebook P3](../notebooks/03_q6_phat.ipynb)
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

## 8. Đánh giá tập kiểm thử

Nguyễn Quang Phát thực hiện P3 trên 34.423 cặp cầu thủ và mùa. Mô hình dự báo định giá mùa kế tiếp tại cuối mùa hiện tại. Tập huấn luyện gồm mùa 2021 trở về trước, tập thẩm định là mùa 2022 và tập kiểm thử gồm mùa 2023 và 2024.

Cấu hình P3 dùng định giá hiện tại, định giá mùa trước nếu có và tuổi tại ngày chốt 30/06. Chỉ số thi đấu được tổng hợp lại từ `appearances_clean.csv`. Ngày từ `data/raw/games.csv` giúp loại các trận sau 30/06 khỏi cùng mùa. Các chỉ số bàn thắng và kiến tạo trên 90 phút chỉ được tính khi cầu thủ có đủ 90 phút tính đến ngày chốt. Ridge và HistGradientBoosting giữ siêu tham số của P2. Mỗi pipeline chỉ fit trên tập huấn luyện và dự đoán giá trị bằng EUR. P3 giữ kết quả tái lập cấu hình P2 trong notebook để đối chiếu. Bảng đối chiếu P2 dùng các chỉ số thi đấu theo mùa từ dữ liệu bàn giao. Một số trận trong các chỉ số đó diễn ra sau 30/06. Một số cột CLB và hồ sơ đến từ bản chụp không có mốc lịch sử. Đây là lý do dùng cấu hình P3 làm kết quả chính.

| Mô hình | R² test | MAE | RMSE | MedAE |
| :--- | ---: | ---: | ---: | ---: |
| Giá mùa hiện tại (baseline) | 0,8168 | 1,1617 | 3,6722 | 0,2000 |
| Ridge | **0,8264** | **1,0747** | **3,5742** | 0,1715 |
| HistGradientBoosting | 0,7754 | 1,1183 | 4,0654 | **0,1641** |

Đơn vị của ba chỉ số sai số là triệu EUR. Ridge có MAE thấp nhất trong hai mô hình trên validation (0,8923 triệu EUR), nên được chọn để chẩn đoán sai số. Trên test, MAE của Ridge giảm **7,49%** so với baseline. Kết quả theo mùa cũng cho thấy MAE của Ridge thấp hơn baseline ở cả 2023 và 2024. HistGradientBoosting có sai số trung vị thấp nhất và RMSE cao nhất, cho thấy những sai số lớn ảnh hưởng nhiều hơn đến kết quả của mô hình này.

## 9. Phân tích sai số

Hình phần dư thể hiện chênh lệch giữa giá thực tế và giá dự đoán. Hình thực tế so với dự đoán dùng đường chéo làm mốc. Các ca sai số lớn nằm xa đường tham chiếu, tập trung ở những quan sát có giá thực tế hoặc dự đoán cao. [Biểu đồ phần dư và dự đoán](../results/figures/q6_residuals_and_predictions.png)

| Nhóm tuổi | Số cặp | MAE Ridge | MAE baseline |
| :--- | ---: | ---: | ---: |
| Dưới 21 | 5.217 | 1,6172 | 1,6448 |
| 21 đến 24 | 11.107 | 1,3888 | 1,3370 |
| 25 đến 28 | 9.815 | 1,0769 | 1,1536 |
| 29 đến 32 | 5.801 | 0,3792 | 0,7649 |
| 33 trở lên | 2.482 | 0,1460 | 0,3220 |
| Chưa rõ | 1 | 0,1589 | 0,1250 |

MAE tính theo triệu EUR. Ridge có MAE lớn nhất ở nhóm dưới 21 tuổi. Ở nhóm 21 đến 24 tuổi, Ridge còn sai nhiều hơn baseline. Trong bốn vị trí chính, tiền đạo có MAE Ridge cao nhất (1,3448 triệu EUR, 9.276 cặp) và thủ môn có MAE thấp nhất (0,5023 triệu EUR, 3.857 cặp). Cả hai vị trí đều cải thiện so với baseline. [Biểu đồ sai số theo tuổi và vị trí](../results/figures/q6_slicing_error_analysis.png)

### Ba dự đoán lệch nhất

| Cầu thủ | Mùa đầu | Giá mùa đầu | Giá dự đoán | Giá thực tế mùa sau | Phần dư |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Lamine Yamal | 2023 | 90,00 | 103,81 | 200,00 | +96,19 |
| Yan Diomande | 2024 | 1,50 | 2,11 | 90,00 | +87,89 |
| Vitinha | 2024 | 80,00 | 63,11 | 140,00 | +76,89 |

Giá và phần dư tính theo triệu EUR. Yamal và Diomande được dự đoán tăng ít hơn mức tăng thực tế. Với Vitinha, mô hình dự đoán giảm dù giá thực tế tăng. Các dòng của Yamal, Diomande và Vitinha lần lượt ghi 2.957, 542 và 3.573 phút thi đấu tính đến ngày chốt của mùa đầu. Dữ liệu theo mùa cho thấy độ lớn và hướng sai lệch. Để giải thích lý do từng giá thay đổi cần thêm mốc sự kiện.

## 10. Giải thích mô hình bằng hoán vị đặc trưng

Trên 5.000 cặp test lấy mẫu với seed 42, R² ban đầu của Ridge là 0,8263. Mỗi cột đầu vào được hoán vị năm lần trước pipeline. Điểm quan trọng là mức R² giảm trung bình khi dự đoán giá bằng EUR. [Biểu đồ mười đặc trưng dẫn đầu](../results/figures/q6_permutation_feature_importance.png)

| Đặc trưng | Mức giảm R² trung bình | Độ lệch chuẩn giữa các lần hoán vị |
| :--- | ---: | ---: |
| `market_value_in_eur` | 1,6863 | 0,0490 |
| `appearances` | 0,1188 | 0,0105 |
| `minutes_played` | 0,0640 | 0,0037 |
| `age_at_season_end` | 0,0617 | 0,0260 |
| `prev_market_value_in_eur_imputed` | 0,0529 | 0,0043 |

Giá mùa hiện tại là cột có ảnh hưởng lớn nhất đến dự đoán. Mức giảm R² có thể lớn hơn 1 vì R² sau hoán vị có thể âm. Các cột như số trận và số phút mang thông tin liên quan, nên kết quả chỉ mô tả độ nhạy của mô hình với cách hoán vị từng cột.

## 11. Phạm vi sử dụng

Đội tuyển trạch có thể dùng dự báo của Ridge làm mốc sàng lọc cầu thủ vào cuối mùa. Nhóm 21 đến 24 tuổi cần đối chiếu thêm với giá mùa hiện tại vì baseline có sai số thấp hơn trong nhóm này. Kết quả áp dụng cho các cầu thủ xuất hiện ở hai mùa liên tiếp. Nhãn của test mùa 2024 lấy từ mùa 2025, được quan sát đến tháng 6/2026 và có thể thiếu cập nhật cuối mùa.

## 12. Sản phẩm bàn giao P3

- [Notebook đánh giá](../notebooks/03_q6_phat.ipynb) chứa chỉ số tổng hợp, kết quả từng mùa, phân tích sai số và phép hoán vị đặc trưng.
- [Dự đoán test](../data/processed/test_predictions.csv) gồm 34.423 dòng và 12 cột, được tạo lại khi chạy notebook. `age` là tuổi cuối mùa, `abs_error_ridge` là sai số tuyệt đối theo EUR. `position` và `club_tier` cung cấp ngữ cảnh khi đọc kết quả.
- Ba hình được lưu trong `results/figures` để tích hợp vào notebook chung.
