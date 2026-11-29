# Football Player Valuation

## Đồ án CSC17104 — Lập trình cho Khoa học Dữ liệu (FIT - HCMUS)

**GitHub Repository:** [https://github.com/doanbao3003/football-player-valuation](https://github.com/doanbao3003/football-player-valuation)

Phân tích các yếu tố định giá cầu thủ bóng đá (thể hình, độ tuổi, hiệu suất thi đấu, bệ phóng câu lạc bộ, chuyển nhượng thực tế, quỹ đạo sự nghiệp) và xây dựng mô hình Machine Learning dự đoán giá trị thị trường của cầu thủ ở mùa giải kế tiếp.

---

## 1. Thành viên nhóm & Phân công nhiệm vụ

| Thành viên | MSSV | Câu hỏi sở hữu (2 câu/người) | Nhiệm vụ kỹ thuật chi tiết |
| :--- | :---: | :--- | :--- |
| **Đoàn Ngọc Bảo** | `24120168` | **Q3**, **Q4** | • **Thu thập & Tiền xử lý:** Làm sạch dữ liệu trận đấu (`clean_appearances.py`, cắt mốc `30/06` cuối mùa và tính chỉ số per-90), chuẩn hóa bảng câu lạc bộ (`clean_clubs.py`, parse `net_transfer_record`) và giải đấu (`clean_competitions.py`, phân tầng Top 5 châu Âu).<br>• **Phân tích nghiên cứu (Q3, Q4):** Xây dựng ma trận Bùng nổ vs Bền bỉ, kiểm tra bẫy cỡ mẫu nhỏ, phân tích Finisher vs Playmaker (Q3); phân tầng bệ phóng CLB và ghép cặp đồng năng lực 6–10 bàn với kiểm định Kruskal-Wallis / Mann-Whitney U (Q4).<br>• **Hỗ trợ dữ liệu ML & Tích hợp:** Tạo tập dữ liệu chuỗi thời gian `(t, t+1)` chống rò rỉ dữ liệu (`build_ml_dataset.py`), bổ sung `TimeSeriesSplit` CV tuning hỗ trợ Q6, và tích hợp hoàn thiện các notebook chính thức. |
| **Nguyễn Quang Phát** | `24120117` | **Q1**, **Q2** | • **Thu thập & Tiền xử lý:** Làm sạch hồ sơ cầu thủ (`clean_players.py`, chuẩn hóa ngày sinh, tuổi theo mốc tham chiếu, lọc chiều cao hợp lệ `[140, 220]` cm) và lịch sử định giá (`clean_valuations.py`, quy đổi ngày định giá về mùa giải châu Âu).<br>• **Phân tích nghiên cứu (Q1, Q2):** Tính tuổi tròn tại ngày định giá, ước lượng khoảng tin cậy Bootstrap 95% theo độ tuổi và vị trí, kiểm soát nhóm 25–28 tuổi đủ 900 phút (Q1); xây dựng cohort cân bằng 7 mùa quanh đỉnh và phân tích biến động giá theo từng nhóm tuổi liên tiếp (Q2).<br>• **Hỗ trợ kiểm thử Q6:** Phối hợp kiểm thử độc lập trên tập Test `2023–2024`, đối chiếu cấu hình cắt mốc `30/06`, vẽ biểu đồ phần dư, phân tích sai số theo tuổi/vị trí, mổ xẻ 3 ca ngoại lệ và tính Permutation Feature Importance. |
| **Huỳnh Chí Thoại** | `24120457` | **Q5**, **Q6** *(Owner & vấn đáp)* | • **Thu thập & Tiền xử lý:** Làm sạch dữ liệu chuyển nhượng (`clean_transfers.py`, phân loại phí free/paid/undisclosed, bảo toàn định giá tại ngày giao dịch, lọc dị biệt tương lai) và tích hợp 5 bảng nền thành dataset trung tâm `player_season.csv` (`build_player_season.py`).<br>• **Phân tích nghiên cứu (Q5):** Đối chiếu giá trị định giá Transfermarkt tại thời điểm chuyển nhượng với phí mua thực tế, lượng hóa hiện tượng mua đắt tại Ngoại Hạng Anh ("EPL Tax") theo giải đấu CLB mua và vị trí thi đấu.<br>• **Chủ trì mô hình hóa & Trình bày Q6:** Thiết kế kiến trúc tiền xử lý khép kín bằng `ColumnTransformer`, xây dựng Trivial Baseline ($\hat{y}_{t+1} = y_t$), mô hình Ridge Regression (Log-Log) và HistGradientBoostingRegressor trên thang biến đổi log, tổng hợp đánh giá và chịu trách nhiệm chính phần Q6. |

---

## 2. Dữ liệu & Công trình tham khảo

### 2.1. Thông tin Dataset
* **Tên bộ dữ liệu:** Football Data from Transfermarkt (`davidcariboo/player-scores`)
* **Nguồn:** [Kaggle — davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)
* **Tác giả:** David Cariboo
* **License:** [CC0: Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)
* **Phiên bản:** v679 (cập nhật dữ liệu đến tháng 06–07/2026)
* **Phương pháp thu thập & Động lực chọn dataset:** Dữ liệu được thu thập tự động từ Transfermarkt (`transfermarkt-datasets`). Nhóm chọn bộ dữ liệu này vì có cấu trúc đa bảng quan hệ thực tế, quy mô đủ lớn để khai thác cả phân tích thống kê lẫn dự báo chuỗi thời gian.
* **7 file CSV sử dụng từ `data/raw/`:** `players.csv`, `player_valuations.csv`, `appearances.csv`, `games.csv`, `clubs.csv`, `competitions.csv`, `transfers.csv` *(tổng hợp thành `player_season.csv` gồm **313,494** dòng $\times$ **38** cột; không commit CSV lên Git)*.

### 2.2. Khai báo các công trình / notebook công khai liên quan
* **Kho notebook công khai trên Kaggle của bộ dữ liệu:** [Kaggle Code — davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores/code). Các phân tích phổ biến trên Kaggle với bộ dữ liệu Transfermarkt thường đi theo hai hướng:
  1. **EDA & Scouting đơn bảng:** Ghép `appearances` với `players` để xếp hạng ghi bàn/kiến tạo, hoặc lọc chỉ số `per-90` thô mà chưa kiểm soát bẫy cỡ mẫu nhỏ theo số phút thi đấu.
  2. **Dự đoán giá trị thị trường trên dữ liệu cắt ngang:** Dùng các mô hình cây (`XGBoost`, `LightGBM`, `Random Forest`) nhưng thường chia tập ngẫu nhiên (`train_test_split`) hoặc dùng chung các cột chụp tĩnh mới nhất.
* **Điểm khác biệt của đồ án nhóm:**
  1. Không phân tích rời rạc trên từng bảng đơn lẻ mà tích hợp chuẩn hóa theo từng mùa giải `(player_id, season)` kèm kiểm soát khóa ngoại.
  2. Dùng định giá ghi cùng giao dịch (Q5), theo dõi cùng nhóm cầu thủ quanh đỉnh quan sát (Q2) và giới hạn biến đầu vào theo mốc `30/06` (Q6).
  3. Giới hạn mẫu tiền đạo theo bàn thắng và số phút ở Q4 và lượng hóa bất định bằng Bootstrap CI & kiểm định phi tham số.

---

## 3. Danh sách 6 câu hỏi nghiên cứu

### Q1 — Giá trị thị trường theo tuổi, vị trí và thể hình
> *"Giá trị thị trường của cầu thủ thay đổi như thế nào theo độ tuổi tại thời điểm định giá giữa các vị trí thi đấu (Tiền đạo, Tiền vệ, Hậu vệ, Thủ môn), và trong nhóm cầu thủ trưởng thành (25–28 tuổi, thi đấu $\ge 900$ phút), chiều cao cùng chân thuận tạo ra sự khác biệt định giá ra sao?"*
* **Tiêu chí & Phương pháp:** Tính tuổi tròn tại ngày định giá, khoảng tin cậy Bootstrap 95%, kiểm soát độ tuổi và số phút thi đấu (`D3, D4, D5`).

### Q2 — Quỹ đạo Định giá trong Sự nghiệp
> *"Giá trị thị trường của cầu thủ biến động như thế nào quanh mùa giải đạt đỉnh cao (theo dõi cùng một nhóm cầu thủ đủ 7 mùa liên tiếp từ $-3$ đến $+3$ quanh đỉnh), và tốc độ tăng/giảm giá trị qua từng cặp mùa liên tiếp phân hóa ra sao theo từng nhóm tuổi?"*
* **Tiêu chí & Phương pháp:** Cohort cân bằng 7 mùa quanh đỉnh với Bootstrap 95% CI, ghép chuỗi mùa giải liên tiếp với tuổi ở mùa trước `prev_age_at_valuation` (`D2, D3, D5`).

### Q3 — Nghịch lý "Bùng nổ" vs "Bền bỉ" & Cân cân Finisher vs Playmaker
> *"Thị trường chuyển nhượng chuộng cầu thủ có hiệu suất bùng nổ trên mỗi 90 phút nhưng ít thi đấu, hay chuộng cầu thủ cày ải bền bỉ cả mùa giải dù hiệu suất vừa phải? Và giữa một Chân sút tự ghi bàn với một Nhạc trưởng dọn cỗ, phong cách đóng góp nào mang lại giá trị định giá cao hơn?"*
* **Tiêu chí & Phương pháp:** Ma trận 4 góc phân vị theo phút thi đấu và `goals_per_90`, loại dòng thiếu `G/90` (`< 90` phút), kiểm tra bẫy cỡ mẫu nhỏ (`< 450`p vs $\ge 1,800$p) và độ nhạy theo 2 bộ ngưỡng thay thế, tương quan Spearman (`D3, D5, D6`).

### Q4 — Hiệu ứng "Bệ phóng" Câu lạc bộ
> *"Liệu quy mô và đẳng cấp của Câu lạc bộ (được đại diện bởi số lượng tuyển thủ quốc gia trong đội hình và sức chứa sân vận động) có gắn liền với mức định giá cao hơn của cầu thủ vượt trên năng lực ghi bàn cá nhân hay không? Trong nhóm tiền đạo cùng ghi 6–10 bàn và thi đấu $\ge 900$ phút, cầu thủ ở CLB siêu cường được định giá cao hơn bao nhiêu lần so với CLB nhỏ?"*
* **Tiêu chí & Phương pháp:** Ghép dữ liệu CLB tại lần định giá (`D1`), phân tầng theo số tuyển thủ QG (`D3`), ghép cặp đồng năng lực (`D4`), kiểm định Kruskal-Wallis & Mann-Whitney U (`D5`).

### Q5 — Định giá Transfermarkt vs Phí Chuyển nhượng Thực tế
> *"Giá trị ước tính của các chuyên gia định giá quốc tế tại thời điểm chuyển nhượng có phản ánh sát số tiền mua bán cầu thủ thực tế hay không: Liệu các câu lạc bộ ở các giải đấu lớn hàng đầu châu Âu (đặc biệt là Ngoại Hạng Anh) có xu hướng phải mua đắt hơn so với giá định giá, và các vị trí thi đấu khác nhau có mức độ chênh lệch giá mua khác nhau như thế nào?"*
* **Tiêu chí & Phương pháp:** Dùng `transfer_market_value_in_eur` tại đúng ngày giao dịch, ghép giải đấu theo CLB mua (`to_club_id`), kiểm định Spearman/Pearson/Wilcoxon, kiểm tra độ bền vững trên thương vụ $\ge 1\text{M EUR}$ và trước/sau 2017 (`D1, D3, D5, D6`).

### Q6 — Dự báo Giá trị Thị trường Mùa giải Kế tiếp (Machine Learning)
> *"Có thể dự đoán chính xác giá trị thị trường của cầu thủ ở mùa giải kế tiếp ($t+1$) dựa trên thông số phong độ, tuổi tác và lịch sử định giá có sẵn trước mốc `30/06` của mùa $t$ hay không? Mô hình học máy (`Ridge Log-Log`, `HistGradientBoosting`) có vượt trội hơn ngưỡng cơ sở lấy giá trị hiện tại ($\hat{y}_{t+1} = y_t$) hay không?"*
* **Tiêu chí & Phương pháp:** Phân chia theo chuỗi thời gian (Train $\le 2021$, Val $2022$, Test $2023–2024$), `TimeSeriesSplit` 4-fold CV, `Pipeline` chống rò rỉ dữ liệu, đánh giá qua $R^2$, MAE, RMSE, MedAE, Error Analysis (phần dư, slicing tuổi/vị trí, 3 ca ngoại lệ) và Permutation Feature Importance.

---

## 4. Các phát hiện then chốt

1. **Đỉnh tuổi & thể hình (Q1):** Định giá trung vị đạt đỉnh sớm nhất ở **tuổi 27** với Tiền đạo và Tiền vệ (`0.80M EUR`) và **tuổi 28** với Hậu vệ (`0.75M`) và Thủ môn (`0.50M`). Trong nhóm tuổi 25–28 đủ 900 phút, Tiền đạo chân trái (`2.20M`) nhỉnh hơn chân phải (`2.00M`), còn Thủ môn cao $\ge 186\text{cm}$ (`1.50M`) cao hơn nhóm `178–185cm` (`1.20M`).
2. **Quỹ đạo sự nghiệp (Q2):** Trên cohort cân bằng `2,627` cầu thủ quanh đỉnh (`[-3, +3]`), tỷ trọng giữ giá sau 3 năm (`40.0%`) cao hơn 3 năm trước đỉnh (`27.8%`); từ tuổi 29 trở lên, ~70% cặp mùa giảm giá (`-20%` đến `-33.3%`).
3. **Số phút và G/90 — Bền bỉ thắng Bùng nổ (Q3):** Nhóm "Cày ải bền bỉ" ($\ge 1,350$p, `2.50M EUR`) có trung vị gấp **2.5 lần** nhóm "Bùng nổ ngắn hạn" (`1.00M EUR`). Cầu thủ có `G/90 >= 0.8` nhưng đá $<450$p chỉ đạt `0.75M`, thấp hơn **53.3 lần** so với nhóm duy trì $\ge 1,800$p (`40.00M EUR`).
4. **Hiệu ứng Bệ phóng CLB (Q4):** Cùng ghi `6–10` bàn trong mùa (`N = 3,889`), tiền đạo khoác áo CLB Siêu cường (`>= 15` tuyển thủ QG) có định giá trung vị `18.00M EUR`, cao gấp **14.4 lần** so với CLB Nhỏ (`1.25M EUR`, Kruskal-Wallis $H = 1378.97, p < 10^{-200}$). Lưu ý đây là chênh lệch mô tả trên nhóm đồng khung bàn thắng, chưa chứng minh quan hệ nhân quả.
5. **EPL Tax & Dự báo ML (Q5 & Q6):** Đối chiếu `15,687` thương vụ có định giá tại thời điểm chuyển nhượng, giá chuyên gia tương quan chặt với phí thực tế ($\rho = 0.8151, r = 0.8849$, tỷ số trung vị `0.95x`). Có **24.63%** giao dịch trong biên $\pm 20\%$. Tuy nhiên, **Ngoại Hạng Anh** phải mua đắt rõ rệt (**EPL Tax = `1.35x`**, lên `1.38x` ở thương vụ $\ge 1\text{M EUR}$), trong khi các giải ngoài Top 5 chỉ ở mức `0.82x`. Ở bài toán ML cắt mốc `30/06` trên tập Test `2023–2024` (`34,423` dòng), **Ridge Regression (Log-Log, `alpha = 0.5`)** vượt Trivial Baseline trên cả 4 thước đo (`R²: 0.8266` vs `0.8168`, **MAE giảm `7.50%`** từ `1.1617M` xuống `1.0746M EUR`).

---

## 5. Tổng kết, Hạn chế, Hướng phát triển & Individual reflection

### 5.1. Tổng kết Đồ án
Đồ án đã hoàn thành trọn vẹn quy trình Khoa học Dữ liệu trên bộ dữ liệu thực tế từ Transfermarkt (`313,494` bản ghi cầu thủ–mùa giải sau tích hợp từ 7 bảng dữ liệu gốc). Nhóm đã làm rõ 5 khía cạnh định lượng cốt lõi chi phối giá trị thị trường cầu thủ (độ tuổi đỉnh và thể hình, quỹ đạo sự nghiệp quanh năm đạt đỉnh, nghịch lý bền bỉ vs bùng nổ per-90, hiệu ứng bệ phóng câu lạc bộ, và độ lệch giữa định giá chuyên gia với phí chuyển nhượng thực tế), đồng thời xây dựng thành công mô hình học máy **Ridge Regression (Log-Log)** dự báo giá trị mùa kế tiếp vượt ngưỡng cơ sở trên cả 4 thước đo đánh giá.

### 5.2. Hạn chế & Hướng phát triển
* **Hạn chế về dữ liệu:**
  * Bộ dữ liệu chưa có các chỉ số chuyên sâu về đóng góp chiến thuật (Expected Goals `xG`, số đường chuyền tịnh tiến, áp lực phòng ngự), cũng như thiếu lịch sử chấn thương chi tiết và thời hạn hợp đồng còn lại tại thời điểm giao dịch/định giá.
  * Một số thuộc tính câu lạc bộ trong `clubs.csv` (số tuyển thủ quốc gia, sức chứa sân, tỷ lệ ngoại binh) là ảnh chụp tĩnh ở phiên bản dữ liệu mới nhất nên chỉ mang tính đại diện quy mô khi đối chiếu ngược về các mùa giải cũ.
* **Hạn chế về phạm vi & mô hình:**
  * Bài toán dự báo Q6 chỉ áp dụng cho nhóm cầu thủ có định giá ở hai mùa giải liên tiếp; dữ liệu mùa 2025 làm nhãn cho tập kiểm thử 2024 mới được ghi nhận đến tháng 06/2026 nên có thể chưa phản ánh hết các đợt cập nhật cuối mùa.
  * Mô hình tuyến tính trên thang Log-Log còn sai số lớn ở các trường hợp cầu thủ trẻ tăng giá đột biến ngoài quỹ đạo thông thường (như Lamine Yamal, Yan Diomande).
* **Hướng phát triển:**
  * Tích hợp thêm dữ liệu sự kiện trận đấu nâng cao, lịch sử chấn thương và thông tin hợp đồng cầu thủ để cải thiện khả năng nhận diện các tài năng sắp bứt phá.
  * Thử nghiệm thêm các mô hình phi tuyến có hiệu chỉnh phương sai nghịch đảo log hoặc kết hợp thêm đặc trưng chuỗi thời gian nhiều mùa trước ($t-2, t-3$) khi có đủ dữ liệu cập nhật của các mùa giải mới.

### 5.3. Individual reflection
* **Đoàn Ngọc Bảo (`24120168`):** Khó khăn lớn nhất trong quá trình thực hiện là xử lý dữ liệu đa bảng và phát hiện các lỗi rò rỉ thời gian tiềm ẩn (như các trận đấu bù sau mốc `30/06` ở mùa COVID-19 hay sự chênh lệch giữa định giá cuối mùa với thời điểm chuyển nhượng). Qua vai trò xây dựng pipeline dữ liệu, phân tích Q3–Q4 và tích hợp toàn bộ notebook, bản thân rèn được tư duy kiểm soát chặt chẽ dữ liệu đầu vào, cách cô lập biến gây nhiễu bằng nhóm đối chứng đồng năng lực và viết kiểm thử đối chiếu tự động để đảm bảo mọi con số báo cáo đều tái lập được chính xác. Khi thực hiện, bản thân sử dụng Gemini/Antigravity để giải thích lỗi mã hóa UTF-8, cú pháp kiểm định phi tham số và rà soát logic chống rò rỉ thời gian, sau đó tự viết mã và kiểm chứng lại kết quả ([LLM_USAGE.md](LLM_USAGE.md)).
* **Nguyễn Quang Phát (`24120117`):** Thách thức chính nằm ở việc chuẩn hóa chính xác độ tuổi theo từng mốc thời gian lịch sử (ngày định giá và ngày chốt mùa `30/06`) thay vì dùng tuổi tĩnh, cũng như phát hiện và khắc phục sai lệch chọn mẫu khi theo dõi quỹ đạo sự nghiệp trên bảng dữ liệu không cân bằng. Quá trình làm đồ án giúp hiểu sâu tầm quan trọng của việc giữ cố định nhóm quan sát, lượng hóa độ bất định bằng Bootstrap CI và thực hành kiểm toán chéo toàn diện trước khi kết luận mô hình học máy. Trong quá trình làm việc, bản thân sử dụng Gemini và Codex để tham khảo cách tổ chức kiểm thử Q6, hỗ trợ viết và sửa một số đoạn mã tiền xử lý, Q1, Q5 và phần kiểm thử Q6, rồi chạy đối chiếu toàn bộ số liệu trên tập kiểm thử ([LLM_USAGE.md](LLM_USAGE.md)).
* **Huỳnh Chí Thoại (`24120457`):** Khó khăn gặp phải là làm sạch bảng chuyển nhượng có nhiều trường hợp khuyết hoặc không công bố phí, đồng bộ khóa ngoại khi tích hợp 5 bảng nền thành `player_season.csv`, và xử lý phân phối lệch phải cực nặng của biến mục tiêu giá trị cầu thủ. Từ đó học được cách thiết kế luồng tích hợp dữ liệu chuẩn hóa khóa chính `(player_id, season)`, đóng gói tiền xử lý bằng `ColumnTransformer` trong `scikit-learn` để tránh rò rỉ dữ liệu, và áp dụng biến đổi Log-Log giúp mô hình tuyến tính ổn định hơn trên dữ liệu tài chính bóng đá. Trong quá trình thực hiện, bản thân dùng Gemini qua Google Antigravity để hỏi về lý thuyết chọn kiểm định phi tham số, nguyên tắc chống rò rỉ dữ liệu, biến đổi log-log và sự khác biệt giữa Ridge với HistGradientBoosting ([LLM_USAGE.md](LLM_USAGE.md)).

---

## 6. Cấu trúc thư mục

```text
football-player-valuation/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── slides.pdf
├── data/
│   ├── raw/                          # 7 file CSV gốc từ Kaggle (không commit)
│   └── processed/                    # Dữ liệu đã xử lý (không commit CSV) & ML_FEATURE_SCHEMA.md
├── src/                              # Các module Python tiền xử lý & tạo dữ liệu ML
│   ├── clean_players.py
│   ├── clean_valuations.py
│   ├── clean_appearances.py
│   ├── clean_clubs.py
│   ├── clean_competitions.py
│   ├── clean_transfers.py
│   ├── build_player_season.py
│   └── build_ml_dataset.py
├── notebooks/
│   ├── 01_collection_exploration.ipynb   # Thu thập, khám phá & kiểm tra chất lượng dữ liệu gốc
│   ├── 02_analysis.ipynb                 # Phân tích & trả lời 5 câu hỏi nghiên cứu (Q1–Q5)
│   └── 03_ml_question.ipynb              # Mô hình Machine Learning dự đoán giá trị cầu thủ (Q6)
└── results/
    └── figures/                      # Biểu đồ xuất từ phân tích & đánh giá mô hình Q6
```

---

## 7. Hướng dẫn cài đặt và chạy lại toàn bộ dự án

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
