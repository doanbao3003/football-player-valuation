# ML_FEATURE_SCHEMA.md — Danh mục & Quy chuẩn Đặc trưng Machine Learning (Q6)
## Đồ án CSC17104: Lập trình Khoa học Dữ liệu (FIT - HCMUS)
### Sản phẩm bàn giao Quá trình P1: BẢO $\to$ THOẠI & PHÁT
**Tập dữ liệu:** `data/processed/ml_dataset.csv`  
**Kích thước:** **254.950 dòng $\times$ 33 cột** (4 Meta + 1 Target + **28 Features**: 23 Numerical/Binary + 5 Categorical; Khóa định danh: `player_id`, `season`).  
**Chuẩn cắt mốc:** Toàn bộ thông số thi đấu đã loại trận diễn ra sau ngày `30/06` cuối mùa (`date <= (season+1)-06-30`); tuổi và chiều cao lọc trong khoảng hợp lệ (`[14, 60]` và `[140, 220]`).  
**Tỷ lệ phân chia Time-based Split:**
* **Train set ($t \le 2021$):** 201.021 dòng (78.8%)
* **Validation set ($t = 2022$):** 19.506 dòng (7.7%)
* **Test set ($t \ge 2023$):** 34.423 dòng (13.5%)

---

## 1. Cấu trúc Cột & Phân loại Biến số (Feature Categorization)

| Tên cột | Kiểu dữ liệu | Vai trò trong Model | Ý nghĩa nghiệp vụ & Nguồn gốc kế thừa |
| :--- | :---: | :---: | :--- |
| **`player_id`** | `int` | Meta / ID | Khóa định danh cầu thủ (dùng group CV hoặc truy vết, KHÔNG đưa vào $X$). |
| **`name`** | `str` | Meta | Tên cầu thủ (dùng cho case study phân tích lỗi của Phát). |
| **`season`** | `int` | Meta / Time | Mùa giải hiện tại $t$. |
| **`split`** | `str` | Meta / Split | Nhãn phân chia tập dữ liệu (`train`, `val`, `test`). |
| **`next_market_value_in_eur`** | `float` | **TARGET ($y$)** | **Giá trị thị trường Transfermarkt tại mùa giải kế tiếp ($t+1$)**. |
| `age` | `float` | Feature ($X$) - Numerical | Độ tuổi cầu thủ tại mùa giải $t$ (kế thừa từ Q1). |
| `height_in_cm` | `float` | Feature ($X$) - Numerical | Chiều cao của cầu thủ (cm) (kế thừa từ Q1). |
| `foot` | `str` | Feature ($X$) - Categorical | Chân thuận (`Left`, `Right`, `Both`, `Unknown`) (kế thừa từ Q1). |
| `position` | `str` | Feature ($X$) - Categorical | Vị trí thi đấu chính (`Attack`, `Defender`, `Midfield`, `Goalkeeper`). |
| `sub_position` | `str` | Feature ($X$) - Categorical | Vị trí thi đấu chi tiết (`Centre-Forward`, `Centre-Back`, v.v.). |
| `peak_age_distance` | `float` | Feature ($X$) - Numerical | Khoảng cách tới độ tuổi đỉnh cao: $\|age - 27.0\|$. |
| `appearances` | `float` | Feature ($X$) - Numerical | Số trận ra sân thi đấu chính thức trong mùa $t$ (kế thừa từ Q2). |
| `minutes_played` | `float` | Feature ($X$) - Numerical | Tổng số phút thi đấu trong mùa $t$ (đo lường độ bền bỉ cày ải - Q2). |
| `full_90s_played` | `float` | Feature ($X$) - Numerical | Số trận quy đổi trọn vẹn 90 phút (`minutes_played / 90.0`). |
| `goals` | `float` | Feature ($X$) - Numerical | Tổng số bàn thắng ghi được trong mùa $t$. |
| `assists` | `float` | Feature ($X$) - Numerical | Tổng số pha kiến tạo trong mùa $t$. |
| `goals_per_90` | `float` | Feature ($X$) - Numerical | Hiệu suất bàn thắng trên 90 phút (đo lường độ bùng nổ - Q2). |
| `assists_per_90` | `float` | Feature ($X$) - Numerical | Hiệu suất kiến tạo trên 90 phút (đo lường phong cách kiến thiết - Q2). |
| `goal_contributions_per_90` | `float` | Feature ($X$) - Numerical | Tổng đóng góp bàn thắng + kiến tạo trên 90 phút. |
| `yellow_cards` | `float` | Feature ($X$) - Numerical | Số thẻ vàng phải nhận trong mùa $t$ (chỉ số kỷ luật). |
| `red_cards` | `float` | Feature ($X$) - Numerical | Số thẻ đỏ phải nhận trong mùa $t$. |
| `has_match_data` | `int` | Feature ($X$) - Binary | Cờ nhị phân: 1 nếu có số phút ra sân $> 0$, 0 nếu thuộc diện dự bị/không có log. |
| `club_tier` | `str` | Feature ($X$) - Categorical | Phân tầng đẳng cấp CLB chủ quản (`1. CLB Sieu Cuong`, `2. CLB Lon`, `3. CLB Trung Binh`, `4. CLB Nho` - kế thừa từ Q3). |
| `national_team_players` | `float` | Feature ($X$) - Numerical | Số lượng tuyển thủ quốc gia trong đội hình CLB mùa $t$ (Q3). |
| `stadium_seats` | `float` | Feature ($X$) - Numerical | Sức chứa sân vận động của CLB chủ quản (Q3). |
| `squad_size` | `float` | Feature ($X$) - Numerical | Quy mô nhân sự đội hình CLB chủ quản (Q3). |
| `foreigners_percentage` | `float` | Feature ($X$) - Numerical | Tỷ lệ cầu thủ ngoại binh trong CLB (%) (Q3). |
| `tier_group` | `str` | Feature ($X$) - Categorical | Nhóm giải đấu (`Tier 1: Top 5 European Leagues`, `Other`). |
| `is_top_5_league` | `bool` | Feature ($X$) - Binary | Thuộc giải Top 5 châu Âu (Ngoại Hạng Anh, La Liga, Serie A, Bundesliga, Ligue 1). |
| `market_value_in_eur` | `float` | Feature ($X$) - Numerical | **Giá trị thị trường Transfermarkt tại mùa hiện tại ($t$)** (dùng cho Trivial Baseline). |
| `prev_market_value_in_eur_imputed` | `float` | Feature ($X$) - Numerical | Giá trị thị trường Transfermarkt tại mùa trước ($t-1$) (kế thừa từ Q5). |
| `value_change_ratio` | `float` | Feature ($X$) - Numerical | Tỷ lệ tăng trưởng/suy giảm giá trị giữa $t-1$ và $t$ (đo gia tốc - Q5). |
| `is_value_increased` | `int` | Feature ($X$) - Binary | Cờ nhị phân: 1 nếu giá trị mùa $t$ tăng so với mùa $t-1$, 0 nếu ngược lại. |

---

## 2. Cam kết Chống Rò rỉ Dữ liệu (Anti-leakage Guarantee)

1. **Tuyệt đối không có biến tương lai:** Toàn bộ 24 đặc trưng đầu vào ($X$) đều được lấy tại hoặc trước mùa giải $t$. Chỉ có duy nhất cột mục tiêu `next_market_value_in_eur` thuộc mùa $t+1$.
2. **Không rò rỉ qua định danh:** Các cột `player_id`, `name`, `season`, `split` phải được tách ra khỏi ma trận $X$ khi huấn luyện.
3. **Phân tách thời gian khép kín:** Tập Test ($2023 - 2024$) hoàn toàn độc lập, không bị rò rỉ vào tập Train ($\le 2021$) hay Validation ($2022$).

---

## 3. Hướng dẫn Tích hợp vào Scikit-Learn Pipeline (Dành cho Thoại — P2)

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# 1. Đọc dữ liệu
df = pd.read_csv('data/processed/ml_dataset.csv')

# 2. Tách tập theo thời gian
train_df = df[df['split'] == 'train']
val_df   = df[df['split'] == 'val']
test_df  = df[df['split'] == 'test']

# 3. Phân loại cột tính năng
num_features = [
    'age', 'height_in_cm', 'peak_age_distance',
    'appearances', 'minutes_played', 'full_90s_played',
    'goals', 'assists', 'goals_per_90', 'assists_per_90', 'goal_contributions_per_90',
    'yellow_cards', 'red_cards', 'has_match_data',
    'national_team_players', 'stadium_seats', 'squad_size', 'foreigners_percentage',
    'is_top_5_league', 'market_value_in_eur', 'prev_market_value_in_eur_imputed',
    'value_change_ratio', 'is_value_increased'
]

cat_features = ['foot', 'position', 'sub_position', 'club_tier', 'tier_group']

# 4. Pipeline Tiền xử lý khép kín
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_features)
    ]
)
```

