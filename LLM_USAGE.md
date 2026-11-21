# LLM_USAGE.md — Nhật ký sử dụng AI/LLM

## Mục đích

File này ghi lại các trường hợp sử dụng công cụ AI (LLM) trong quá trình thực hiện đồ án, theo yêu cầu minh bạch của môn học.

---

## Hướng dẫn ghi nhật ký

Mỗi lần sử dụng AI, ghi theo mẫu:

```
### [Ngày] — [Thành viên] — [Công cụ]
**Mục đích:** ...
**Prompt đã dùng:** ...
**Kết quả nhận được:** ...
**Đã chỉnh sửa gì:** ...
```

---

## Nhật ký

### Ngày 18/11/2026: Nguyễn Quang Phát (Google Antigravity / Gemini)
* **Mục đích:** Hỗ trợ thiết kế cấu trúc notebook kiểm thử mô hình máy học (Quá trình P3), lập trình các biểu đồ phân tích phần dư (Residual plot), phân tích lát cắt theo độ tuổi/vị trí, tính toán Permutation Feature Importance và chuẩn hóa notebook `03_q6_phat.ipynb` đạt tiêu chuẩn 0 lỗi 0 cảnh báo.
* **Prompt đã dùng:**
  - "kéo code mới nhất cái project1 về cho t"
  - "oke công việc bây giờ như thế nào"
  - "lên cho t kế hoạch chi tiết đi"
  - "oke bắt đầu từng giai đoạn"
  - "xem phần của phát còn làm gì nữa k"
  - "còn việc gì chưa làm thì làm tiếp đi"
* **Kết quả nhận được:**
  - Kế hoạch 5 bước chi tiết cho Quá trình P3 bám sát đề cương môn học.
  - Mã nguồn giải quyết lỗi Windows DLL Application Control khi nạp các gói scikit-learn và numpy.
  - Cấu trúc 20 cell hoàn chỉnh cho `notebooks/03_q6_phat.ipynb` kèm bảng đối chiếu chỉ số kiểm thử ($R^2$, MAE, RMSE, MedAE) và 3 biểu đồ trực quan chuẩn mực.
  - Phân tích nghiệp vụ bóng đá thực tế của 3 ca ngoại lệ (Lamine Yamal, Yan Diomande, Jude Bellingham).
* **Đã chỉnh sửa gì:**
  - Tự kiểm chứng tính chính xác của các chỉ số thực nghiệm trên tập Test độc lập gồm 34,423 dòng quan sát.
  - Điều chỉnh cú pháp palette của thư viện Seaborn để triệt tiêu toàn bộ cảnh báo ẩn (FutureWarning).
  - Trực tiếp rà soát, diễn đạt lại văn phong tự nhiên và bổ sung các hàm ý nghiệp vụ cho Giám đốc Thể thao và Trưởng ban Tuyển trạch trong báo cáo kỹ thuật.

---

## Lưu ý

- Không dùng AI để tự động generate toàn bộ phân tích mà không hiểu.
- Mọi kết quả từ AI phải được kiểm tra và xác nhận bởi thành viên phụ trách.
- Ghi rõ phần nào do AI hỗ trợ, phần nào do nhóm tự làm.
