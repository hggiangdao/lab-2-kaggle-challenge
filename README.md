# NT539.Q11 [Com 1] — AI in Network Practice Lab Competition

Giải pháp phân loại lưu lượng mạng và phát hiện tấn công mạng (Intrusion Detection System - IDS) bằng Deep Learning (PyTorch) cho cuộc thi thực hành môn **AI in Network (`NT539.Q11 [Com 1]`)** trên Kaggle.

## 1. Tổng quan cuộc thi

- **Cuộc thi:** NT539.Q11 [Com 1] — AI in Network Practice Lab Competition
- **Đơn vị tổ chức:** Giảng viên Trung Le Pham Hoang (UIT)
- **Thời gian:** 26/11/2025 – 10/12/2025
- **Thước đo đánh giá:** Accuracy Score
- **Nhiệm vụ:** Huấn luyện mô hình học máy / học sâu trên tập `train.csv` để dự đoán nhãn loại tấn công (`Attack Type`) cho toàn bộ mẫu trong tập `test.csv` và xuất kết quả ra file `submission.csv`.

## 2. Cấu trúc thư mục

```text
.
├── nt539_q11_com1_ids.ipynb   # Notebook tiền xử lý, huấn luyện mô hình IDS (PyTorch) và tạo file submission
├── .gitignore                 # Bỏ qua dữ liệu CSV, checkpoint và file tạm
└── README.md                  # Tài liệu mô tả dự án
```

## 3. Dữ liệu

Dữ liệu cuộc thi (`/kaggle/input/nt-539-q-11-com-1/`) gồm 2 tập công khai:

| File | Số dòng | Số cột | Mô tả |
| :--- | ---: | ---: | :--- |
| `train.csv` | 1,764,525 | 54 | Gồm 53 đặc trưng đầu vào và cột nhãn `Attack Type` |
| `test.csv` | 756,226 | 53 | Chỉ gồm 53 đặc trưng đầu vào (không có nhãn) |

### Phân bố 7 lớp nhãn (`Attack Type`) trên tập Train (80%)

| Nhãn (`Attack Type`) | Số mẫu (Train 80%) |
| :--- | ---: |
| `Normal Traffic` | 1,173,052 |
| `DoS` | 108,546 |
| `DDoS` | 71,635 |
| `Port Scanning` | 50,980 |
| `Brute Force` | 5,115 |
| `Web Attacks` | 1,199 |
| `Bots` | 1,093 |

## 4. Phương pháp & Kiến trúc mô hình

### Tiền xử lý dữ liệu
1. **Làm sạch:** Thay thế các giá trị vô cực (`inf`, `-inf`) bằng `NaN`, sau đó điền `0`.
2. **Mã hóa nhãn:** Chuyển nhãn chuỗi (`Attack Type`) sang số nguyên bằng `LabelEncoder`.
3. **Chia tập dữ liệu:** Tách `train.csv` theo tỉ lệ **80% Train / 20% Validation** (`random_state=42`).
4. **Chuẩn hóa đặc trưng:** Chuẩn hóa bằng `StandardScaler` (`fit_transform` trên tập Train, `transform` trên tập Validation và Test).
5. **Xử lý mất cân bằng lớp:** Sử dụng `class_weights` trong hàm mất mát `CrossEntropyLoss`.

### Kiến trúc mạng Neural (`IDSModel`)
Mô hình mạng đa tầng (MLP) xây dựng bằng PyTorch:

```text
Input (53)
  → Linear(53 → 64) → ReLU → BatchNorm1d(64)
  → Linear(64 → 32) → ReLU → Dropout(0.2)
  → Linear(32 → 16) → ReLU → BatchNorm1d(16)
  → Linear(16 → 7)
```

### Cấu hình huấn luyện & Kết quả
- **Framework:** PyTorch (chạy trên GPU CUDA, `seed = 42`)
- **Loss function:** `nn.CrossEntropyLoss(weight=class_weights)`
- **Optimizer:** `Adam` (`lr = 0.001`)
- **Batch size:** `128`
- **Số epochs:** `20`
- **Kết quả Validation tốt nhất:** **99.65%** (tại epoch 13, lưu trọng số tốt nhất vào `best_model.pth`)

## 5. Định dạng file nộp bài (`submission.csv`)

Sau khi nạp lại mô hình tốt nhất (`best_model.pth`), notebook dự đoán trên tập `test.csv`, chuyển đổi ngược nhãn về dạng chuỗi và lưu file `submission.csv` đúng chuẩn quy định của cuộc thi:

- Gồm đúng 2 cột: `ID,Attack Type`
- `ID` là chỉ số dòng của `test.csv` (từ `0` đến `756225`)
- Không có cột thừa, không sai tên header

Ví dụ:

```csv
ID,Attack Type
0,Normal Traffic
1,Normal Traffic
2,Normal Traffic
```

## 6. Cách chạy lại Notebook

### Chạy trên Kaggle (Khuyến nghị)
1. Upload [nt539_q11_com1_ids.ipynb](nt539_q11_com1_ids.ipynb) lên Kaggle Notebooks và gắn dữ liệu cuộc thi **NT539.Q11 [Com 1]**.
2. Bật **GPU Accelerator** trong phần Settings của Kaggle.
3. Chạy tuần tự các cell để huấn luyện và tạo file `submission.csv`.

### Chạy trên máy cá nhân (Local)
1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install numpy pandas scikit-learn matplotlib torch jupyter
   ```
2. Tải `train.csv` và `test.csv` từ trang cuộc thi Kaggle, sau đó cập nhật lại đường dẫn file ở cell đọc dữ liệu trong notebook.
3. Mở Jupyter Notebook / JupyterLab và chạy toàn bộ các cell.

## 7. Lưu ý học thuật

Tuân thủ quy định liêm chính học thuật của môn học **NT539.Q11**: không sử dụng `test.csv` trong quá trình huấn luyện và không chia sẻ mã nguồn/dự đoán trái phép trong thời gian diễn ra cuộc thi.
