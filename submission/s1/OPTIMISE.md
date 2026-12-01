# Section 1 · Ghi chú tối ưu hóa (`OPTIMISE.md`)

> **Khai báo minh bạch về fixture dự phòng:** Hiện tại máy laptop không có GPU NVIDIA/AMD (`torch 2.15.0+cpu`, `cuda: False`), nên chưa thể chạy `python run.py s1 profile` và `python run.py s1 bench` trên GPU thật. Theo hướng dẫn tại [`docs/setup.md`](../../docs/setup.md), bài làm tạm thời sử dụng nguyên trạng [`fixtures/s1_example.json`](../../fixtures/s1_example.json) tại [`results/s1.json`](../../results/s1.json) (`valid: false`, `fixture: true`, `X_gpu_img_s = 2500.0`, `batch = 256`, `p50_ms = 95.0`, `p95_ms = 110.0`, `T_cold_s = 20.0`) làm đầu vào cho S2 và S3, và chấp nhận điểm script (D) của S1 bằng 0 cho tới khi chạy bổ sung trên Colab/Kaggle.

## Phân tích nút thắt trong `lab/s1/pipeline.py` (quan sát mã nguồn starter)

Dù chưa chạy profiler trên GPU thật, việc đọc [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py) cho thấy các nút thắt cố ý theo đúng 3 nhóm (`data`, `transfer`, `compute`):

| Thứ tự dự kiến | Tag | Nút thắt quan sát được | Thay đổi một yếu tố | Kỳ vọng / Giải thích cơ chế |
|---|---|---|---|---|
| 0 | `baseline` | Starter giữ nguyên (`BATCH_SIZE=16`, `INFER_BATCH=16`, `NUM_WORKERS=0`) | Không sửa | CPU phải resize PIL 32→64 và chuẩn hóa từng ảnh một; batch 16 quá nhỏ không bão hòa GPU; `.item()` mỗi step ép CPU–GPU đồng bộ 625 lần/epoch. |
| 1 | `batch` | GPU under-utilized với batch 16 (chiếm rất nhỏ VRAM 16 GB của T4, kernel launch overhead lớn) | Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 256` | Tăng độ bão hòa SM và giảm số lần gọi kernel trên mỗi epoch; chú ý cân bằng với p95 latency của inference. |
| 2 | `gpu_preproc` | CPU single-process (`NUM_WORKERS=0`) làm `Image.fromarray().resize(64,64)` và `T.ToTensor()/Normalize` cho 10,000 ảnh; truyền `float32` qua PCIe | Trả tensor `uint8` từ Dataset, bật `pin_memory=True` + `non_blocking=True`, dùng `F.interpolate(..., mode='bilinear')` & normalize trên GPU | Giảm 4× dung lượng truyền qua PCIe (`uint8` vs `float32`) và giải phóng CPU khỏi bottleneck resize PIL. |
| 3 | `amp` | Tính toán FP32 chưa tận dụng Tensor Cores (FP16) trên T4 + gọi `.item()` đồng bộ ở mỗi bước | Dùng `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler` cho train, `model.half()` + `channels_last` cho inference, bỏ sync `.item()` mỗi step | Tensor Cores tăng thông lượng tính toán; giữ kiểm tra `agreement >= 0.98` so với bản tham chiếu FP32. |
| 4 | `workers_high` *(thay đổi không giúp ích)* | Giả sử tăng `NUM_WORKERS = 8` trên máy Colab chỉ có 2 vCPU | Tăng `NUM_WORKERS = 8` trong DataLoader | Trên môi trường ít vCPU, tạo 8 worker process gây tranh chấp CPU, tăng overhead context-switch, IPC và copy memory, làm throughput không tăng hoặc giảm nhẹ so với `num_workers = 2` (hoặc GPU preproc với `num_workers = 0/2`). |

*(Khi có môi trường Colab T4 / Kaggle, các tag trên sẽ được đo tuần tự từng thay đổi một bằng `python run.py s1 bench --tag <tag>`, bổ sung số đo thực tế và trace Perfetto vào bảng này, rồi xuất bằng `python run.py s1 export --tag <best>`.)*
