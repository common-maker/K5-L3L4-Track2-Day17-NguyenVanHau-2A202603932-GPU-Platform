# Section 1 · Nhật ký tối ưu hóa trên Tesla T4 (`OPTIMISE.md`)

> Đo thực tế trên **Google Colab NVIDIA Tesla T4 (`15360 MiB`, `sm_75`, 2 vCPU, PyTorch `2.14.1+cu130`)** với MSSV `2A202603932`.
> Bằng chứng: [`results/env.json`](../../results/env.json), [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), các file `results/s1/bench_*.json` và [`results/s1.json`](../../results/s1.json).

## 1. Profile `baseline` trước khi sửa (`results/s1/profile_baseline_summary.json`)

- **Median `data_wait_ms`:** `6.68 ms` / step (**26.4%** thời gian step)
- **Median `compute_ms` (move + compute):** `18.60 ms` / step (**73.6%** thời gian step)

**Chẩn đoán ban đầu:**
1. Với `BATCH_SIZE = 16`, mỗi bước chạy trên GPU quá nhỏ (không bão hòa SM của T4, chi phí kernel launch và đồng bộ `.item()` ở từng bước rất lớn).
2. `ParcelImages.__getitem__` dùng CPU single-thread (`NUM_WORKERS = 0`) gọi `PIL.Image.fromarray().resize((64, 64))` + `ToTensor/Normalize` cho từng ảnh rồi truyền `float32` qua PCIe → khi tăng batch, nút thắt sẽ dịch chuyển sang chuẩn bị dữ liệu trên CPU (Colab chỉ có 2 vCPU).
3. Tính toán dùng thuần `FP32`, chưa khai thác Tensor Cores (`FP16`) của Tesla T4 (`sm_75`).

---

## 2. Bảng tổng hợp các lượt đo (`python run.py s1 report`)

| Tag | Thay đổi (1 yếu tố / lượt) | Train (img/s) | Speed-up Train | Epoch (s) | `loss_tail_mean` | Infer (img/s) | Speed-up Infer | Infer p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Starter gốc (`batch=16`, PIL CPU, FP32, `.item()` mỗi step) | 784.2 | 1.00× | 12.75 | 1.8627 | 1,762.4 | 1.00× | 3.90 | 0.201 | 1.0000 |
| `batch` | Tăng `BATCH_SIZE=128`, `INFER_BATCH=256` | 1,388.4 | 1.77× | 7.20 | 1.7563 | 2,432.8 | 1.38× | 25.69 | 0.281 | 1.0000 |
| `gpu_preproc` | Đưa `uint8` tensor (32×32) qua `pin_memory=True` (`NUM_WORKERS=2`), resize bilinear & normalize trên GPU, bỏ `.item()` sync mỗi step | 2,676.4 | 3.41× | 3.74 | 1.6718 | 8,766.7 | 4.97× | 26.71 | 0.293 | 0.9960 |
| `workers8` *(không giúp ích)* | Tăng `NUM_WORKERS=8` (giữ nguyên `gpu_preproc`) trên Colab 2 vCPU | **2,370.9** | **3.02×** | 4.22 | 1.7529 | **8,382.0** | **4.76×** | 26.94 | 0.421 | 0.9975 |
| **`amp`** *(exported)* | Bật `torch.amp.autocast('cuda', float16)` + `GradScaler` (train) và `model.half()` + `channels_last` (infer), giữ `NUM_WORKERS=2` | **3,347.0** | **4.27×** | **2.99** | **1.8469** | **24,261.3** | **13.77×** | **10.11** | **0.395** | **0.9970** |

---

## 3. Phân tích từng lượt (*nút thắt → thay đổi → số trước/sau → vì sao*)

1. **`baseline` → `batch` (`BATCH_SIZE = 128`, `INFER_BATCH = 256`):**
   - *Nút thắt:* Batch 16 chỉ dùng phần rất nhỏ SM và VRAM 15 GiB của T4, gây kernel launch overhead cao.
   - *Kết quả:* Train tăng `784.2 → 1,388.4 img/s` (**1.77×**), Infer tăng `1,762.4 → 2,432.8 img/s` (**1.38×**), nhưng `p95` mỗi batch tăng từ `3.90 ms` lên `25.69 ms` (vì batch lớn gấp 16×) và tốc độ bị chặn trần vì CPU phải resize PIL 10,000 ảnh trên 1 luồng.

2. **`batch` → `gpu_preproc` (`uint8` + `pin_memory` + `NUM_WORKERS=2` + resize/normalize trên GPU + bỏ sync `.item()`):**
   - *Nút thắt:* Tiền xử lý PIL trên CPU và truyền tensor `float32` 64×64 qua PCIe (gấp 4× kích thước so với `uint8`, cộng thêm resize trên CPU).
   - *Kết quả:* Train nhảy vọt `1,388.4 → 2,676.4 img/s` (**3.41×** vs baseline), Infer nhảy vọt `2,432.8 → 8,766.7 img/s` (**4.97×** vs baseline), `agreement = 0.9960` (≥ 0.98) và `loss_tail_mean = 1.6718` tốt hơn baseline (`1.8627`).
   - *Vì sao:* Truyền `uint8` (32×32) giảm 16× băng thông host→device (4× nhờ `uint8` + 4× nhờ chưa phóng lên 64×64); `F.interpolate` trên GPU chạy song song hàng nghìn nhân thay vì 1 lõi CPU; bỏ `.item()` trong vòng lặp loại bỏ đồng bộ CPU–GPU từng step.

3. **Thay đổi KHÔNG giúp ích — `gpu_preproc` → `workers8` (`NUM_WORKERS = 8` trên máy 2 vCPU):**
   - *Giả thuyết sai thường gặp:* Tăng nhiều DataLoader worker hơn sẽ nạp dữ liệu nhanh hơn.
   - *Số đo thực tế:* Train **giảm** từ `2,676.4 → 2,370.9 img/s` (**-11.4%**, epoch tăng từ `3.74 s → 4.22 s`), Infer **giảm** từ `8,766.7 → 8,382.0 img/s` (**-4.4%**), và `cold_start_s` tăng từ `0.293 s → 0.421 s` (**+43.7%**).
   - *Vì sao không giúp ích:* Máy Colab chỉ có **2 vCPU** (`cpu_count: 2` trong `env.json`) và dữ liệu `cifar10k.npz` đã nằm sẵn dạng `uint8` tensor trong RAM (rất nhẹ). Tạo 8 worker process gây tranh chấp CPU, tăng overhead khởi tạo 8 process (làm chậm `cold_start_s`) và context-switching/IPC nhiều hơn lợi ích thu được.

4. **`gpu_preproc` → `amp` (FP16 Tensor Cores + `channels_last`):**
   - *Nút thắt:* Khi đường cấp dữ liệu đã thông, GPU tính `Conv2d` ở `FP32` trở thành nút thắt chính.
   - *Kết quả:* Train đạt **`3,347.0 img/s` (`4.27×`, 2.99 s/epoch)**, Infer đạt **`24,261.3 img/s` (`13.77×`)**, đồng thời **`p95_ms` giảm từ `26.71 ms` xuống `10.11 ms`** (giảm 2.6× độ trễ batch 256!), `agreement = 0.9970` (≥ 0.98), `loss_tail_mean = 1.8469` (≤ `1.15 × 1.8627`).
   - *Vì sao:* Tesla T4 (`sm_75`) có Tensor Cores cho FP16 (đặc biệt tối ưu với layout `channels_last` NHWC) giúp tăng mạnh FLOPS và giảm một nửa băng thông đọc/ghi VRAM cho weights & activations. Tag `amp` được xuất sang [`results/s1.json`](../../results/s1.json).
