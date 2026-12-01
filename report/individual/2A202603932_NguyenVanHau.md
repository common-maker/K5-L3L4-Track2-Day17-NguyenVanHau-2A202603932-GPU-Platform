# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Văn Hậu
- **MSSV:** `2A202603932` (đã khai báo trong [`submission/student.txt`](../../submission/student.txt) và dùng thống nhất trên cả Colab GPU lẫn laptop)
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** `nguyenhau230303@gmail.com`
- **Link repo bài nộp:** https://github.com/common-maker/K5-L3L4-Track2-Day17-NguyenVanHau-2A202603932-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17 (Track 2)
- **Môi trường S1 và laptop S2:**
  - **GPU S1 (Google Colab — [`results/env.json`](../../results/env.json)):** `Linux 6.6.159+`, Python `3.13.16`, 2 vCPU, **NVIDIA Tesla T4 (`15360 MiB`, `sm_75`)**, Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130` (`cuda_available = true`).
  - **Laptop S2/S3 ([`results/local.json`](../../results/local.json)):** Windows (`Thinkpad T14 G4`), Python `3.11.9`, 20 CPU logical cores (`suggested_n_workers = 8`), `numpy 2.4.6`, `PyYAML 6.0.3`.
- **Nguồn S1:** Số đo thật trên GPU **NVIDIA Tesla T4** (Google Colab), `valid: true`, xuất từ `bench_amp.json` sang [`results/s1.json`](../../results/s1.json).

## 2. Tóm tắt cách làm

Bài thực hành hoàn thành đầy đủ cả 5 checkpoint **CP1–CP5**:
- **CP1:** Khai báo MSSV `2A202603932`, kiểm tra môi trường GPU (`results/env.json`) và laptop (`results/local.json`).
- **CP2 (S1 — Một GPU):** Profile `baseline` trên Tesla T4 (`data_wait = 6.68 ms`, `compute = 18.60 ms`), tối ưu từng bước trong [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py) qua 4 tag (`batch` → `gpu_preproc` → `workers8` *(không giúp ích)* → `amp`), đạt **4.27× train** và **13.77× infer** (`24,261 img/s`, `p95 = 10.11 ms`, `agreement = 0.9970`).
- **CP3–CP4 (S2 — Cụm worker):** Lưu và commit dự đoán trước khi đo matrix (`commit 21016b7`), sửa `demo_spawn.py`, `executors.py`, `shard.py`, viết `policy_queue` trong `policy.py`, đo matrix `12/12` ô, scaling W1 (Amdahl $s \approx 0.523$), shard cân bằng (`1.02×`), và so sánh hai policy autoscaling (`560.8` vs `46,807.8`).
- **CP5 (S3 — Thiết kế 100×):** Thiết kế kiến trúc scale 100× cho **LogiX-VN Parcel Image Classification** (`60,000 req/s` peak, SLO `200 ms`, 2–4 Tesla T4 dedicated + KEDA `queue_depth`), đạt `19/19` kiểm tra `s3 check`.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & tối ưu: [`submission/s1/STACK.md`](../../submission/s1/STACK.md), [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md).
- Code đã tối ưu: [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py) (khớp bản `amp`).
- Số đo raw & export:
  - Profile baseline: [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json) (`data_wait = 6.68 ms`, `compute = 18.60 ms`)
  - Baseline: [`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json) (`train 784 img/s`, `infer 1,762 img/s`)
  - Tối ưu 1 (`batch`): [`results/s1/bench_batch.json`](../../results/s1/bench_batch.json) (`train 1,388 img/s · 1.77×`, `infer 2,433 img/s · 1.38×`)
  - Tối ưu 2 (`gpu_preproc`): [`results/s1/bench_gpu_preproc.json`](../../results/s1/bench_gpu_preproc.json) (`train 2,676 img/s · 3.41×`, `infer 8,767 img/s · 4.97×`)
  - Thay đổi không giúp ích (`workers8`): [`results/s1/bench_workers8.json`](../../results/s1/bench_workers8.json) (`train 2,371 img/s · 3.02×`, `infer 8,382 img/s · 4.76×` — chậm hơn `gpu_preproc` do tranh chấp 8 worker trên Colab 2 vCPU)
  - Tối ưu 3 & Export (`amp`): [`results/s1/bench_amp.json`](../../results/s1/bench_amp.json) → [`results/s1.json`](../../results/s1.json) (`train 3,347 img/s · 4.27×`, `infer 24,261 img/s · 13.77×`, `p95 = 10.11 ms`, `T_cold = 0.395 s`, `agreement = 0.9970`).

### S2 — Cụm worker

- Dự đoán ban đầu (commit `21016b7` trước khi chạy matrix): [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml) (`n_workers: 8`, `predictions_mtime <= matrix.time`).
- Code đã sửa: [`lab/s2/demo_spawn.py`](../../lab/s2/demo_spawn.py), [`lab/s2/executors.py`](../../lab/s2/executors.py), [`lab/s2/shard.py`](../../lab/s2/shard.py), [`lab/s2/policy.py`](../../lab/s2/policy.py).
- Bằng chứng kết quả: [`results/s2.json`](../../results/s2.json), [`results/s2/matrix.json`](../../results/s2/matrix.json) (12/12 ô), [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`results/s2/shard.json`](../../results/s2/shard.json) (`6000/6000` đúng một lần, `imbalance = 1.02×`), [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json).
- Phân tích chi tiết: [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md).

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Parcel Image Classification (100×)** (`60,000 req/s` peak, SLO `200 ms`).
- Thiết kế có kiểm máy: [`submission/s3/design.yaml`](../../submission/s3/design.yaml).
- Tài liệu trả lời đủ 8 câu hỏi: [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md).
- 3 Kubernetes manifests:
  - [`submission/s3/manifests/01-gpu-inference.yaml`](../../submission/s3/manifests/01-gpu-inference.yaml)
  - [`submission/s3/manifests/02-keda-autoscaler.yaml`](../../submission/s3/manifests/02-keda-autoscaler.yaml)
  - [`submission/s3/manifests/03-cpu-gateway.yaml`](../../submission/s3/manifests/03-cpu-gateway.yaml)

## 4. Quyết định kỹ thuật

1. **Chuyển resize/normalize sang GPU với `uint8` + bật FP16 (`amp` + `channels_last`) trong `lab/s1/pipeline.py`:** Giảm 4× băng thông PCIe, xóa nút thắt PIL đơn luồng trên CPU và kích hoạt Tensor Cores của T4 (`sm_75`), nâng inference từ `1,762` lên `24,261 img/s` (**13.77×**) mà vẫn giữ `agreement = 99.70%` và `loss_tail = 1.8469` tốt hơn baseline (`1.8627`).
2. **Dùng `blake2b` trên toàn bộ `parcel_id` trong `shard.py` (commit `5f7aa7b`):** Xử lý đồng thời lỗi lệch tải kho `HCM` (45%) và lỗi `PYTHONHASHSEED` ngẫu nhiên giữa các process `spawn`, đạt `imbalance = 1.02×`, `0` duplicates, `0` missing.
3. **Autoscaling theo hàng đợi và tốc độ đến trong `policy_queue` (commit `5f7aa7b`):** Khắc phục hoàn toàn lỗi `policy_cpu` bị kẹt ở mức trần `15%` CPU của worker IO-bound. Trên `seed = 1531` (`T_cold = 0.395 s`), `p95_wait_s` giảm **100.5×** (`201.0 s → 2.0 s`) và tổng chi phí giảm **83.5×** (`46,807.8 → 560.8`).
4. **Con số bảo vệ trong vấn đáp:** **`24,261.27 img/s` (`X_gpu_img_s` của tag `amp` trên Tesla T4)** và **`560.8` (tổng chi phí của `policy_queue` ở `seed = 1531`, `T_cold_s = 0.395 s`)**.
   - *Nguồn & đơn vị:* `24,261.27 img/s` đo trong [`results/s1/bench_amp.json`](../../results/s1/bench_amp.json) (`sum(batch_sizes) / total_s` ở pass 2 inference, `batch = 256`, `p95 = 10.11 ms`); `560.8` worker-seconds quy đổi đo trong [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json) (`555.0 + 0.2 × 29.0 = 560.8`).
   - *Tác động khi điều kiện đầu vào đổi:* Nếu `T_cold_s` tăng từ `0.395 s` lên `20 s` (ví dụ pod Kubernetes phải kéo image mới), `p95_wait_s` ở `seed = 1531` tăng từ `2.0 s` lên `15.0 s` và chi phí tăng từ `560.8` lên `3,734.8` — là căn cứ trực tiếp để đặt `replicas_min = 2` GPU T4 (headroom `48,522 req/s`) trong thiết kế S3.

## 5. Khó khăn và cách xử lý

- **Chi phí `spawn` trên Windows làm lệch dự đoán S2:** Dự đoán `w1/processes` (`6.5×`) và `w2/processes` (`6.0×`) cao hơn nhiều so với thực đo (`1.60×` và `2.54×`, thậm chí `scale_w1_processes` giảm từ `1.75×` ở `n=4` xuống `1.42×` ở `n=8`). Kiểm tra lại xác nhận chi phí tạo 8 interpreter `spawn` trên Windows (~1–1.5 s) lớn hơn phần thời gian tính tiết kiệm được trên 16 task ngắn; giữ nguyên `predictions.yaml` ban đầu và phân tích rõ trong `FINDINGS.md`.
- **Tăng `NUM_WORKERS = 8` trên Colab 2 vCPU làm chậm ngược S1:** Thử nghiệm `workers8` cho thấy throughput giảm từ `2,676 → 2,371 img/s` (train) và `8,767 → 8,382 img/s` (infer) do tranh chấp CPU; quay lại `NUM_WORKERS = 2` trước khi bật `amp` và ghi nhận làm bằng chứng cho thay đổi không giúp ích trong `OPTIMISE.md`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và kiểm tra tự động:**
  - `python run.py status`: **`14/14`** hoàn thành toàn bộ các mục.
  - `python run.py s3 check`: **`19/19`** kiểm tra nhất quán đạt 100%.
  - `python run.py grade`: **`67/67` điểm script công khai** (`25/25` S1, `30/30` S2, `12/12` S3; **0 cảnh báo sửa file FROZEN**; lưu ý ngưỡng S1 đang ở trạng thái thực hành chưa hiệu chuẩn chính thức theo `RUBRIC.md`). Điểm chính thức còn phụ thuộc phần TA chấm (`33` điểm J) và vấn đáp 2 phút.
  - `python -m unittest discover -s tests`: **`11/11` tests OK**.
- **Công cụ AI đã sử dụng:** Sử dụng trợ lý AI coding (Antigravity / Gemini) hỗ trợ phân tích cấu trúc repo, gợi ý chiến lược tối ưu `pipeline.py`, thiết kế `policy_queue`, cấu trúc Kubernetes manifests và rà soát tính nhất quán số liệu giữa S1/S2/S3. Toàn bộ số liệu đều được chạy đo thực tế trên Colab Tesla T4 và laptop Windows rồi kiểm chứng qua `status`, `s3 check` và `grade`.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn nội bộ repo: [`README.md`](../../README.md), [`docs/s1-gpu.md`](../../docs/s1-gpu.md), [`docs/s2-cluster.md`](../../docs/s2-cluster.md), [`docs/s3-design.md`](../../docs/s3-design.md).
- Tài liệu chính thức:
  - PyTorch AMP (`torch.amp`), `channels_last`, `DataLoader`: https://pytorch.org/docs/stable/amp.html
  - Python `concurrent.futures`, `asyncio`, `hashlib.blake2b`: https://docs.python.org/3/library/
  - Kubernetes Probes & KEDA ScaledObject: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/ và https://keda.sh/docs/
  - AWS EC2 `g4dn.xlarge` pricing (Tesla T4): https://aws.amazon.com/ec2/instance-types/g4/
