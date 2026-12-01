# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Văn Hậu
- **MSSV:** `2A202603932` (đã khai báo trong [`submission/student.txt`](../../submission/student.txt))
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** *(cập nhật email cá nhân trước khi nộp LMS nếu cần)*
- **Link repo bài nộp:** https://github.com/common-maker/K5-L3L4-Track2-Day17-NguyenVanHau-2A202603932-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17 (Track 2)
- **Môi trường S1 và laptop S2:**
  - **S1 (GPU):** Google Colab · **NVIDIA Tesla T4** (`15360 MiB`, `sm_75`, Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`, Python `3.13.16`, 2 vCPU). Xem [`results/env.json`](../../results/env.json).
  - **S2/S3 (Laptop):** Windows (`Thinkpad T14 G4`), Python `3.11.9`, 20 CPU logical cores (`suggested_n_workers = 8`), `numpy 2.4.6`, `PyYAML 6.0.3`. Xem [`results/local.json`](../../results/local.json).
- **Nguồn S1:** **Số đo thật trên GPU Tesla T4 (Google Colab)** (`valid: true`, không dùng fixture dự phòng).

## 2. Tóm tắt cách làm

Bài thực hành đi trọn vẹn cả 5 checkpoint (**CP1–CP5**):
1. **CP1–CP2 (S1 — 1 GPU):** Profile bản baseline (`data_wait = 6.68 ms`, `compute = 18.60 ms/step`), tối ưu từng bước [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py) qua 4 tag (`batch` → `gpu_preproc` → `workers8` [không giúp ích] → `amp`), đạt **4.27×** train (`3,347 img/s`) và **13.77×** inference (`24,261 img/s`, `p95 = 10.11 ms`, `agreement = 0.9970`).
2. **CP3–CP4 (S2 — Cụm trên laptop):** Commit dự đoán trước matrix (`21016b7`), sửa `spawn`/`executors`/`shard`, đo matrix 12/12 ô và đường scaling W1 (Amdahl $s \approx 0.523$), viết `policy_queue` đánh bại `policy_cpu` **83.5×** chi phí (`560.8` vs `46,807.8`) và giảm `p95_wait_s` từ `201.0 s` xuống `2.0 s`.
3. **CP5 (S3 — Thiết kế 100×):** Thiết kế hệ thống **LogiX-VN Parcel Image Classification (100×)** phục vụ `60,000 req/s` peak dựa trực tiếp trên số đo thật `X_gpu = 24,261.27 img/s` (S1) và `p95_wait_s = 2.0 s` (S2), kèm 3 Kubernetes manifests hợp lệ (đạt `19/19` `s3 check`).

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & tối ưu: [`submission/s1/STACK.md`](../../submission/s1/STACK.md), [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md).
- Code tối ưu cuối cùng: [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py).
- Bằng chứng kết quả: [`results/env.json`](../../results/env.json), [`results/s1.json`](../../results/s1.json) (export từ `bench_amp.json`), [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), cùng 5 file benchmark:
  - [`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json) (`784` train / `1,762` infer img/s)
  - [`results/s1/bench_batch.json`](../../results/s1/bench_batch.json) (`1,388` train / `2,433` infer img/s)
  - [`results/s1/bench_gpu_preproc.json`](../../results/s1/bench_gpu_preproc.json) (`2,676` train / `8,767` infer img/s)
  - [`results/s1/bench_workers8.json`](../../results/s1/bench_workers8.json) (`2,371` train / `8,382` infer img/s — thay đổi không giúp ích trên 2 vCPU)
  - [`results/s1/bench_amp.json`](../../results/s1/bench_amp.json) (`3,347` train / `24,261` infer img/s, `agreement = 0.9970`, exported)

### S2 — Cụm worker

- Dự đoán ban đầu (commit `21016b7` trước khi đo matrix): [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml) (`n_workers: 8`, `predictions_mtime <= matrix.time`).
- Code đã sửa: [`lab/s2/demo_spawn.py`](../../lab/s2/demo_spawn.py), [`lab/s2/executors.py`](../../lab/s2/executors.py), [`lab/s2/shard.py`](../../lab/s2/shard.py), [`lab/s2/policy.py`](../../lab/s2/policy.py).
- Bằng chứng kết quả: [`results/s2.json`](../../results/s2.json), [`results/s2/matrix.json`](../../results/s2/matrix.json) (12/12 ô), [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`results/s2/shard.json`](../../results/s2/shard.json) (`6000/6000` đúng 1 lần, `imbalance = 1.02×`), [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json).
- Phân tích chi tiết: [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md).

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Parcel Image Classification (100×)** (`peak_rps = 60,000`, SLO `p95 <= 200 ms`, 2–4 GPU Tesla T4).
- Thiết kế có kiểm máy: [`submission/s3/design.yaml`](../../submission/s3/design.yaml).
- Tài liệu trả lời đủ 8 câu hỏi: [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md).
- 3 Kubernetes manifests:
  - [`submission/s3/manifests/01-gpu-inference.yaml`](../../submission/s3/manifests/01-gpu-inference.yaml)
  - [`submission/s3/manifests/02-keda-autoscaler.yaml`](../../submission/s3/manifests/02-keda-autoscaler.yaml)
  - [`submission/s3/manifests/03-cpu-gateway.yaml`](../../submission/s3/manifests/03-cpu-gateway.yaml)

## 4. Quyết định kỹ thuật

1. **Chuyển resize/normalize lên GPU (`uint8`) + FP16 AMP + `channels_last` trong S1:** Loại bỏ nút thắt PIL đơn luồng trên CPU và kích hoạt Tensor Cores của Tesla T4, đẩy throughput inference từ `1,762` lên **`24,261 img/s` (`13.77×`)** đồng thời giữ `agreement = 0.9970 >= 0.98` và hạ `p95` ở batch 256 từ `26.71 ms` xuống `10.11 ms`.
2. **Dùng `blake2b` trên toàn bộ `parcel_id` trong `shard.py` (commit `5f7aa7b`):** Xử lý cùng lúc lỗi lệch tải kho `HCM` (45%) và lỗi khác `PYTHONHASHSEED` giữa các process `spawn`, đạt `imbalance = 1.02×` với `0` duplicates/missing.
3. **Autoscaling theo hàng đợi và tốc độ đến trong `policy_queue` (commit `5f7aa7b`):** Khắc phục điểm mù của CPU-HPA trên workload IO-bound (CPU bị trần `15%`), đạt `0.64×–1.10×` reference cost trên cả 6 cặp public seed/cold_s và giảm chi phí từ `46,807.8` xuống `560.8` trên `seed = 1531`.
4. **Con số bảo vệ trong vấn đáp:** **`24,261.27 img/s`** (`X_gpu_img_s` của tag `amp` trên Tesla T4).
   - *Nguồn & đơn vị:* Đo bởi [`lab/s1/bench.py`](../../lab/s1/bench.py) trên 10,000 ảnh test với `INFER_BATCH = 256`, lưu trong [`results/s1/bench_amp.json`](../../results/s1/bench_amp.json) và [`results/s1.json`](../../results/s1.json), đơn vị **ảnh/giây (`img/s`)**.
   - *Tác động khi điều kiện đầu vào đổi:* Nếu `X_gpu_img_s` giảm một nửa (ví dụ tắt FP16 quay về `gpu_preproc` `8,767 img/s` hoặc GPU bị thermal throttling), theo công thức sizing S3 $\lceil 60{,}000 / (X \cdot 0.75) \rceil$, số GPU Tesla T4 cần ở giờ cao điểm sẽ tăng vọt từ **4 GPU** lên **10 GPU**, kéo chi phí GPU peak/ngày tăng tương ứng **2.5×**.

## 5. Khó khăn và cách xử lý

- **Tăng `NUM_WORKERS = 8` trên Colab 2 vCPU làm chậm ngược S1 (`workers8`):** Train tụt từ `2,676` xuống `2,371 img/s` (-11.4%) và `T_cold` tăng từ `0.293 s` lên `0.421 s` do tranh chấp 2 vCPU và overhead tạo process. Xử lý: đo kiểm chứng, quay lại `NUM_WORKERS = 2` cho tag `amp` và giữ `bench_workers8.json` làm bằng chứng giải thích trong `OPTIMISE.md`.
- **Chi phí `spawn` trên Windows làm sai lệch dự đoán S2 (`w1/processes` 1.60× vs dự đoán 6.5×):** Giữ nguyên file `predictions.yaml` đã commit trước khi đo và giải thích cơ chế chi phí khởi động interpreter theo $n$ trong `FINDINGS.md`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** Hoàn thành đầy đủ **14/14** mục trong `python run.py status`, **19/19** kiểm tra trong `python run.py s3 check`, **11/11** unit tests trong `tests/test_starter_contracts.py`, và **0** cảnh báo sửa file `FROZEN.sha256`.
- **Điểm script công khai (`python run.py grade`):** **`67/67` scripted** (`25/25` S1 + `30/30` S2 + `12/12` S3; lưu ý ngưỡng GPU S1 đang ở trạng thái thực hành chưa hiệu chuẩn chính thức; điểm cuối cùng còn cộng phần TA chấm 33 điểm J và vấn đáp 2 phút).
- **Công cụ AI đã sử dụng:** Sử dụng trợ lý AI (Antigravity) để hỗ trợ đọc hiểu cấu trúc repo, gợi ý thiết kế tối ưu `pipeline.py`, `policy_queue`, viết Kubernetes YAML manifests và kiểm tra tính nhất quán số liệu. Toàn bộ phép đo S1 trên Google Colab Tesla T4 và S2/S3 trên laptop Windows đều được chạy thực tế và đối chiếu kết quả bằng `run.py status`, `s3 check`, `grade`.

## 7. Tài liệu tham khảo

- Tài liệu nội bộ repo: [`README.md`](../../README.md), [`docs/s1-gpu.md`](../../docs/s1-gpu.md), [`docs/s2-cluster.md`](../../docs/s2-cluster.md), [`docs/s3-design.md`](../../docs/s3-design.md).
- Tài liệu chính thức:
  - PyTorch AMP & `channels_last`: https://pytorch.org/docs/stable/amp.html
  - Python `concurrent.futures`, `asyncio`, `hashlib.blake2b`: https://docs.python.org/3/library/
  - Kubernetes Probes & KEDA ScaledObject: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/ và https://keda.sh/docs/
  - AWS EC2 `g4dn.xlarge` pricing (Tesla T4): https://aws.amazon.com/ec2/instance-types/g4/
