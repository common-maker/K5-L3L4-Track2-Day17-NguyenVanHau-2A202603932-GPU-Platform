# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Văn Hậu
- **MSSV:** `2A202603932` (đã khai báo trong [`submission/student.txt`](../../submission/student.txt))
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** *(cập nhật email cá nhân trước khi nộp LMS nếu cần)*
- **Link repo bài nộp:** https://github.com/common-maker/K5-L3L4-Track2-Day17-NguyenVanHau-2A202603932-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17 (Track 2)
- **Môi trường S1 và laptop S2:**
  - Laptop S2/S3: Windows 10/11 (`Thinkpad T14 G4`), Python `3.11.9`, 20 CPU logical cores (`suggested_n_workers = 8`), `numpy 2.4.6`, `PyYAML 6.0.3`, `torch 2.15.0+cpu` (`cuda_available = false`). Xem [`results/local.json`](../../results/local.json).
  - Môi trường S1: Không có GPU cục bộ (`nvidia-smi` không khả dụng).
- **Nguồn S1:** Tạm thời sử dụng **fixture dự phòng** [`fixtures/s1_example.json`](../../fixtures/s1_example.json) sao chép nguyên trạng sang [`results/s1.json`](../../results/s1.json) (`valid: false`, `fixture: true`, `X_gpu_img_s = 2500.0`, `p95_ms = 110.0`, `T_cold_s = 20.0`) theo quy định trong [`docs/setup.md`](../../docs/setup.md) để tiếp tục hoàn thiện S2 và S3; chấp nhận điểm script (D) của S1 bằng 0 cho tới khi chạy bổ sung trên Colab/Kaggle GPU.

## 2. Tóm tắt cách làm

Bài thực hành đi từ việc phân tích cấu trúc stack GPU và các nút thắt ở quy mô 1 GPU (S1) sang đo đạc song song hóa và điều phối cụm worker trên CPU đa nhân (S2), rồi tổng hợp các thông số thu được (`X_gpu_img_s`, `T_cold_s`, `p95_wait_s`) để thiết kế kiến trúc phục vụ tải **100×** cho hệ thống phân loại ảnh kiện hàng LogiX-VN (S3).

- **Đã hoàn thành:** CP1 (khai báo MSSV & kiểm tra laptop), CP3–CP4 (dự đoán S2 trước khi đo, sửa `spawn`/`executors`/`shard`, triển khai `policy_queue`, đo matrix 12/12 ô, scaling W1 và export `results/s2.json`), CP5 (thiết kế `design.yaml`, `DESIGN.md`, 3 Kubernetes manifest hợp lệ, vượt qua 19/19 kiểm tra `s3 check` và báo cáo cá nhân).
- **Chưa hoàn thành / Giới hạn bằng chứng:** CP2 (`S1`) chưa đo trực tiếp trên GPU thật (Colab T4 / Kaggle) nên chưa có `results/env.json`, `results/s1/bench_*.json` và profile trace GPU; các con số GPU đầu vào cho S2/S3 hiện lấy từ fixture dự phòng.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Tài liệu phân tích: [`submission/s1/STACK.md`](../../submission/s1/STACK.md), [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md).
- Kết quả đầu vào hiện tại: [`results/s1.json`](../../results/s1.json) (bản sao nguyên trạng từ [`fixtures/s1_example.json`](../../fixtures/s1_example.json), giữ `valid: false` và `fixture: true`).
- Vì dùng fixture dự phòng do thiếu GPU cục bộ, chưa có các tag `bench_baseline.json` / `bench_<tag>.json` thật; trong `OPTIMISE.md` đã ghi rõ kế hoạch tối ưu từng yếu tố cho `lab/s1/pipeline.py` (tăng batch, đẩy resize/normalize lên GPU qua `uint8`, bật AMP FP16 + bỏ sync `.item()`, cùng một thử nghiệm không giúp ích là `NUM_WORKERS=8` trên VM 2 vCPU).

### S2 — Cụm worker

- Dự đoán ban đầu (commit `21016b7` trước khi chạy matrix): [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml) (`n_workers: 8`, `predictions_mtime <= matrix.time`).
- Code đã sửa: [`lab/s2/demo_spawn.py`](../../lab/s2/demo_spawn.py), [`lab/s2/executors.py`](../../lab/s2/executors.py), [`lab/s2/shard.py`](../../lab/s2/shard.py), [`lab/s2/policy.py`](../../lab/s2/policy.py).
- Bằng chứng kết quả: [`results/s2.json`](../../results/s2.json), [`results/s2/matrix.json`](../../results/s2/matrix.json) (12/12 ô), [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`results/s2/shard.json`](../../results/s2/shard.json) (`6000/6000` kiện đúng một lần, `imbalance = 1.02×`), [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json).
- Phân tích chi tiết: [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md).

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Parcel Image Classification (100×)** (mở rộng dịch vụ phân loại ảnh kiện hàng lên 100 trạm, $\lambda_{\text{peak}} = 6{,}000\text{ req/s}$, SLO $p_{95} \le 200\text{ ms}$).
- Thiết kế có kiểm máy: [`submission/s3/design.yaml`](../../submission/s3/design.yaml).
- Tài liệu trả lời đủ 8 câu hỏi: [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md).
- 3 Kubernetes manifests:
  - [`submission/s3/manifests/01-gpu-inference.yaml`](../../submission/s3/manifests/01-gpu-inference.yaml)
  - [`submission/s3/manifests/02-keda-autoscaler.yaml`](../../submission/s3/manifests/02-keda-autoscaler.yaml)
  - [`submission/s3/manifests/03-cpu-gateway.yaml`](../../submission/s3/manifests/03-cpu-gateway.yaml)

## 4. Quyết định kỹ thuật

1. **Dùng `blake2b` trên toàn bộ `parcel_id` trong `shard.py` (commit `5f7aa7b`):** Khắc phục đồng thời hai lỗi độc lập — lỗi lệch tải 45% về kho `HCM` khi chỉ hash mã kho và lỗi trùng/mất kiện hàng do `hash()` của Python có `PYTHONHASHSEED` ngẫu nhiên trên mỗi process `spawn`. Kết quả giảm `imbalance` xuống `1.02×` với `0` duplicates và `0` missing.
2. **Autoscaling theo hàng đợi và tốc độ đến trong `policy_queue` (commit `5f7aa7b`):** Thay vì chỉ nhìn `% CPU` (vốn bị giới hạn ở `CPU_PER_BUSY = 15%` cho worker IO-bound), `policy_queue` ước lượng tốc độ đến từ `obs.running` và biến thiên `obs.waiting`, cộng lượng worker cần xả hàng đợi theo horizon tỷ lệ `cold_s`, giữ ổn định qua cửa sổ cooldown. Trên `seed = 1531`, chi phí giảm **12.5×** (`46,807.8` xuống `3,734.8`) và `p95_wait_s` giảm **13.4×** (`201.0 s` xuống `15.0 s`).
3. **Con số bảo vệ trong vấn đáp:** **`3,734.8` (tổng chi phí của `policy_queue` ở `seed = 1531`, `T_cold_s = 20.0 s`)**.
   - *Nguồn & đơn vị:* Sinh ra bởi `python run.py s2 autoscale --policy queue` ([`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json)) theo hàm `cost = worker_seconds + 0.2 * late_task_seconds` trong [`lab/s2/sim.py`](../../lab/s2/sim.py), đơn vị **worker-seconds quy đổi**: `915.0 + 0.2 * 14,099.0 = 3,734.8`.
   - *Tác động khi điều kiện đầu vào đổi:* Nếu `T_cold_s` tăng từ `20 s` lên `40 s` (giữ nguyên `seed = 1531`), worker mới mất gấp đôi thời gian mới báo Ready trong khi burst đã ập tới, khiến `p95_wait_s` tăng từ `15.0 s` lên `36.0 s`, `late_task_seconds` tăng từ `14,099` lên `51,166` và tổng chi phí tăng lên `11,183.2` — chứng minh trực tiếp tầm quan trọng của việc giữ `replicas_min = 2` (headroom $\lambda \cdot T_{\text{cold}}$) trong thiết kế S3.

## 5. Khó khăn và cách xử lý

- **Không có GPU cục bộ cho S1:** Khi kiểm tra máy bằng `nvidia-smi` và `torch.cuda.is_available()`, laptop trả về `False` (`torch 2.15.0+cpu`). Cách xử lý: giữ nguyên trạng `fixtures/s1_example.json` sang `results/s1.json` để không bị gián đoạn S2/S3, đồng thời khai báo minh bạch trong báo cáo và tài liệu S1. Giới hạn: chưa có bằng chứng profile/benchmark trên GPU thật nên phần điểm script S1 tạm thời là `0/25`.
- **Chi phí `spawn` trên Windows làm sai lệch dự đoán S2:** Khi dự đoán `w1/processes` (`6.5×`) và `w2/processes` (`6.0×`), thực tế đo được chỉ đạt `1.60×` và `2.54×` (và `scale_w1_processes` giảm từ `1.75×` ở `n=4` xuống `1.42×` ở `n=8`). Kiểm tra lại `matrix.json` và `scale_w1_processes.json` xác nhận đây là hành vi thật của `ProcessPoolExecutor` với `spawn` trên Windows khi tổng thời gian tác vụ ngắn (~3 s), nên giữ nguyên `predictions.yaml` đã commit và giải thích cơ chế này trong `FINDINGS.md`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:**
  - CP1: Đạt phần laptop (`results/local.json`, `student.txt`), thiếu `results/env.json` GPU.
  - CP2 (S1): Chưa chạy trên GPU thật (dùng fixture dự phòng, điểm D = `0/25`).
  - CP3–CP4 (S2): Hoàn thành toàn bộ (`predictions.yaml` commit trước matrix, 12/12 matrix, `demo_spawn` chạy dưới `spawn`, `shard` imbalance `1.02×`, `policy_queue` đạt `0.64×–1.10×` reference cost trên toàn bộ 6 cặp public seed/cold_s → `30/30` điểm script).
  - CP5 (S3): `python run.py s3 check` đạt `19/19` (`12/12` điểm script), đủ 8 câu hỏi và 3 manifest hợp lệ.
  - **Tổng điểm script công khai (`python run.py grade`):** `42/53` hiển thị trên `grade` (tương ứng `42/67` tổng điểm D của rubric: `0/25` S1 do dùng fixture dự phòng nên các tiêu chí speed-up S1 chưa tính, `30/30` S2, `12/12` S3; `0` cảnh báo sửa file FROZEN). Điểm chính thức còn phụ thuộc phần TA chấm (33 điểm J) và vấn đáp 2 phút.
- **Công cụ AI đã sử dụng:** Sử dụng trợ lý AI coding (Antigravity / Gemini) để hỗ trợ đọc hiểu cấu trúc repo, gợi ý thiết kế `policy_queue`, cấu trúc Kubernetes YAML manifests và kiểm tra lại tính nhất quán số liệu. Toàn bộ các lệnh đo đạc S2 (`matrix`, `scale`, `shard`, `autoscale`), kiểm tra S3 (`s3 check`), và kiểm chứng `policy_queue` trên 6 cặp public seeds + 80 lần chạy unseen seeds đều được tự chạy thực tế và đối chiếu kết quả trên máy.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn nội bộ repo: [`README.md`](../../README.md), [`docs/s1-gpu.md`](../../docs/s1-gpu.md), [`docs/s2-cluster.md`](../../docs/s2-cluster.md), [`docs/s3-design.md`](../../docs/s3-design.md).
- Tài liệu chính thức:
  - Python `concurrent.futures`, `asyncio`, `hashlib.blake2b`: https://docs.python.org/3/library/
  - Kubernetes Probes & KEDA ScaledObject: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/ và https://keda.sh/docs/
  - AWS EC2 `g4dn.xlarge` pricing (Tesla T4 tham chiếu chi phí): https://aws.amazon.com/ec2/instance-types/g4/
