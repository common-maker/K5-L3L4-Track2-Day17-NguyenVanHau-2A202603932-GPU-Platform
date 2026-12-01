# Section 2 · Phân tích kết quả cụm & song song (`FINDINGS.md`)

> Đo trên laptop Windows (`Thinkpad T14 G4`, Python `3.11.9`, 20 logical cores, `n_workers = 8`), MSSV `2A202603932` (`seed = 1531`, `T_cold_s = 0.395s` từ `results/s1.json` — đo thật trên Tesla T4).
> File dự đoán [`predictions.yaml`](predictions.yaml) được commit trước khi chạy matrix (commit `21016b7`, `predictions_mtime = 1796115947.17 <= matrix.time = 1796116018.57`).

---

## 1. Dự đoán so với số đo Matrix (`n = 8` workers)

Nguồn số liệu: [`results/s2/matrix.json`](../../results/s2/matrix.json). Thời gian đo tuần tự làm mốc (`1.00×`): `w1 = 3.14s`, `w2 = 2.79s`, `w3 = 7.21s`.

| Workload | Mode | Dự đoán (`×`) | Đo được (`×`) | Thời gian (s) | Giải thích chênh lệch |
|---|---|---:|---:|---:|---|
| **w1** (Pure Python, giữ GIL) | sequential | 1.00 | **1.00×** | 3.14 | Mốc chuẩn tuần tự. |
| **w1** | threads | 1.0 | **0.95×** | 3.30 | Khớp dự đoán: GIL chặn không cho các thread chạy bytecode song song, thêm overhead context-switch khiến hơi chậm hơn tuần tự. |
| **w1** | processes | 6.5 | **1.60×** | 1.96 | **Đoán sai (lệch lớn):** Trên Windows dùng `spawn`, việc khởi tạo 8 Python interpreter mới, import lại module và pickle 16 task mất ~1.0–1.5 s cố định; với tổng việc thuần chỉ ~3.14 s, chi phí spawn nuốt phần lớn lợi ích song song. |
| **w1** | async | 1.0 | **0.49×** | 6.44 | Chậm hơn cả tuần tự (~2×) do chạy trong event loop trên 1 thread (không nhường CPU vì không có `await`) cộng thêm chi phí tạo coroutine/gather và biến động CPU. |
| **w2** (`sha256` C, nhả GIL) | sequential | 1.00 | **1.00×** | 2.79 | Mốc chuẩn tuần tự. |
| **w2** | threads | 6.5 | **7.70×** | 0.36 | **Nhanh hơn dự đoán:** `hashlib.sha256` nhả GIL trong C nên 8 thread chạy thật sự song song trên 20 logical cores mà **không tốn chi phí spawn** (chỉ 0.36 s), đạt 96% hiệu suất lý tưởng trên 8 worker. |
| **w2** | processes | 6.0 | **2.54×** | 1.10 | **Đoán sai:** Cũng như `w1`, phần tính toán `sha256` trên 8 process chỉ mất ~0.36 s nhưng cộng thêm ~0.7–0.8 s chi phí `spawn` trên Windows nên tổng thời gian là 1.10 s (chậm gấp 3× so với `threads`). |
| **w2** | async | 1.0 | **0.77×** | 3.63 | Coroutine CPU-bound chạy tuần tự trên một event loop duy nhất, cộng thêm overhead lập lịch event loop. |
| **w3** (Socket IO 60 ms) | sequential | 1.00 | **1.00×** | 7.21 | Mốc chuẩn tuần tự (~96 × 75 ms). |
| **w3** | threads | 7.5 | **8.55×** | 0.84 | Khớp tốt (nhanh hơn nhẹ do overhead kết nối cục bộ song song ổn định hơn tuần tự trên Windows). |
| **w3** | processes | 6.5 | **5.55×** | 1.30 | Chậm hơn `threads`/`async` đúng ~0.4–0.5 s vì phải trả chi phí `spawn` 8 process cho công việc thuần IO. |
| **w3** | async | 7.8 | **7.60×** | 0.95 | Khớp rất sát dự đoán (`asyncio.Semaphore(8)` giữ đúng 8 kết nối đồng thời, trả kết quả đúng thứ tự với footprint nhẹ). |

**Bài học rút ra:** Với công việc thư viện C nhả GIL (`w2`) hoặc IO-bound (`w3`), **threads** (hoặc **async** cho IO) vượt trội rõ rệt so với `processes` khi kích thước batch ngắn (~3s) trên hệ điều hành dùng `spawn`, vì tránh được chi phí khởi động interpreter.

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Nguồn số liệu: [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json) (`w1`, mode `processes`, 16 tasks):

| `n` (processes) | Thời gian `T(n)` (s) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | Hệ số `s` suy ra tại điểm `n` |
|---:|---:|---:|---:|---:|
| 1 | 2.670 | 1.00× | 100% | — |
| 2 | 1.755 | 1.52× | 76% | 0.315 |
| 4 | 1.529 | 1.75× | 44% | 0.430 |
| 8 | 1.876 | 1.42× | 18% | 0.660 |

Áp dụng mô hình Amdahl $S(n) = \frac{1}{s + (1-s)/n}$ bằng bình phương tối thiểu trên $n \in \{2, 4, 8\}$ thu được:

$$s \approx 0.523 \quad (\approx 52.3\% \text{ phần không song song được hiệu dụng cho bài toán 16 task})$$

**Ý nghĩa của `s` và vì sao `n = 8` lại chậm hơn `n = 4`:**
- Với workload `w1` có 16 task ngắn (~2.67 s khi chạy 1 process), phần không song song được không nằm trong vòng lặp `w1_route_cost`, mà đến từ **thời gian khởi động `ProcessPoolExecutor` với `spawn`** (tạo process mới trên Windows, nạp lại Python & import module `lab.s2.workloads`) và **IPC/pickle** giữa parent và worker.
- Khi tăng `n` từ 4 lên 8, thời gian tính toán song song giảm từ ~0.67 s xuống ~0.33 s (tiết kiệm ~0.34 s), nhưng chi phí tạo thêm 4 process `spawn` tăng nhiều hơn 0.34 s, khiến tổng thời gian **tăng ngược** từ `1.53 s` lên `1.88 s` (hiệu suất rơi từ 44% xuống 18%). Điều này phản ánh thực tế rằng mô hình Amdahl thuần ($s$ hằng số) chưa tính phần **chi phí cố định tăng theo $n$** (overhead $\propto n$) của việc tạo process.

---

## 3. Chia dữ liệu (`shard.py`)

Nguồn số liệu: [`results/s2/shard.json`](../../results/s2/shard.json), kiểm chứng trên 6,000 kiện hàng và 4 worker (`spawn`):

- **Hai lỗi ban đầu trong starter:**
  1. `shard_key` chỉ lấy mã kho (`HCM`, `HN`, ...), trong đó riêng `"HCM"` chiếm 9/20 = 45% dữ liệu (`imbalance >= 1.8×`).
  2. `shard_of` dùng `hash(key) % n`: trên Python 3, `PYTHONHASHSEED` được sinh ngẫu nhiên cho mỗi process `spawn`, nên 4 worker ra 4 giá trị `hash("HCM")` khác nhau → kiện hàng bị xử lý trùng lặp hoặc bị bỏ sót hoàn toàn.
- **Sau khi sửa** (dùng toàn bộ `parcel_id` làm key và `hashlib.blake2b` 8-byte deterministic hash):
  - `processed_once = 6000`, `duplicates = 0`, `missing = 0`
  - Phân bố mỗi worker: `{rank 0: 1495, rank 1: 1526, rank 2: 1502, rank 3: 1477}`
  - `imbalance = 1.02×` (mục tiêu $\le 1.25\times$), `wall_s = 2.88 s`.

---

## 4. So sánh Policy Autoscaling: `policy_cpu` (A) vs `policy_queue` (B)

Nguồn số liệu: [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json) và [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json) (cùng điều kiện tải: `seed = 1531`, `T_cold_s = 0.395s` lấy từ `results/s1.json` trên Tesla T4, `capacity = 8.0 tasks/s`, SLO wait `2.0s`).

| Chỉ số | Policy A (`policy_cpu`) | Policy B (`policy_queue`) | Chênh lệch / Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **201.0 s** | **2.0 s** | Giảm **100.5×** (đạt đúng ngưỡng SLO `2.0 s`) |
| `slo_violation_rate` (> 2 s) | **96.5%** | **1.3%** | Giảm 95.2 điểm % |
| `worker_seconds` | 287.0 | 555.0 | Tăng 1.93× để xử lý gọn đợt burst |
| `late_task_seconds` | 232,604.0 | 29.0 | Giảm **8,020×** |
| **Tổng chi phí** (`ws + 0.2 × late`) | **46,807.8** | **560.8** | **Rẻ hơn 83.5×** |
| `scale_changes` | 0 | 7 | `policy_cpu` không scale lần nào |

**Vì sao `policy_cpu` thất bại hoàn toàn và `policy_queue` hiệu quả hơn:**
1. **CPU không phản ánh tải IO-bound:** Theo mô hình trong [`sim.py`](../../lab/s2/sim.py), một worker IO-bound chạy hết 100% công suất chỉ tiêu tốn `CPU_PER_BUSY = 15%` CPU. Vì ngưỡng mục tiêu của `policy_cpu` là `60%`, hệ thống không bao giờ vượt ngưỡng để scale up (`scale_changes = 0`), giữ đúng 1 worker trong suốt 90 s tải và phải mất gần 290 s mới xả hết 1,672 tác vụ tồn đọng.
2. **Cách `policy_queue` khắc phục:** `policy_queue` ước lượng trực tiếp tốc độ đến $\hat{\lambda}$ (EMA từ `obs.running` và độ biến thiên `obs.waiting`) kết hợp lượng tồn đọng cần xả theo horizon tỷ lệ với `cold_s`, tính tổng số worker cần thiết (bao gồm cả `obs.starting` để không đếm thiếu/đếm trùng khi worker đang cold-start) và giữ ổn định qua cửa sổ cooldown khi hàng đợi còn việc, giúp chi phí đạt mức **0.64×–1.10×** so với reference cost trên bộ public seeds.
