# LogiX-VN Parcel Image Classification — Thiết kế Scale 100×

> **Nguồn số liệu đo thật:**
> - **S1 ([`results/s1.json`](../../results/s1.json), `valid: true`, `bench_amp.json`):** đo thật trên **NVIDIA Tesla T4** (Google Colab), ResNet-18 FP16 + `channels_last`, `batch = 256`, đạt `X_gpu_img_s = 24,261.27 img/s` (**13.77×** baseline), `p50_ms = 7.13 ms`, `p95_ms = 10.11 ms`, `T_cold_s = 0.395 s` (model load + warm-up batch), `agreement = 0.9970`.
> - **S2 ([`results/s2.json`](../../results/s2.json), `seed = 1531`):** đo thật trên laptop Windows (20 cores), `policy_queue` đạt `p95_wait_s = 2.0 s` (chi phí `560.8`) so với `policy_cpu` đạt `p95_wait_s = 201.0 s` (chi phí `46,807.8`).
> Mọi con số dưới đây khớp 100% với [`design.yaml`](design.yaml).

---

## 1. Ứng dụng và tải

- **Người dùng & luồng request:** Hệ thống phân loại ảnh kiện hàng tại **100 trung tâm phân loại vùng LogiX-VN** (mở rộng 100× từ 1 trạm đa băng chuyền ở S1). Camera băng chuyền chụp ảnh kiện hàng → Gateway (`api-preprocess`) kiểm tra kích thước, giải mã JPEG (C extension), gom batch & đẩy vào hàng đợi → dịch vụ GPU (`resnet18-infer`) chạy ResNet-18 FP16 (`64×64`, 10 lớp tuyến đường) → trả nhãn về PLC điều khiển cần gạt.
- **Thông số tải & SLO:**
  - **1× (1 trung tâm):** ~150 req/s trung bình, ~600 req/s giờ cao điểm (nhiều làn băng chuyền song song).
  - **100× (100 trung tâm):** $\lambda_{\text{peak}} = 60{,}000\text{ req/s}$, tỷ lệ $\text{peak}/\text{avg} = 4.0$ ($\lambda_{\text{avg}} = 15{,}000\text{ req/s}$; cao điểm 18:00–22:00 khi xe tải tập kết).
  - **SLO:** $p_{95} \le 200\text{ ms}$ (từ lúc camera chụp tới khi PLC kích hoạt cần gạt).
- **Kịch bản thay thế khi giả định sai:** Nếu dịp sale (11.11 / Tết) tăng tải gấp đôi lên 120,000 req/s, `maxReplicaCount` tăng từ 4 lên 7–8 Tesla T4 hoặc nâng cấp sang TensorRT INT8 (tăng $X_{\text{gpu}}$ lên ~40k+ img/s/T4).

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

1. **Tầng `api-preprocess` (CPU-bound / IO-bound):**
   - Số liệu S2 ([`results/s2/matrix.json`](../../results/s2/matrix.json)): workload `w2` (`sha256` C extension nhả GIL) đạt **7.70×** với `threads` trên 8 worker (`0.36 s` vs `2.79 s`), và `w3` (socket IO) đạt **8.55×** (`threads`) và **7.60×** (`async`); ngược lại code Python thuần giữ GIL (`w1`) chỉ đạt **0.95×** với `threads` và có hệ số tuần tự Amdahl $s \approx 0.523$ dưới `spawn`. Vì vậy tầng tiền xử lý phải dùng thư viện C nhả GIL (`libjpeg-turbo` / NumPy) kết hợp async IO, đồng thời đẩy resize/normalize vào GPU như đã chứng minh ở S1 (`gpu_preproc` tăng infer từ `2,433` lên `8,767 img/s`).
2. **Tầng `resnet18-infer` (GPU-bound):**
   - Số liệu S1 ([`results/s1.json`](../../results/s1.json)): 1 Tesla T4 chạy ResNet-18 FP16 + `channels_last` (`amp`) đạt **`24,261.27 img/s`** với `p95_ms = 10.11 ms` ở `batch = 256` và `T_cold_s = 0.395 s`. Đây là tầng tốn chi phí phần cứng nhất nên phải sizing trước và scale theo `queue_depth`.

---

## 3. Sizing (Tầng CPU + Tầng GPU)

Công thức chuẩn: $\text{replicas}_{\text{peak}} = \lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$, định luật Little $L = \lambda W$, và headroom khởi động nguội $H_{\text{cold}} = \lambda \cdot T_{\text{cold}}$.

| Tầng | $\lambda \cdot \text{share}$ | $X$ (req/s/pod) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-preprocess` (CPU) | 60,000 | 5,000 | 0.70 | **18** (`ceil(17.14)`) | 5 | 0.012 | **720.0** | 5.0 | 300,000 |
| `resnet18-infer` (GPU T4) | 60,000 | 24,261.27 | 0.75 | **4** (`ceil(3.30)`) | 2 | 0.0101 | **606.0** | 0.395 | **23,672** *(model)* |

**Phân tích headroom $\lambda \cdot T_{\text{cold}}$:**
- Thời gian khởi động tầng model đo ở S1 là $T_{\text{cold}} = 0.395\text{ s}$ ($\lambda \cdot T_{\text{cold}} \approx 23{,}672\text{ requests}$); tuy nhiên trên cụm Kubernetes thực tế, tổng cold start bao gồm cả pull image/lập lịch pod có thể tới ~15–20 s.
- Đặt `replicas_min = 2` GPU T4 tạo sẵn năng lực tức thời **`48,522 req/s`** (gấp 3.2× tải trung bình `15,000 req/s`), hấp thụ trọn vẹn các đợt tăng tải đột ngột trong lúc KEDA khởi động thêm replica thứ 3–4.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  C["100 Trung tâm Camera<br/>(peak 60,000 req/s)"] --> LB["Ingress / L7 Load Balancer"]
  LB --> API["api-preprocess<br/>Deployment · CPU (5–18 pods)<br/>libjpeg-turbo + async client"]
  API --> Q["Redis / NATS Queue<br/>(đo queue_depth)"]
  Q --> KEDA["KEDA ScaledObject<br/>scale theo queue_depth"]
  KEDA -.scale 2..4.-> GPU["resnet18-infer<br/>InferenceService · Tesla T4 (2–4 pods)<br/>FP16 + channels_last · p95=10.11ms"]
  GPU --> API
  API --> PLC["PLC Cần gạt băng chuyền<br/>(SLO p95 <= 200 ms)"]
```

- **Vì sao KHÔNG scale tầng GPU theo CPU (chứng minh từ S2):**
  Trong S2 ([`results/s2.json`](../../results/s2.json), `seed = 1531`, `T_cold_s = 0.395 s`), worker chờ IO/GPU chỉ đạt tối đa `15%` CPU nên `policy_cpu` đứng yên ở 1 worker (`scale_changes = 0`), khiến `p95_wait_s` vọt lên **`201.0 s`** và tổng chi phí lên **`46,807.8`**. Ngược lại, `policy_queue` giữ `p95_wait_s = 2.0 s` (đúng SLO) và tổng chi phí chỉ **`560.8`** (**rẻ hơn 83.5×**). Vì vậy tầng GPU bắt buộc scale theo `queue_depth` bằng KEDA.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **2–4 GPU NVIDIA Tesla T4 (16 GB VRAM, `sm_75`)** trên node `g4dn.xlarge`, cấp phát **`dedicated`** (1 GPU nguyên/replica).
- **Vì sao chọn `dedicated`:**
  - T4 (`sm_75`) không hỗ trợ MIG phần cứng (MIG chỉ có từ Ampere A100/A30 trở lên).
  - Time-slicing hoặc MPS chia sẻ 1 GPU giữa nhiều pod sẽ gây nhiễu tail latency (`p95`), trong khi tải peak `60,000 req/s` cần 3.3 GPU (tức 4 GPU chạy ở ~75–82% tải) nên dedicated vừa tận dụng tốt GPU vừa giữ ổn định `p95 = 10.11 ms`.
- **Quota đa team:** Dùng **Kueue `ClusterQueue` / `ResourceFlavor`** cấp `nominalQuota: 4` GPU cho namespace `logix-sorting` (2 GPU reserved 24/7 + 2 GPU burst ưu tiên cao khi vào giờ cao điểm).

---

## 6. Manifest (`submission/s3/manifests/`)

3 file YAML hợp lệ trong [`manifests/`](manifests/):
1. [`01-gpu-inference.yaml`](manifests/01-gpu-inference.yaml): `Deployment` + `Service` cho `resnet18-infer`, yêu cầu số nguyên `nvidia.com/gpu: 1`, `readinessProbe` (`/health/ready`) chỉ báo Ready sau khi load xong trọng số FP16 và chạy xong batch warm-up đầu tiên.
2. [`02-keda-autoscaler.yaml`](manifests/02-keda-autoscaler.yaml): KEDA `ScaledObject` scale `2..4` replica theo độ dài hàng đợi Redis `parcel:infer:queue`, `cooldownPeriod: 120` để tránh scale-down vội vã.
3. [`03-cpu-gateway.yaml`](manifests/03-cpu-gateway.yaml): `Deployment` + `Service` + `HPA` cho tầng `api-preprocess` (`5..18` pods).

---

## 7. Khi hệ thống hỏng (3 tình huống đặc thù)

| Tình huống hỏng | Phát hiện (`detect`) | Phản ứng (`respond`) |
|---|---|---|
| **1. Đợt burst vượt headroom cold start** ($\lambda \cdot T_{\text{cold}} \approx 23.7\text{k}$ model warm-up, tới $1.2\text{M}$ nếu pod phải pull image 20 s) | `queue_depth > 5,000` và `p95` end-to-end vượt ngưỡng cảnh báo `180 ms`. | Giữ ấm tối thiểu 2 GPU (`48,522 req/s`), KEDA đẩy lên 4 GPU; nếu hàng đợi vượt `25,000`, tạm bỏ frame audit phụ để bảo vệ làn phân loại chính. |
| **2. Ảnh kiện hàng lỗi / quá khổ (corrupted JPEG hoặc ảnh 8K)** gây nghẽn decode hoặc OOM ở `api-preprocess` | Tỷ lệ lỗi decode `> 1%`, HTTP `413/422` tăng hoặc RSS RAM pod vượt `85%`. | Chặn cứng payload $\le 2\text{ MB}$ và độ phân giải $\le 4096\times 4096$ trước khi decode; trả nhanh `400` chuyển kiện sang làn thủ công. |
| **3. GPU thermal throttling / lỗi ECC hoặc treo PCIe** khiến thông lượng T4 tụt dưới `18,000 img/s` | DCGM báo throttle hoặc `p95` inference per-batch vượt `25 ms` (2.5× mức chuẩn `10.11 ms`) trong 3 cửa sổ liên tiếp. | Đánh fail `readinessProbe` để rút pod khỏi Service endpoints, cordon/thay thế GPU node lỗi và dồn tải sang replica khỏe mạnh. |

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham chiếu:** AWS `g4dn.xlarge` (1× Tesla T4 16 GB) giá on-demand **$0.526 / GPU-giờ**.
- **Chi phí vận hành hàng ngày:**
  - Mức tối thiểu (24h ở `replicas_min = 2`): $2 \times 24 = \mathbf{48.0\text{ GPU-giờ/ngày}}$ ($\approx \$25.25/\text{ngày}$).
  - Mức tối đa (24h ở `replicas_peak = 4`): $4 \times 24 = \mathbf{96.0\text{ GPU-giờ/ngày}}$ ($\approx \$50.50/\text{ngày}$).
  - Lịch thực tế (18h × 2 GPU + 6h × 4 GPU = **60 GPU-giờ/ngày** = **$31.56/ngày** phục vụ $15{,}000 \times 86{,}400 = 1.296\text{ tỷ request/ngày}$):
    $$\text{Chi phí / 1,000 request} = \frac{\$31.56}{1{,}296{,}000} \approx \mathbf{\$0.000024\text{ / 1,000 request}}$$
- **Phương án rẻ hơn & cái giá phải trả:**
  - **Phương án:** Chuyển sang **TensorRT INT8** (tăng throughput T4 ~1.7–2× lên ~42,000 img/s) kết hợp chạy **2 replica peak trên Spot Instance (~$0.16/GPU-giờ)** và giữ 1–2 GPU On-Demand làm nền.
  - **Tiết kiệm:** Hạ chi phí GPU hàng ngày khoảng **45–55%** (~$\$14\text{–}\$17/\text{ngày}$).
  - **Cái giá phải trả:** Cần thêm bước hiệu chuẩn INT8 (`calibration`) và kiểm chứng lại `agreement >= 0.98`; đồng thời Spot Instance có rủi ro bị thu hồi với cảnh báo 2 phút, làm tăng nguy cơ nhảy `p95` nếu thu hồi đúng giờ cao điểm.
