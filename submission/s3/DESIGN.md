# LogiX-VN Parcel Image Classification — Thiết kế Scale 100×

> **Nguồn số liệu:** S1 sử dụng fixture dự phòng [`results/s1.json`](../../results/s1.json) (`Tesla T4 placeholder`, `valid: false`, `X_gpu_img_s = 2500.0`, `p95_ms = 110.0`, `T_cold_s = 20.0`) do laptop cá nhân không có GPU; S2 sử dụng số đo thật trên laptop (`seed = 1531`) trong [`results/s2.json`](../../results/s2.json). Mọi con số dưới đây khớp 100% với [`design.yaml`](design.yaml).

---

## 1. Ứng dụng và tải

- **Người dùng & luồng request:** Hệ thống phân loại ảnh kiện hàng tại **100 trạm phân loại LogiX-VN** (mở rộng từ 1 trạm ở bài S1). Camera băng chuyền chụp ảnh kiện hàng → Gateway (`api-preprocess`) kiểm tra, giải mã JPEG, gom batch & đẩy vào hàng đợi → dịch vụ GPU (`resnet18-infer`) chạy ResNet-18 (64×64, 10 lớp tuyến đường) → trả nhãn về PLC điều khiển cần gạt.
- **Thông số tải & SLO:**
  - **1× (1 trạm):** ~15 req/s trung bình, ~60 req/s giờ cao điểm.
  - **100× (100 trạm):** $\lambda_{\text{peak}} = 6{,}000\text{ req/s}$, tỷ lệ $\text{peak}/\text{avg} = 4.0$ ($\lambda_{\text{avg}} = 1{,}500\text{ req/s}$ trong các khung giờ thấp điểm; cao điểm 18:00–22:00 khi xe tải tập kết).
  - **SLO:** $p_{95} \le 200\text{ ms}$ (khoảng cách từ camera đến cần gạt ở tốc độ băng chuyền 2 m/s cho phép tổng thời gian xử lý + truyền mạng dưới 250 ms).
- **Kịch bản dự phòng nếu giả định sai:** Nếu cao điểm tăng gấp đôi lên 12,000 req/s vào dịp sale (11.11/Tết), `maxReplicaCount` của tầng GPU có thể tăng từ 4 lên 8 T4 hoặc chuyển sang TensorRT FP16/INT8 để tăng $X_{\text{gpu}}$ lên ~2× mà không đổi số GPU.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

1. **Tầng `api-preprocess` (CPU-bound / IO-bound):**
   - Trong S2, workload `w2` (`sha256` C extension nhả GIL) đạt **7.70×** với `threads` trên 8 worker (`0.36 s` so với `2.79 s`), còn `w3` (socket IO) đạt **8.55×** (`threads`) và **7.60×** (`async`). Điều này chứng minh nếu dùng các thư viện C nhả GIL (Pillow-SIMD / libjpeg-turbo / NumPy) kết hợp async IO cho hàng đợi, node CPU scale gần tuyến tính; ngược lại, xử lý ảnh thuần Python giữ GIL (`w1`: `threads` chỉ **0.95×**) hoặc dùng `policy_cpu` cho việc có chờ IO sẽ tắc nghẽn nghiêm trọng.
2. **Tầng `resnet18-infer` (GPU-bound):**
   - Số liệu từ S1 (`results/s1.json`): 1 GPU Tesla T4 đạt $X_{\text{gpu}} = 2{,}500\text{ img/s}$ ở `batch = 256` với `p95_ms = 110.0 ms` và `T_cold_s = 20.0 s`.
   - Tại tải $\lambda_{\text{peak}} = 6{,}000\text{ req/s}$, thời gian compute + PCIe transfer trên GPU chiếm phần lớn latency ($110\text{ ms} / 200\text{ ms}$ SLO) và chi phí hạ tầng.

---

## 3. Sizing (Tầng CPU + Tầng GPU)

Công thức chuẩn: $\text{replicas}_{\text{peak}} = \lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$, định luật Little $L = \lambda W$, và headroom khởi động nguội $H_{\text{cold}} = \lambda \cdot T_{\text{cold}}$.

| Tầng | $\lambda \cdot \text{share}$ | $X$ (req/s/pod) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-preprocess` (CPU) | 6,000 | 500 | 0.70 | **18** (`ceil(17.14)`) | 5 | 0.012 | **72.0** | 5.0 | 30,000 |
| `resnet18-infer` (GPU T4) | 6,000 | 2,500 | 0.75 | **4** (`ceil(3.20)`) | 2 | 0.110 | **660.0** | 20.0 | **120,000** |

**Phân tích headroom $H_{\text{cold}} = \lambda_{\text{peak}} \cdot T_{\text{cold}} = 6{,}000 \times 20 = 120{,}000\text{ requests}$:**
- Một GPU T4 mới mất $T_{\text{cold}} = 20\text{ s}$ để kéo image/load trọng số ResNet-18 và warm-up. Nếu để scale từ 0 hoặc giữ `replicas_min = 1` (chỉ gánh được 2,500 req/s), một đợt burst 6,000 req/s sẽ làm tồn đọng $(6000 - 2500) \times 20 = 70{,}000$ ảnh chỉ trong 20 s — vượt xa SLO 200 ms.
- Do đó, ta đặt `replicas_min = 2` T4 (năng lực tức thời $5{,}000\text{ req/s}$, dư sức gánh tải trung bình 1,500 req/s và cho phép scale trước từ ngưỡng 75% tải trước khi hàng đợi phình to).

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  C["100 Trạm Camera<br/>(peak 6,000 req/s)"] --> LB["Ingress / L7 Load Balancer"]
  LB --> API["api-preprocess<br/>Deployment · CPU (5–18 pods)<br/>libjpeg-turbo + async client"]
  API --> Q["Redis / NATS Queue<br/>(đo queue_depth)"]
  Q --> KEDA["KEDA ScaledObject<br/>scale theo queue_depth"]
  KEDA -.scale 2..4.-> GPU["resnet18-infer<br/>InferenceService · Tesla T4 (2–4 pods)<br/>batch <= 256 · p95=110ms"]
  GPU --> API
  API --> PLC["PLC Cần gạt băng chuyền<br/>(SLO p95 <= 200 ms)"]
```

- **Vì sao KHÔNG scale tầng GPU theo CPU (chứng minh từ S2):**
  Trong S2 ([`results/s2.json`](../../results/s2.json)), worker chờ IO/GPU chỉ tiêu tốn tối đa ~15% CPU ngay cả khi đã quá tải. `policy_cpu` giữ nguyên 1 worker khiến `p95_wait_s` vọt lên **201.0 s** (chi phí **46,807.8**), trong khi `policy_queue` (scale theo độ dài hàng đợi và tính tới cold start) giảm `p95_wait_s` xuống **15.0 s** (giảm **13.4×**) và tổng chi phí xuống **3,734.8** (giảm **12.5×**). Vì vậy, tầng GPU bắt buộc dùng KEDA `ScaledObject` đo `queue_depth`.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **2–4 GPU NVIDIA Tesla T4 (16 GB VRAM)** trên node `g4dn.xlarge` (`dedicated`: 1 GPU/replica).
- **Lý do chọn `dedicated` thay vì time-slicing / MPS / MIG:**
  - ResNet-18 batch 256 đạt $2{,}500\text{ img/s}$ với `p95 = 110 ms`. T4 (`sm_75`) không hỗ trợ MIG phần cứng (MIG chỉ có từ Ampere A100/A30/L40 trở lên).
  - Time-slicing hoặc MPS giữa nhiều pod chung 1 T4 làm tăng tail latency (`p95` có thể vượt SLO 200 ms khi nhiễu bộ nhớ/SM contention), trong khi với quy mô 6,000 req/s ta cần tới 3.2 GPU — tức mỗi GPU đã chạy ở ~75–85% năng lực thực, không bị lãng phí tài nguyên khi cấp dedicated.
- **Chia sẻ đa team & Quota:** Nếu cụm Kubernetes dùng chung với team khác (ví dụ team OCR/Training), cấu hình **Kueue `ClusterQueue` / `ResourceFlavor`** đặt `nominalQuota: 4` GPU cho namespace `logix-sorting` (bảo đảm 2 GPU reserved luôn chạy production và cho phép vay thêm tối đa 2 GPU nhàn rỗi khi peak).

---

## 6. Manifest (`submission/s3/manifests/`)

Triển khai bằng 3 file YAML hợp lệ trong [`manifests/`](manifests/):
1. [`01-gpu-inference.yaml`](manifests/01-gpu-inference.yaml): `Deployment` + `Service` cho tầng `resnet18-infer`, yêu cầu số nguyên `nvidia.com/gpu: 1`, `readinessProbe` gọi `/health/ready` (chỉ pass sau khi load xong checkpoint và chạy xong 1 batch warm-up trên GPU, khớp với `T_cold_s = 20s`).
2. [`02-keda-autoscaler.yaml`](manifests/02-keda-autoscaler.yaml): `ScaledObject` của KEDA scale theo `queue_depth` trên Redis list `parcel:infer:queue`, `minReplicaCount: 2`, `maxReplicaCount: 4`, `cooldownPeriod: 120` (gấp 6× `T_cold_s` để tránh scale-down vội vã rồi trả lại cold start).
3. [`03-cpu-gateway.yaml`](manifests/03-cpu-gateway.yaml): `Deployment` + `Service` + `HorizontalPodAutoscaler` cho tầng `api-preprocess` (5–18 pods), scale theo concurrency/CPU của tầng tiền xử lý.

---

## 7. Khi hệ thống hỏng (3 tình huống đặc thù)

| Tình huống hỏng | Phát hiện (`detect`) | Phản ứng (`respond`) |
|---|---|---|
| **1. Đợt burst bất thường vượt quá headroom `λ·T_cold = 120k`** (ví dụ 20 trạm đồng loạt xả băng chuyền sau cúp điện) | `queue_depth > 5,000` và `p95` latency tiến sát ngưỡng cảnh báo `180 ms`. | Giữ tối thiểu 2 GPU luôn ấm (`5,000 req/s`), KEDA đẩy lên 4 GPU ngay lập tức; nếu hàng đợi vượt `15,000`, tạm bỏ qua frame audit chất lượng phụ để ưu tiên 100% ảnh phân loại tuyến chính. |
| **2. Ảnh kiện hàng lỗi / quá khổ (corrupted JPEG hoặc ảnh 8K nhầm từ camera)** gây nghẽn decode hoặc OOM ở `api-preprocess` | Tỷ lệ lỗi decode `> 1%`, HTTP `413/422` tăng vọt hoặc RAM pod CPU vượt `85%` limit. | Chặn kích thước payload $\le 2\text{ MB}$ và độ phân giải $\le 4096\times 4096$ trước khi decode; trả nhanh mã fallback `400` đưa kiện sang làn kiểm tra thủ công để bảo vệ toàn bộ batch. |
| **3. GPU bị thermal throttling / lỗi ECC hoặc treo PCIe** khiến thông lượng T4 tụt xuống dưới `2,000 img/s` | DCGM báo GPU clock/power throttle hoặc `p95` inference per-batch vượt `140 ms` trong 3 cửa sổ liên tiếp. | Đánh fail `readinessProbe` trên pod lỗi để Service rút endpoint ngay, cordon node GPU lỗi và chuyển tải sang các replica khỏe mạnh còn lại. |

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham chiếu:** AWS `g4dn.xlarge` (1× Tesla T4 16 GB, 4 vCPU, 16 GB RAM) giá on-demand **$0.526 / GPU-giờ**.
- **Chi phí vận hành hàng ngày:**
  - Mức tối thiểu (nếu chạy 24h ở `replicas_min = 2`): $2 \times 24 = \mathbf{48.0\text{ GPU-giờ/ngày}}$ ($\approx \$25.25/\text{ngày}$).
  - Mức tối đa (nếu chạy 24h ở `replicas_peak = 4`): $4 \times 24 = \mathbf{96.0\text{ GPU-giờ/ngày}}$ ($\approx \$50.50/\text{ngày}$).
  - Lịch thực tế (18 giờ thường × 2 GPU + 6 giờ cao điểm × 4 GPU = **60 GPU-giờ/ngày**, tổng tiền **$31.56/ngày** phục vụ $1{,}500 \times 86{,}400 = 129.6\text{ triệu request/ngày}$):
    $$\text{Chi phí / 1,000 request} = \frac{\$31.56}{129{,}600} \approx \mathbf{\$0.00024\text{ / 1,000 request}}$$
- **Phương án rẻ hơn & cái giá phải trả:**
  - **Phương án:** Biên dịch ResNet-18 sang **TensorRT INT8** (tăng throughput T4 ~2× từ 2,500 lên ~5,000 img/s) kết hợp chạy **2 replica trên Spot Instance (~$0.16/GPU-giờ)** cho tải vượt ngưỡng (peak), giữ 1–2 GPU On-Demand làm nền.
  - **Tiết kiệm:** Giảm số GPU peak từ 4 xuống 2 và hạ chi phí GPU-giờ trung bình khoảng **45–55%** (~$\$14\text{–}\$17/\text{ngày}$).
  - **Cái giá phải trả:** (1) Cần thêm pipeline hiệu chuẩn INT8 (`calibration dataset`) và kiểm tra lại `agreement >= 0.98` sau lượng tử hóa; (2) Spot instance có nguy cơ bị thu hồi với thông báo trước 2 phút, làm tăng rủi ro vi phạm SLO `200 ms` trong thời gian $T_{\text{cold}} = 20\text{ s}$ nếu spot bị gián đoạn đúng giờ cao điểm.
