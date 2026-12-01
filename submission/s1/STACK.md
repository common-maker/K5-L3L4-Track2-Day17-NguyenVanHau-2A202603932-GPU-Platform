# Section 1 · Stack & Môi trường (`STACK.md`)

## 1. Thông tin môi trường thực tế (`results/env.json`)

Số liệu thu từ `python run.py check env` trên **Google Colab (T4 GPU)** ([`results/env.json`](../../results/env.json)):

- **Hệ điều hành / CPU:** `Linux 6.6.159+` (`x86_64`), **2 vCPU**, Python `3.13.16`
- **GPU:** **NVIDIA Tesla T4**, VRAM `15360 MiB` (15 GiB / 16 GB GDDR6), Compute Capability **`7.5` (`sm_75`, Turing)**
- **NVIDIA Driver:** `580.82.07`
- **CUDA Runtime (PyTorch build):** `13.0` (`torch 2.14.1+cu130`)
- **cuDNN:** `92800`
- **Laptop chạy S2/S3:** Windows (`Thinkpad T14 G4`), Python `3.11.9`, 20 logical cores (`suggested_n_workers = 8`, [`results/local.json`](../../results/local.json)).

## 2. Chuỗi stack phần cứng → framework của máy đo S1

```text
[Phần cứng GPU]       NVIDIA Tesla T4 (kiến trúc Turing, Compute Capability sm_75, 15360 MiB GDDR6, FP16 Tensor Cores)
        │
        ▼ (PCIe Gen3 x16 / Kernel mode driver)
[GPU Driver]          NVIDIA Linux Driver 580.82.07 (cung cấp CUDA Driver API libcuda.so)
        │
        ▼ (CUDA Driver API <-> CUDA Runtime API)
[CUDA Runtime & Libs] CUDA Runtime 13.0 (libcudart) + cuDNN 92800 (tối ưu Conv2d/BN cho ResNet-18) + cuBLAS
        │
        ▼ (C++ ATen / libtorch bindings)
[Framework]           PyTorch 2.14.1+cu130 + torchvision (Python 3.13.16)
        │
        ▼ (Python code)
[Pipeline bài lab]    lab/s1/pipeline.py (ResNet-18 train 1 epoch & batched inference trên 10k ảnh 64×64)
```

## 3. Trả lời hai câu hỏi về stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Thông báo lỗi điển hình:**
  `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` hoặc ở mức CUDA API là `cudaErrorInsufficientDriver` (*"CUDA driver version is insufficient for CUDA runtime version"*). `torch.cuda.is_available()` có thể trả về `False` hoặc báo lỗi ngay khi khởi tạo CUDA context.
- **Nằm ở tầng nào:** Lỗi nằm ở **biên giới giao tiếp giữa CUDA Runtime (`libcudart` đóng gói trong wheel PyTorch) và NVIDIA GPU Driver (`libcuda.so` / Kernel Driver)**. Trên máy đo của mình, driver `580.82.07` hỗ trợ được `CUDA 13.0`; nếu cài wheel build cho phiên bản CUDA đòi hỏi driver mới hơn `580.82.07`, driver trên host không thể phục vụ lời gọi Driver API mới hơn.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (Tesla T4 `sm_75`) sẽ ra sao?

- **Kết quả khi chạy:** Chương trình sẽ báo lỗi ngay khi gọi kernel CUDA đầu tiên: `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
- **Vì sao:** Mã máy SASS của GPU NVIDIA gắn chặt với từng thế hệ kiến trúc. `sm_90` là Hopper (H100), trong khi GPU đo của mình là **Tesla T4 (`sm_75`, Turing)**. Nếu image/binary chỉ biên dịch SASS cho `sm_90` mà không kèm SASS cho `sm_75` hoặc PTX trung gian (`compute_75` trở xuống) để driver JIT biên dịch lại, GPU `sm_75` không có kernel tương thích để thực thi.
