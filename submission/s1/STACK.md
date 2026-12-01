# Section 1 · Stack & Môi trường (`STACK.md`)

## 1. Trạng thái môi trường hiện tại

- **Laptop cục bộ (chạy S2, S3):** Windows (`Thinkpad T14 G4`), Python `3.11.9`, 20 CPU logical cores (`suggested_n_workers: 8`), `numpy 2.4.6`, `PyYAML 6.0.3`, `torch 2.15.0+cpu` (`cuda: False`, không có `nvidia-smi` / GPU rời).
- **Nguồn số liệu S1 hiện tại:** Do máy cá nhân không có GPU CUDA/ROCm, bài nộp tạm thời dùng **fixture dự phòng** [`fixtures/s1_example.json`](../../fixtures/s1_example.json) sao chép nguyên trạng sang [`results/s1.json`](../../results/s1.json) (`valid: false`, `fixture: true`, GPU tham chiếu `Tesla T4 (placeholder)`, `X_gpu_img_s = 2500.0`, `T_cold_s = 20.0`) theo hướng dẫn tại [`docs/setup.md`](../../docs/setup.md).

## 2. Chuỗi stack phần cứng → framework (chuẩn GPU NVIDIA Tesla T4 cho S1)

```text
[Phần cứng GPU]       NVIDIA Tesla T4 (kiến trúc Turing, Compute Capability sm_75, 16 GB GDDR6, Tensor Cores FP16/INT8)
        │
        ▼ (PCIe Gen3 x16 / Kernel mode driver)
[GPU Driver]          NVIDIA Linux/Windows Driver (VD: r535+ / r550+, cung cấp CUDA Driver API libcuda.so)
        │
        ▼ (CUDA Driver API <-> CUDA Runtime API)
[CUDA Runtime & Libs] CUDA Toolkit Runtime (libcudart), cuDNN (tối ưu Conv2d/BatchNorm cho ResNet-18), cuBLAS
        │
        ▼ (C++ ATen / libtorch bindings)
[Framework]           PyTorch (build CUDA tương ứng, vd +cu121 / +cu124) + torchvision
        │
        ▼ (Python code)
[Pipeline bài lab]    lab/s1/pipeline.py (ResNet-18 train 1 epoch & batched inference trên 10k ảnh 64x64)
```

*(Lưu ý: Khi chạy trên Colab/Kaggle, `python run.py check env` sẽ ghi thông tin driver/CUDA/cuDNN thực tế vào `results/env.json`.)*

## 3. Trả lời hai câu hỏi về stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Thông báo lỗi điển hình:**
  `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` hoặc ở mức CUDA API là `cudaErrorInsufficientDriver` (*"CUDA driver version is insufficient for CUDA runtime version"*). Khi kiểm tra `torch.cuda.is_available()` có thể trả về `False` hoặc ném lỗi ngay khi khởi tạo CUDA context.
- **Nằm ở tầng nào:** Lỗi nằm ở **biên giới giao tiếp giữa CUDA Runtime (`libcudart` đi kèm trong wheel PyTorch) và NVIDIA GPU Driver (`libcuda.so` / Kernel Driver)**. Mỗi phiên bản CUDA Runtime yêu cầu phiên bản NVIDIA Driver tối thiểu (theo bảng CUDA Compatibility); khi Driver trên máy cũ hơn phiên bản CUDA Runtime mà wheel PyTorch được biên dịch, Driver không thể phục vụ các lời gọi Driver API mới hơn.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (ví dụ T4 `sm_75`) sẽ ra sao?

- **Kết quả khi chạy:** Chương trình sẽ thất bại khi gọi kernel CUDA đầu tiên với lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device` (tương ứng mã lỗi CUDA `cudaErrorNoKernelImageForDevice`).
- **Vì sao:** Kiến trúc tập lệnh máy (SASS) của GPU NVIDIA không tương thích ngược giữa các thế hệ compute capability. `sm_90` là kiến trúc Hopper (H100), trong khi Tesla T4 là Turing (`sm_75`). Nếu binary/image chỉ biên dịch SASS cho `sm_90` mà không kèm SASS cho `sm_75` hoặc không nhúng PTX trung gian (`compute_75` trở xuống) để driver JIT biên dịch lại cho GPU mục tiêu, GPU `sm_75` sẽ không có mã kernel hợp lệ để thực thi (cũng như máy laptop hiện tại không có GPU CUDA nào nên cũng không chạy được kernel CUDA).
