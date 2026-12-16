# Benchmark results (NVIDIA A40, fp16)

Speedup is vs. the eager PyTorch baseline; target >= 1.5x.

| op | shape | impl | baseline ms | kernel ms | speedup | throughput | target |
|---|---|---|---:|---:|---:|---:|:---:|
| layernorm | 4096x768 | cuda | 0.028 | 0.027 | 1.03x | 459 GB/s | no |
| layernorm | 4096x768 | triton | 0.028 | 0.027 | 1.04x | 463 GB/s | no |
| add_rmsnorm | 4096x768 | cuda | 0.285 | 0.049 | 5.79x | 511 GB/s | yes |
| add_rmsnorm | 4096x768 | triton | 0.285 | 0.048 | 5.90x | 520 GB/s | yes |
| layernorm | 4096x4096 | cuda | 0.175 | 0.122 | 1.43x | 549 GB/s | no |
| layernorm | 4096x4096 | triton | 0.175 | 0.122 | 1.43x | 550 GB/s | no |
| add_rmsnorm | 4096x4096 | cuda | 1.405 | 0.242 | 5.80x | 554 GB/s | yes |
| add_rmsnorm | 4096x4096 | triton | 1.405 | 0.242 | 5.81x | 555 GB/s | yes |
| layernorm | 16384x4096 | cuda | 0.701 | 0.475 | 1.48x | 565 GB/s | no |
| layernorm | 16384x4096 | triton | 0.701 | 0.474 | 1.48x | 567 GB/s | no |
| add_rmsnorm | 16384x4096 | cuda | 5.489 | 0.955 | 5.75x | 562 GB/s | yes |
| add_rmsnorm | 16384x4096 | triton | 5.489 | 0.953 | 5.76x | 564 GB/s | yes |
| layernorm | 8192x8192 | cuda | 0.713 | 0.475 | 1.50x | 565 GB/s | no |
| layernorm | 8192x8192 | triton | 0.713 | 0.477 | 1.49x | 563 GB/s | no |
| add_rmsnorm | 8192x8192 | cuda | 5.474 | 0.961 | 5.70x | 559 GB/s | yes |
| add_rmsnorm | 8192x8192 | triton | 5.474 | 0.963 | 5.68x | 557 GB/s | yes |
| layernorm | 32768x1024 | cuda | 0.299 | 0.241 | 1.24x | 558 GB/s | no |
| layernorm | 32768x1024 | triton | 0.299 | 0.240 | 1.25x | 559 GB/s | no |
| add_rmsnorm | 32768x1024 | cuda | 2.759 | 0.479 | 5.76x | 560 GB/s | yes |
| add_rmsnorm | 32768x1024 | triton | 2.759 | 0.479 | 5.77x | 561 GB/s | yes |
| attention | 4x16x1024x64 | cuda_softmax | 3.496 | 1.090 | 3.21x | 15.8 TFLOP/s | yes |
| attention | 4x16x1024x64 | triton_flash | 3.496 | 0.199 | 17.60x | 86.5 TFLOP/s | yes |
| attention | 4x16x1024x64 | torch_sdpa (ref) | 3.496 | 0.202 | 17.27x | 84.9 TFLOP/s |  |
| attention | 2x16x2048x64 | cuda_softmax | 6.887 | 2.089 | 3.30x | 16.4 TFLOP/s | yes |
| attention | 2x16x2048x64 | triton_flash | 6.887 | 0.382 | 18.02x | 89.9 TFLOP/s | yes |
| attention | 2x16x2048x64 | torch_sdpa (ref) | 6.887 | 0.386 | 17.85x | 89.1 TFLOP/s |  |
| attention | 2x16x2048x128 | cuda_softmax | 7.001 | 2.212 | 3.17x | 31.1 TFLOP/s | yes |
| attention | 2x16x2048x128 | triton_flash | 7.001 | 0.781 | 8.96x | 88.0 TFLOP/s | yes |
| attention | 2x16x2048x128 | torch_sdpa (ref) | 7.001 | 0.742 | 9.43x | 92.6 TFLOP/s |  |
| attention | 1x16x4096x64 | cuda_softmax | 13.566 | 4.119 | 3.29x | 16.7 TFLOP/s | yes |
| attention | 1x16x4096x64 | triton_flash | 13.566 | 0.751 | 18.06x | 91.5 TFLOP/s | yes |
| attention | 1x16x4096x64 | torch_sdpa (ref) | 13.566 | 0.758 | 17.89x | 90.6 TFLOP/s |  |
| attention | 1x16x4096x128 | cuda_softmax | 13.810 | 4.381 | 3.15x | 31.4 TFLOP/s | yes |
| attention | 1x16x4096x128 | triton_flash | 13.810 | 1.542 | 8.96x | 89.1 TFLOP/s | yes |
| attention | 1x16x4096x128 | torch_sdpa (ref) | 13.810 | 1.469 | 9.40x | 93.5 TFLOP/s |  |
| attention_causal | 4x16x1024x64 | cuda_softmax | 4.464 | 1.089 | 4.10x | 7.9 TFLOP/s | yes |
| attention_causal | 4x16x1024x64 | triton_flash | 4.464 | 0.135 | 33.15x | 63.8 TFLOP/s | yes |
| attention_causal | 4x16x1024x64 | torch_sdpa (ref) | 4.464 | 0.160 | 27.84x | 53.6 TFLOP/s |  |
| attention_causal | 2x16x2048x64 | cuda_softmax | 9.054 | 2.090 | 4.33x | 8.2 TFLOP/s | yes |
| attention_causal | 2x16x2048x64 | triton_flash | 9.054 | 0.248 | 36.51x | 69.3 TFLOP/s | yes |
| attention_causal | 2x16x2048x64 | torch_sdpa (ref) | 9.054 | 0.247 | 36.71x | 69.7 TFLOP/s |  |
| attention_causal | 2x16x2048x128 | cuda_softmax | 9.172 | 2.199 | 4.17x | 15.6 TFLOP/s | yes |
| attention_causal | 2x16x2048x128 | triton_flash | 9.172 | 0.467 | 19.64x | 73.6 TFLOP/s | yes |
| attention_causal | 2x16x2048x128 | torch_sdpa (ref) | 9.172 | 0.416 | 22.06x | 82.6 TFLOP/s |  |
| attention_causal | 1x16x4096x64 | cuda_softmax | 17.883 | 4.110 | 4.35x | 8.4 TFLOP/s | yes |
| attention_causal | 1x16x4096x64 | triton_flash | 17.883 | 0.477 | 37.51x | 72.1 TFLOP/s | yes |
| attention_causal | 1x16x4096x64 | torch_sdpa (ref) | 17.883 | 0.446 | 40.09x | 77.0 TFLOP/s |  |
| attention_causal | 1x16x4096x128 | cuda_softmax | 18.156 | 4.376 | 4.15x | 15.7 TFLOP/s | yes |
| attention_causal | 1x16x4096x128 | triton_flash | 18.156 | 0.880 | 20.63x | 78.1 TFLOP/s | yes |
| attention_causal | 1x16x4096x128 | torch_sdpa (ref) | 18.156 | 0.800 | 22.70x | 85.9 TFLOP/s |  |
