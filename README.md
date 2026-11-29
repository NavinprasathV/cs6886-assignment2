# CS6886W Assignment 2: MobileNet-v2 on CIFAR-10 with own weight and activation compression

This repository trains MobileNet-v2 on CIFAR-10 and then compresses its weights and activations with code written from scratch in PyTorch. No compression API or library is used (no torch.quantization, no pruning utilities). Compression is measured on the in-memory size of the model, not on the file size.

## Environment

- Python 3.12, Windows, NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), CUDA 12.8 build of PyTorch
- torch 2.11.0+cu128, torchvision 0.26.0+cu128
- numpy 2.5.5, matplotlib 3.11.2, tqdm 4.70.1
- wandb 0.22.3, pydantic 2.10.6, pydantic-core 2.27.2 (older builds, because Windows Smart App Control blocked the newest ones on the development laptop)
- The complete list of installed packages is in requirements.txt

Setup commands:

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 `
    --index-url https://download.pytorch.org/whl/cu128
pip install numpy==2.5.5 matplotlib==3.11.2 tqdm==4.70.1 `
    wandb==0.22.3 pydantic==2.10.6 pydantic-core==2.27.2
wandb login
```

## Seed

Seed 42 is used everywhere (the --seed option, default 42). It seeds Python, NumPy and PyTorch (utils.set_seed) and the random subset of training images used for calibration. GPU training is not bit-exact (cuDNN kernels, bf16 autocast), so a rerun can differ by about 0.2 to 0.4 accuracy points. CIFAR-10 is downloaded automatically into ./data on the first run.

## Files

- model.py: MobileNet-v2 (torchvision) adapted to 32x32 images
- data.py: CIFAR-10 loaders and transforms
- train.py: Baseline training
- quantize.py: Own compression code: BN folding, weight quantization, bit packing, activation quantizer, size accounting
- qat.py: Quantization-aware fine-tuning
- test.py: Compress a checkpoint, evaluate it, measure size, write results to CSV and wandb
- sweep.py: Runs all 11 settings of the results table
- utils.py: Seed and evaluation helpers
- results/: Baseline curves and history, sweep.csv, sweep_log.txt, parallel_coordinates.png

## How to reproduce

Check the bit packing code:

```
python quantize.py
```

1. Train the baseline (about 27 minutes on the RTX 5060):

```
python train.py --epochs 100 --wandb
```

2. Post-training quantization (PTQ), example with 8-bit weights and activations:

```
python test.py --weight_quant_bits 8 --activation_quant_bits 8 `
    --csv results/scratch.csv
```

3. Quantization-aware training (QAT) and its evaluation, example with 3-bit weights, 4-bit depthwise weights, 6-bit activations:

```
python qat.py --weight_quant_bits 3 --dw_bits 4 `
    --activation_quant_bits 6 --epochs 10 --lr 0.01
python test.py --ckpt checkpoints/qat_w3_dw4_a6.pth `
    --weight_quant_bits 3 --dw_bits 4 --activation_quant_bits 6 `
    --method QAT --baseline_acc 94.14 --csv results/scratch.csv
```

4. All 11 settings of the results table (about 1.5 hours, logs to the wandb project cs6886-a2-compression):

```
del results\sweep.csv
python sweep.py
```

## Method

- BN folding: every Conv + BatchNorm pair is merged into one convolution, so the BatchNorm tensors no longer take memory.
- Weights: symmetric quantization with one scale per output channel and a per-channel clipping search. The integer codes are bit-packed into a uint8 tensor, so a 3-bit weight really uses 3 bits. Scales and biases are stored in fp16.
- Activations: the input of every convolution and linear layer is quantized (one scale and zero-point per tensor, range taken from the 99.99th percentile over 2048 training images).
- Layers: all 52 convolutions and the classifier are compressed. The first convolution and the classifier keep 8 bits. Depthwise convolutions can use their own bit-width (--dw_bits).
- QAT: the folded model is fine-tuned for 10 epochs (20 for 2-bit weights) with the quantizer in the forward pass and a straight-through estimator for the rounding. The clipping ratios found by QAT are saved next to the checkpoint (.ratios file) and reused by test.py.

## How size is measured

- Model compression ratio = fp32 size of all parameters and buffers (8.663 MB, BatchNorm statistics included) divided by the bytes of all tensors held by the compressed model (packed codes, fp16 scales, fp16 biases, activation scale and zero-point).
- Weight compression ratio = fp32 size of the convolution and linear weights (8.402 MB) divided by (packed codes + per-channel scales).
- Activation compression ratio: measured on one image. It adds up the input tensor of every convolution and linear layer (53 tensors), as fp32 and as quantized, plus 8 bytes of scale and zero-point per quantized tensor.
- Storage overheads that are included: per-channel scales 33.3 KB, fp16 biases 33.3 KB, activation scale and zero-point 424 bytes. Every run prints 'unaccounted 0 B', which means every stored byte is classified.

## Results

Baseline (no compression): 94.13% top-1 on the CIFAR-10 test set at the end of training (bf16 evaluation) and 94.14% in fp32 evaluation by test.py. Model size 8.663 MB.

| Method | Weight / depthwise / act bits | Top-1 (%) | Model CR | Weight CR | Act CR | Size (MB) |
|---|---|---|---|---|---|---|
| PTQ | 8 / 8 / 8 | 94.17 | 4.00x | 3.94x | 4.00x | 2.166 |
| PTQ | 4 / 4 / 8 | 93.12 | 7.72x | 7.71x | 4.00x | 1.122 |
| PTQ | 3 / 4 / 8 | 88.14 | 9.97x | 10.05x | 4.00x | 0.869 |
| QAT | 4 / 4 / 8 | 94.01 | 7.72x | 7.71x | 4.00x | 1.122 |
| QAT | 4 / 4 / 4 | 93.32 | 7.72x | 7.71x | 7.97x | 1.122 |
| QAT | 3 / 4 / 8 | 93.97 | 9.97x | 10.05x | 4.00x | 0.869 |
| QAT | 3 / 4 / 6 | 93.95 | 9.97x | 10.05x | 5.33x | 0.869 |
| QAT | 3 / 4 / 4 | 92.62 | 9.97x | 10.05x | 7.97x | 0.869 |
| QAT | 3 / 3 / 4 | 93.05 | 10.06x | 10.14x | 7.97x | 0.861 |
| QAT | 2 / 4 / 8 | 92.32 | 14.07x | 14.42x | 4.00x | 0.616 |
| QAT | 2 / 4 / 4 | 90.06 | 14.07x | 14.42x | 7.97x | 0.616 |

CR = compression ratio. Raw numbers are in results/sweep.csv. The wandb parallel coordinates chart is saved as results/parallel_coordinates.png.

## Notes and limitations

- Weights are really stored packed. Activations use simulated quantization in PyTorch, so the activation ratio is the storage they would need if held as integers. One layer's weights are unpacked to fp32 temporarily while it runs.
- There is no separate validation split. The bit-widths were chosen by looking at test accuracy, so the numbers are slightly optimistic. QAT numbers are from the last epoch, not the best epoch.
- For QAT checkpoints, the line '[fp32 baseline]' printed by test.py is the fine-tuned model without quantization, not the original baseline.
- The same QAT setting varied by about 0.4 accuracy points between runs.
