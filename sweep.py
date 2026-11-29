"""sweep.py - for every setting: QAT fine-tune (unless epochs = 0), then test.py
(packs the weights, measures real size, appends to results/sweep.csv and logs to wandb).

Usage: python sweep.py
Delete results/sweep.csv first for a fresh sweep, otherwise rows are appended to old ones.
"""
import subprocess
import sys

BASELINE_ACC = 94.14   # fp32 accuracy of the original model (from test.py)

# (weight_bits, depthwise_bits, activation_bits, epochs, lr)   epochs = 0 means PTQ only
CONFIGS = [
    (8, 8, 8, 0, 0.0),
    (4, 4, 8, 0, 0.0),
    (3, 4, 8, 0, 0.0),
    (4, 4, 8, 10, 0.01),
    (4, 4, 4, 10, 0.01),
    (3, 4, 8, 10, 0.01),
    (3, 4, 6, 10, 0.01),
    (3, 4, 4, 10, 0.01),
    (3, 3, 4, 10, 0.01),
    (2, 4, 8, 20, 0.02),
    (2, 4, 4, 20, 0.02),
]

failed = []
for w, dw, a, epochs, lr in CONFIGS:
    method = "QAT" if epochs > 0 else "PTQ"
    ckpt = "checkpoints/mobilenetv2_cifar10.pth"
    if epochs > 0:
        ckpt = f"checkpoints/qat_w{w}_dw{dw}_a{a}.pth"
        train_cmd = [sys.executable, "qat.py", "--weight_quant_bits", str(w), "--dw_bits", str(dw),
                     "--activation_quant_bits", str(a), "--epochs", str(epochs), "--lr", str(lr)]
        print("\n>>>", " ".join(train_cmd))
        if subprocess.run(train_cmd).returncode != 0:
            failed.append((method, w, dw, a, "qat"))
            continue
    test_cmd = [sys.executable, "test.py", "--ckpt", ckpt, "--weight_quant_bits", str(w),
                "--dw_bits", str(dw), "--activation_quant_bits", str(a),
                "--method", method, "--baseline_acc", str(BASELINE_ACC),
                "--csv", "results/sweep.csv", "--wandb", "--name", f"{method}_W{w}dw{dw}A{a}"]
    print("\n>>>", " ".join(test_cmd))
    if subprocess.run(test_cmd).returncode != 0:
        failed.append((method, w, dw, a, "test"))

print("\nSweep finished. Failed runs:", failed if failed else "none")