"""test.py - load the trained model, compress it (PTQ), then report accuracy and size."""
import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import mobilenetv2_cifar
from data import get_cifar10, MEAN, STD
from utils import evaluate, set_seed
from quantize import (fold_bn, quantize_model, calibrate,
                      fp32_stats, size_report, activation_report)


def get_calib_loader(num_images, seed):
    """A random subset of TRAIN images (no augmentation), used only to calibrate activation ranges."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.CIFAR10("./data", train=True, download=False, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_images].tolist()
    return DataLoader(Subset(dataset, indices), batch_size=256, shuffle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/mobilenetv2_cifar10.pth")
    parser.add_argument("--weight_quant_bits", type=int, default=8)
    parser.add_argument("--activation_quant_bits", type=int, default=8)
    parser.add_argument("--dw_bits", type=int, default=None,
                        help="weight bits for depthwise convs (default: same as weight_quant_bits)")
    parser.add_argument("--edge_wbits", type=int, default=8, help="weight bits of first conv and classifier")
    parser.add_argument("--edge_abits", type=int, default=8, help="activation bits at first conv and classifier")
    parser.add_argument("--act_pct", type=float, default=99.99, help="percentile used for activation range")
    parser.add_argument("--no_clip_search", action="store_true", help="plain max-based weight scales")
    parser.add_argument("--calib_samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="results/sweep.csv")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--name", default=None, help="wandb run name")
    parser.add_argument("--method", default="PTQ", help="label saved in the CSV: PTQ or QAT")
    parser.add_argument("--baseline_acc", type=float, default=None,
                        help="accuracy of the ORIGINAL fp32 model (pass 94.14 for QAT checkpoints)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = get_cifar10(batchsize=128, num_workers=0)

    # 1) load the trained fp32 model and measure the baseline
    model = mobilenetv2_cifar()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.to(device).eval()

    fp32 = fp32_stats(model)                       # original size, measured before any change
    baseline_acc = evaluate(model, test_loader, device)
    print(f"[fp32 baseline]       acc = {baseline_acc:.2f}%")

    # 2) fold BatchNorm into the convs (accuracy must stay the same)
    fold_bn(model)
    folded_acc = evaluate(model, test_loader, device)
    print(f"[after BN folding]    acc = {folded_acc:.2f}%   (should match the baseline)")

    ratios_path = args.ckpt + ".ratios"            # only exists for QAT checkpoints
    ratios = torch.load(ratios_path) if os.path.exists(ratios_path) else None
    if ratios is not None:
        print("using the clipping ratios saved by QAT:", ratios_path)

    # 3) quantize weights, then calibrate activation ranges
    quantize_model(model, weight_bits=args.weight_quant_bits, act_bits=args.activation_quant_bits,
                   dw_bits=args.dw_bits, edge_weight_bits=args.edge_wbits, edge_act_bits=args.edge_abits,
                   clip_search=not args.no_clip_search, act_percentile=args.act_pct, ratios=ratios)
    model.to(device)
    calibrate(model, get_calib_loader(args.calib_samples, args.seed), device)

    # 4) evaluate the compressed model and measure memory
    quant_acc = evaluate(model, test_loader, device)
    size = size_report(model, fp32)
    one_image = next(iter(test_loader))[0][:1]
    act = activation_report(model, one_image, device)

    print(f"[quantized W{args.weight_quant_bits}/A{args.activation_quant_bits}]  acc = {quant_acc:.2f}%")
    print(f"model size : {size['fp32_total_mb']:.3f} MB -> {size['q_total_mb']:.3f} MB "
          f"(compression {size['model_cr']:.2f}x)")
    print(f"weights    : {size['fp32_weight_mb']:.3f} MB -> {size['packed_weight_mb']:.3f} MB packed "
          f"(compression {size['weight_cr_incl_scales']:.2f}x with scales, "
          f"{size['weight_cr_codes_only']:.2f}x codes only)")
    print(f"overheads  : scales {size['scale_kb']:.1f} KB, biases {size['bias_kb']:.1f} KB, "
          f"activation scale/zero-point {size['act_meta_bytes']} B, unaccounted {size['unaccounted_bytes']} B")
    print(f"activations: {act['act_fp32_kb']:.1f} KB -> {act['act_q_kb']:.1f} KB for one image "
          f"(compression {act['act_cr']:.2f}x, largest tensor {act['act_peak_cr']:.2f}x)")

    # 5) save one row of results (used for the wandb chart)
    row = {
        "method": args.method,
        "weight_quant_bits": args.weight_quant_bits,
        "activation_quant_bits": args.activation_quant_bits,
        "dw_bits": args.dw_bits or args.weight_quant_bits,
        "edge_wbits": args.edge_wbits,
        "edge_abits": args.edge_abits,
        "baseline_acc": round(args.baseline_acc if args.baseline_acc is not None else baseline_acc, 2),
        "quantized_acc": round(quant_acc, 2),
        "compression_ratio": round(size["model_cr"], 3),
        "model_size_mb": round(size["q_total_mb"], 4),
        "weight_cr": round(size["weight_cr_incl_scales"], 3),
        "act_cr": round(act["act_cr"], 3),
    }
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    is_new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)

    if args.wandb:
        import wandb
        run_name = args.name or f"W{args.weight_quant_bits}A{args.activation_quant_bits}"
        wandb.init(project="cs6886-a2-compression", config=vars(args), name=args.name or run_name)
        wandb.log({key: row[key] for key in
                   ["quantized_acc", "compression_ratio", "model_size_mb", "weight_cr", "act_cr"]})
        wandb.finish()


if __name__ == "__main__":
    main()