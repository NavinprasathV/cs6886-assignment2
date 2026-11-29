"""qat.py - short quantization-aware fine-tuning.
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import mobilenetv2_cifar
from data import get_cifar10, MEAN, STD
from utils import evaluate, set_seed
from quantize import (fold_bn, replace_module, calibrate, ActQuant,
                      quantize_weights, to_fp16_scale, round_ste)


def fake_quant_weight(W, bits, ratio):
    """W: [out_channels, K]. Per-channel symmetric quantization; the rounding has an STE gradient."""
    qmax = 2 ** (bits - 1) - 1
    max_abs = W.abs().amax(dim=1, keepdim=True).detach().clamp_min(1e-8)
    scale = to_fp16_scale(max_abs * ratio / qmax)          # scale follows the current weights
    q = round_ste(W / scale).clamp(-qmax, qmax)
    return q * scale


class QATLayer(nn.Module):
    """Wraps a Conv2d/Linear: fake-quantizes its input activation and its weight in forward()."""
    def __init__(self, layer, weight_bits, act_bits):
        super().__init__()
        self.layer = layer                                 # original layer, weights stay trainable
        self.weight_bits = weight_bits
        self.act_quant = ActQuant(act_bits) if act_bits < 32 else nn.Identity()

        # pick the clipping ratio per channel ONCE (same clip search as PTQ), then keep it fixed
        W = layer.weight.detach().reshape(layer.weight.shape[0], -1)
        qmax = 2 ** (weight_bits - 1) - 1
        _, scale = quantize_weights(W, weight_bits, clip_search=True)
        max_abs = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("ratio", scale.view(-1, 1) * qmax / max_abs)

    def forward(self, x):
        x = self.act_quant(x)
        W = self.layer.weight
        Wq = fake_quant_weight(W.reshape(W.shape[0], -1), self.weight_bits, self.ratio).view(W.shape)
        if isinstance(self.layer, nn.Conv2d):
            c = self.layer
            return F.conv2d(x, Wq, c.bias, c.stride, c.padding, c.dilation, c.groups)
        return F.linear(x, Wq, self.layer.bias)


def wrap_layers(model, weight_bits, act_bits, dw_bits, edge_wbits, edge_abits):
    """Same bit-width rule as quantize_model(): edge layers, depthwise layers, everything else."""
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first_name, last_name = layers[0][0], layers[-1][0]
    for name, layer in layers:
        is_edge = name in (first_name, last_name)
        is_depthwise = isinstance(layer, nn.Conv2d) and layer.groups > 1 and layer.groups == layer.in_channels
        if is_edge:
            w_bits, a_bits = edge_wbits, edge_abits
        else:
            w_bits = dw_bits if (is_depthwise and dw_bits) else weight_bits
            a_bits = act_bits
        replace_module(model, name, QATLayer(layer, w_bits, a_bits))


@torch.no_grad()
def save_in_original_format(trained, path):
    """
    Write the fine-tuned (BN-folded) weights back into the normal MobileNet-v2 layout.
    Each BatchNorm is set to 'do nothing except add the bias', so fold_bn() in test.py
    gives back exactly these weights and biases.
    """
    export = mobilenetv2_cifar()
    for name, seq in export.named_modules():
        if not isinstance(seq, nn.Sequential):
            continue
        keys = list(seq._modules.keys())
        for i in range(len(keys) - 1):
            conv, bn = seq._modules[keys[i]], seq._modules[keys[i + 1]]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                full_name = f"{name}.{keys[i]}" if name else keys[i]
                src = trained.get_submodule(full_name).layer
                conv.weight.copy_(src.weight)
                bn.weight.fill_(1.0)
                bn.bias.copy_(src.bias)
                bn.running_mean.zero_()
                bn.running_var.fill_(1.0 - bn.eps)
    for name, module in export.named_modules():
        if isinstance(module, nn.Linear):
            src = trained.get_submodule(name).layer
            module.weight.copy_(src.weight)
            module.bias.copy_(src.bias)
    torch.save(export.state_dict(), path)


def get_calib_loader(num_images, seed):
    """Random TRAIN images without augmentation, used only to calibrate activation ranges."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.CIFAR10("./data", train=True, download=False, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_images].tolist()
    return DataLoader(Subset(dataset, indices), batch_size=256, shuffle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/mobilenetv2_cifar10.pth")
    parser.add_argument("--weight_quant_bits", type=int, default=3)
    parser.add_argument("--activation_quant_bits", type=int, default=8)
    parser.add_argument("--dw_bits", type=int, default=None)
    parser.add_argument("--edge_wbits", type=int, default=8)
    parser.add_argument("--edge_abits", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--calib_samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda")
    train_loader, test_loader = get_cifar10(batchsize=128, num_workers=4)

    # 1) load baseline, fold BatchNorm, wrap every conv/linear with fake quantization
    model = mobilenetv2_cifar()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.to(dev).eval()
    fold_bn(model)
    wrap_layers(model, args.weight_quant_bits, args.activation_quant_bits,
                args.dw_bits, args.edge_wbits, args.edge_abits)
    model.to(dev)                                           # new buffers must be on the GPU too

    # 2) calibrate activation ranges once, then check where we start
    calibrate(model, get_calib_loader(args.calib_samples, args.seed), dev)
    print(f"before fine-tuning: acc = {evaluate(model, test_loader, dev):.2f}%  (should be close to the PTQ result)")

    # 3) fine-tune with the quantizer in the loop
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        acc = evaluate(model, test_loader, dev)
        print(f"epoch {epoch + 1}/{args.epochs}  last batch loss {loss.item():.3f}  test acc (fake-quant) {acc:.2f}%")

    # 4) save in the normal format, so test.py can pack it and measure the real size
    dw = args.dw_bits or args.weight_quant_bits
    out = args.out or f"checkpoints/qat_w{args.weight_quant_bits}_dw{dw}_a{args.activation_quant_bits}.pth"
    save_in_original_format(model, out)
    ratios = {name: m.ratio.cpu() for name, m in model.named_modules() if isinstance(m, QATLayer)}
    torch.save(ratios, out + ".ratios")
    print("saved:", out)
    dw_flag = f" --dw_bits {args.dw_bits}" if args.dw_bits else ""
    print(f"now run: python test.py --ckpt {out} --weight_quant_bits {args.weight_quant_bits} "
          f"--activation_quant_bits {args.activation_quant_bits}{dw_flag} --method QAT --csv results\\scratch.csv")


if __name__ == "__main__":
    main()