import argparse, json, time, os
import torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from model import mobilenetv2_cifar
from data import get_cifar10
from utils import set_seed, evaluate_with_loss

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()

    set_seed(a.seed)
    dev = torch.device("cuda")
    train_loader, test_loader = get_cifar10(a.batch_size, a.workers)
    model = mobilenetv2_cifar(dropout=a.dropout).to(dev).to(memory_format=torch.channels_last)

    decay = [q for q in model.parameters() if q.ndim > 1]      # conv/linear weights
    no_decay = [q for q in model.parameters() if q.ndim <= 1]  # BN + bias
    opt = torch.optim.SGD([{"params": decay, "weight_decay": a.wd},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=a.lr, momentum=0.9, nesterov=True)
    warm = 3
    sched = SequentialLR(opt, [LinearLR(opt, start_factor=0.1, total_iters=warm),
                               CosineAnnealingLR(opt, T_max=max(a.epochs - warm, 1))], milestones=[warm])
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    if a.wandb:
        import wandb; wandb.init(project="cs6886-a2", name="baseline", config=vars(a))

    hist = {k: [] for k in ["train_loss", "train_acc", "test_loss", "test_acc"]}
    os.makedirs("checkpoints", exist_ok=True); os.makedirs("results", exist_ok=True)

    for ep in range(a.epochs):
        model.train(); t0 = time.time(); loss_sum = correct = n = 0
        for x, y in train_loader:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x); loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            loss_sum += loss.item() * y.numel(); correct += (out.argmax(1) == y).sum().item(); n += y.numel()
        sched.step()
        te_acc, te_loss = evaluate_with_loss(model, test_loader, dev, amp=True)
        for k, v in zip(hist, [loss_sum / n, 100 * correct / n, te_loss, te_acc]):
            hist[k].append(v)
        print(f"ep {ep+1}/{a.epochs} train_loss {hist['train_loss'][-1]:.3f} train_acc {hist['train_acc'][-1]:.2f} "
              f"test_acc {te_acc:.2f} ({time.time()-t0:.0f}s)")
        if a.wandb: wandb.log({"epoch": ep + 1, **{k: v[-1] for k, v in hist.items()}})
        torch.save(model.state_dict(), "checkpoints/mobilenetv2_cifar10.pth")  # last epoch

    json.dump(hist, open("results/baseline_history.json", "w"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["test_loss"], label="test"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["test_acc"], label="test"); ax[1].set_title("Top-1 acc (%)"); ax[1].legend()
    plt.savefig("results/baseline_curves.png", dpi=150, bbox_inches="tight")
    print("Final test acc:", hist["test_acc"][-1])

if __name__ == "__main__":
    main()