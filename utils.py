import random
import numpy as np
import torch

def evaluate(model, testloader, device):
    """Template function: returns test accuracy (%)."""
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.cpu().max(1)
            total += float(targets.size(0))
            correct += float(predicted.eq(targets).sum().item())
    return 100 * correct / total

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate_with_loss(model, loader, device, amp=False):
    """Returns (accuracy %, mean cross-entropy loss). Used during training."""
    model.eval(); correct = total = 0; loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        loss_sum += torch.nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item(); total += y.numel()
    return 100.0 * correct / total, loss_sum / total