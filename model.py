from torchvision.models import mobilenet_v2

def mobilenetv2_cifar(num_classes=10, width_mult=1.0, dropout=0.2):
    m = mobilenet_v2(weights=None, num_classes=num_classes,
                     width_mult=width_mult, dropout=dropout)
    m.features[0][0].stride = (1, 1)           # stem conv: stride 2 -> 1
    m.features[2].conv[1][0].stride = (1, 1)   # first stride-2 depthwise conv -> 1
    return m

if __name__ == "__main__":
    import torch
    m = mobilenetv2_cifar()
    print(m.features(torch.randn(2, 3, 32, 32)).shape)  # expect [2, 1280, 4, 4]
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")