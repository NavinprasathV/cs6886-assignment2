from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

def get_cifar10(batchsize=128, num_workers=4, data_dir="./data"):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tr = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    te = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    return (DataLoader(tr, batchsize, shuffle=True, drop_last=True, **kw),
            DataLoader(te, 500, shuffle=False, **kw))