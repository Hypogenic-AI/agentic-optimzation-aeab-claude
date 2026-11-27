"""CifarNet (adapted from KellerJordan/cifar10-airbench, airbench94_muon.py).

Changes vs. airbench: parameters kept in fp32 (bf16 autocast used during training),
standard head init without the 1/width output scaling, so that every optimizer family
(SGD / AdamW / Lion / Muon) sees the same, conventional parameterization.
"""
import torch
from torch import nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class BatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.6, eps=1e-12):
        super().__init__(num_features, eps=eps, momentum=1 - momentum)
        self.weight.requires_grad = False


class Conv(nn.Conv2d):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        w = self.weight.data
        torch.nn.init.dirac_(w[: w.size(1)])


class ConvGroup(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = Conv(cin, cout)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = BatchNorm(cout)
        self.conv2 = Conv(cout, cout)
        self.norm2 = BatchNorm(cout)
        self.activ = nn.GELU()

    def forward(self, x):
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))


class CifarNet(nn.Module):
    def __init__(self, widths=(64, 256, 256), num_classes=10):
        super().__init__()
        ww = 2 * 3 * 2 ** 2
        self.whiten = nn.Conv2d(3, ww, 2, padding=0, bias=True)
        self.whiten.weight.requires_grad = False
        self.layers = nn.Sequential(
            nn.GELU(),
            ConvGroup(ww, widths[0]),
            ConvGroup(widths[0], widths[1]),
            ConvGroup(widths[1], widths[2]),
            nn.MaxPool2d(3),
        )
        self.head = nn.Linear(widths[2], num_classes, bias=False)

    @torch.no_grad()
    def init_whiten(self, train_images, eps=5e-4):
        c, (h, w) = train_images.shape[1], self.whiten.weight.shape[2:]
        patches = train_images.unfold(2, h, 1).unfold(3, w, 1).transpose(1, 3).reshape(-1, c, h, w).float()
        pf = patches.view(len(patches), -1)
        cov = (pf.T @ pf) / len(pf)
        evals, evecs = torch.linalg.eigh(cov, UPLO="U")
        evs = evecs.T.reshape(-1, c, h, w) / torch.sqrt(evals.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.data[:] = torch.cat((evs, -evs))

    def forward(self, x):
        x = self.whiten(x)
        x = self.layers(x)
        return self.head(x.view(len(x), -1))


def normalize_uint8_hwc(images_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 (N,32,32,3) RGB -> normalized float (N,3,32,32)."""
    x = images_uint8.float().div(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


@torch.no_grad()
def tta_logits(model, x_norm, bs=2000):
    """Deterministic flip-TTA logits (fp32) for normalized NCHW inputs."""
    model.eval()
    outs = []
    for xb in x_norm.split(bs):
        outs.append(0.5 * (model(xb).float() + model(xb.flip(-1)).float()))
    return torch.cat(outs)
