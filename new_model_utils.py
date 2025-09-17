
import torch
import torch.nn as nn

class SeparableConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class SmallNumberNet(nn.Module):
    def __init__(self, num_classes_per_pos=11, positions=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.blocks = nn.Sequential(
            SeparableConvBlock(16, 24, stride=1),
            SeparableConvBlock(24, 32, stride=2),
            SeparableConvBlock(32, 32, stride=1),
            SeparableConvBlock(32, 48, stride=2),
            SeparableConvBlock(48, 64, stride=2),
            SeparableConvBlock(64, 96, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        feat = 96
        hidden = 128
        self.fc_shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, hidden),
            nn.ReLU(inplace=True)
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, num_classes_per_pos) for _ in range(positions)])

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = self.fc_shared(x)
        outs = [head(x) for head in self.heads]
        return torch.stack(outs, dim=1)
