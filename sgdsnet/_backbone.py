import torch
from torch import nn
import torch.nn.functional as tnf
from ._unet import UNet

class ScaleFusion(nn.Module):

    def __init__(self, chs=(32, 64, 128), ch=64):
        super().__init__()

        def projection(ch_in, ch_out):
            return nn.Sequential(nn.Conv2d(ch_in, ch_out, 1, bias=False), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True))
        self.proj1 = projection(chs[0], ch)
        self.proj2 = projection(chs[1], ch)
        self.proj3 = projection(chs[2], ch)
        hidden = max(ch // 4, 16)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, hidden, 1), nn.ReLU(inplace=True))
        self.att = nn.ModuleList([nn.Conv2d(hidden, ch, 1) for _ in range(3)])

    def forward(self, e1, e2, d3):
        size = e2.shape[-2:]
        f1 = tnf.interpolate(e1, size=size, mode='area')
        f1 = self.proj1(f1)
        f2 = self.proj2(e2)
        f3 = self.proj3(d3)
        f3 = tnf.interpolate(f3, size=size, mode='bilinear', align_corners=False)
        features = torch.stack([f1, f2, f3], dim=1)
        u = f1 + f2 + f3
        z = self.fc(u)
        w = torch.stack([att(z) for att in self.att], dim=1)
        w = torch.softmax(w, dim=1)
        out = (features * w).sum(dim=1)
        return (out, w)

class SpatialHead(nn.Module):

    def __init__(self, in_features):
        super().__init__()
        mid = in_features // 2
        self.head = nn.Sequential(nn.Conv2d(in_features, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True), nn.Conv2d(mid, 1, 1))

    def forward(self, x):
        logits = self.head(x)
        attention = torch.sigmoid(logits)
        return (logits, attention)

class UNetExtractor(nn.Module):

    def __init__(self, ch_in=3, base_ch=32, pretrain=False):
        super().__init__()
        self.model = UNet(ch_in=ch_in, base_ch=base_ch)
        self.out_features = base_ch * 2
        self.small_fusion = ScaleFusion(chs=(base_ch, base_ch * 2, base_ch * 4), ch=self.out_features)
        self.large_fusion = ScaleFusion(chs=(base_ch, base_ch * 2, base_ch * 4), ch=self.out_features)
        self.small_spatial = SpatialHead(self.out_features)
        self.large_spatial = SpatialHead(self.out_features)

    def forward(self, x):
        e1, y = self.model.enc1(x)
        e2, y = self.model.enc2(y)
        e3, y = self.model.enc3(y)
        e4, y = self.model.enc4(y)
        y = self.model.bottleneck(y)
        y = self.model.dec4(y, e4)
        y = self.model.dec3(y, e3)
        f_small, w_small = self.small_fusion(e1, e2, y)
        f_large, w_large = self.large_fusion(e1, e2, y)
        logit_small, a_small = self.small_spatial(f_small)
        logit_large, a_large = self.large_spatial(f_large)
        return {'f_small': f_small, 'f_large': f_large, 'logit_small': logit_small, 'logit_large': logit_large, 'a_small': a_small, 'a_large': a_large, 'w_small': w_small, 'w_large': w_large}
