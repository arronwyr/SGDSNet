import torch
from torch import nn
import torch.nn.functional as tnf
from torchvision import models
from ._blocks import PlainResidualBlock

class SmallContextNeck(nn.Module):
    def __init__(self, in_ch=64, out_dim=128, dropout=0.3):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), PlainResidualBlock(128))
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True), PlainResidualBlock(192))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(), nn.Linear(192, out_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.stage1(x)   # 128 x 64 x 64
        x = self.stage2(x)   # 192 x 32 x 32
        x = self.pool(x)     # 192
        x = self.proj(x)
        return x

class ClinicalEncoder(nn.Module):
    def __init__(self, txt_fn=16, emb_dim=32, out_dim=128, dropout=0.3):
        super().__init__()
        # 每一个临床变量有独立的 scalar -> embedding 映射
        self.weight = nn.Parameter(torch.randn(txt_fn, emb_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(txt_fn, emb_dim))
        # 每一个变量有独立 missing embedding
        self.missing_embedding = nn.Parameter(torch.randn(txt_fn, emb_dim) * 0.02)
        # 不进行平均池化，保留所有变量身份
        self.encoder = nn.Sequential(
            nn.Linear(txt_fn * emb_dim, out_dim * 2), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(out_dim * 2, out_dim), nn.ReLU(inplace=True))

    def forward(self, txt):
        """txt: B, F -> out: B, N"""
        missing = torch.isnan(txt)          # B,F
        # 这里只是计算占位，missing位置随后会被完全替换
        value = txt.nan_to_num(0.).unsqueeze(-1)  # B,F,1
        # B,F,D
        x = value * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        # missing位置直接用learnable missing embedding替换
        x = torch.where(missing.unsqueeze(-1), self.missing_embedding.unsqueeze(0), x)
        # B,F,D -> B,F*D
        x = x.flatten(1)
        # B,out_dim
        out = self.encoder(x)
        return out

class LargeClassificationNeck(nn.Module):
    def __init__(self, in_ch=64, out_dim=128, dropout=0.3):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), PlainResidualBlock(128))
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True), PlainResidualBlock(256))
        self.stage3 = nn.Sequential(
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True), PlainResidualBlock(256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 256),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, out_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.stage1(x)   # 128 x 64 x 64
        x = self.stage2(x)   # 256 x 32 x 32
        x = self.stage3(x)   # 256 x 16 x 16
        x = self.pool(x)     # 256
        x = self.proj(x)
        return x

class LargeMultimodalClassifier(nn.Module):
    def __init__(self, ch_num, cls_num, dropout, txt_fn=16, hidden_size=128, txt_emb_dim=32):
        super().__init__()
        if 0 < dropout <= 1:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = nn.Identity()
        # Global image feature
        self.global_encoder = LargeClassificationNeck(in_ch=ch_num, out_dim=hidden_size, dropout=dropout)
        self.global_norm = nn.LayerNorm(hidden_size)
        # Lesion-focused image feature
        self.lesion_proj = nn.Sequential(
            nn.Linear(ch_num, hidden_size), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(inplace=True))
        self.lesion_norm = nn.LayerNorm(hidden_size)
        # Clinical feature
        self.clinical_encoder = ClinicalEncoder(txt_fn=txt_fn, emb_dim=txt_emb_dim, out_dim=hidden_size, dropout=dropout)
        self.clinical_norm = nn.LayerNorm(hidden_size)
        # Final classifier
        self.classifier = nn.Sequential(nn.Linear(hidden_size*3, hidden_size), nn.ReLU(), self.dropout,
                                        nn.Linear(hidden_size, hidden_size//2), nn.ReLU(), self.dropout,
                                        nn.Linear(hidden_size//2, cls_num))

    def forward(self, f_large, a_large, txt, return_features=False):
        """
        Args
        f_large: B,C,H,W 未经空间注意力加权的Large特征图
        a_large: B,1,H,W Large SpatialHead预测的空间图
        txt: B,F 结构化临床数据，可以含NaN
        """
        # 1. Global image feature
        global_f = self.global_norm(self.global_encoder(f_large))
        # 2. Lesion-focused image feature
        lesion_f = tnf.adaptive_avg_pool2d(f_large*a_large, 1).flatten(1)
        lesion_f = self.lesion_norm(self.lesion_proj(lesion_f))
        # 3. Clinical feature
        clinical_f = self.clinical_norm(self.clinical_encoder(txt))
        # 4. Classification
        multimodal_f = torch.cat([global_f, lesion_f, clinical_f], dim=1)
        logits = self.classifier(multimodal_f)
        if return_features:
            return {"logits": logits,
                    "global_f": global_f, "lesion_f": lesion_f, "clinical_f": clinical_f}
        return logits
class SingleChannelResNet18Encoder(nn.Module):
    def __init__(self, pretrain=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrain else None
        backbone = models.resnet18(weights=weights)
        old_conv = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
            stride=old_conv.stride, padding=old_conv.padding,
            bias=old_conv.bias is not None)
        with torch.no_grad():
            if pretrain:
                backbone.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            else:
                nn.init.kaiming_normal_(
                    backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        backbone.fc = nn.Identity()
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)

class ChannelIndependentSmallClassifier(nn.Module):
    """Process T1/T2/T2FS with independent ResNet-18 encoders."""

    def __init__(self, global_ch=64, roi_feature=128, cls_num=4, dropout=0.3,
                 roi_num=1, use_clinical=False, txt_fn=16, pretrain=True):
        super().__init__()
        if roi_num < 1:
            raise ValueError("roi_num must be >= 1")
        self.roi_num = roi_num
        self.use_clinical = use_clinical
        self.t1_encoder = SingleChannelResNet18Encoder(pretrain=pretrain)
        self.t2_encoder = SingleChannelResNet18Encoder(pretrain=pretrain)
        self.t2fs_encoder = SingleChannelResNet18Encoder(pretrain=pretrain)
        self.roi_proj = nn.Sequential(
            nn.Linear(512 * 3, 512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, roi_feature), nn.ReLU(inplace=True))
        self.global_encoder = SmallContextNeck(
            in_ch=global_ch, out_dim=roi_feature, dropout=dropout)
        self.global_norm = nn.LayerNorm(roi_feature)
        self.roi_mean_norm = nn.LayerNorm(roi_feature)
        self.roi_max_norm = nn.LayerNorm(roi_feature)

        roi_summary_dim = roi_feature if roi_num == 1 else roi_feature * 2
        fusion_dim = roi_feature + roi_summary_dim
        if use_clinical:
            self.clinical_encoder = ClinicalEncoder(
                txt_fn=txt_fn, emb_dim=32, out_dim=roi_feature, dropout=dropout)
            self.clinical_norm = nn.LayerNorm(roi_feature)
            fusion_dim += roi_feature
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, roi_feature), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(roi_feature, cls_num))

    def forward(self, rois, f_global, txt=None):
        if rois.ndim != 5 or rois.shape[2] != 3:
            raise ValueError("rois must have shape [B, K, 3, H, W]")
        batch_size, roi_count, _, height, width = rois.shape
        if roi_count != self.roi_num:
            raise ValueError(
                f"expected {self.roi_num} ROIs, but received {roi_count}")
        flat = rois.reshape(batch_size * roi_count, 3, height, width)
        t1 = self.t1_encoder(flat[:, 0:1])
        t2 = self.t2_encoder(flat[:, 1:2])
        t2fs = self.t2fs_encoder(flat[:, 2:3])
        roi_f = self.roi_proj(torch.cat([t1, t2, t2fs], dim=1))
        roi_f = roi_f.reshape(batch_size, roi_count, -1)

        if roi_count == 1:
            roi_summary = self.roi_mean_norm(roi_f[:, 0])
        else:
            roi_mean = self.roi_mean_norm(roi_f.mean(dim=1))
            roi_max = self.roi_max_norm(roi_f.max(dim=1).values)
            roi_summary = torch.cat([roi_mean, roi_max], dim=1)

        global_f = self.global_norm(self.global_encoder(f_global))
        features = [global_f, roi_summary]
        if self.use_clinical:
            if txt is None:
                raise ValueError("txt is required when use_clinical=True")
            features.append(self.clinical_norm(self.clinical_encoder(txt)))
        return self.classifier(torch.cat(features, dim=1))
