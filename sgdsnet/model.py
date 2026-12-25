"""The locked ten-class SGDSNet architecture, without training dependencies."""
import torch
from torch import nn
from ._network import DualSpecialistNetwork
from ._specialists import ClinicalEncoder


class SGDSNet(nn.Module):
    """Spatially Guided Dual-Specialist Network with clinical score fusion."""

    def __init__(self, dropout=0.2):
        super().__init__()
        focal_mask = torch.zeros(10, dtype=torch.bool)
        focal_mask[6:9] = True
        systemic_mask = torch.zeros(10, dtype=torch.bool)
        systemic_mask[:6] = True
        self.register_buffer("mk_im", focal_mask)
        self.register_buffer("mk_mm", systemic_mask)
        self.model = DualSpecialistNetwork(dropout=dropout)
        self.other_fusion_log_weights = nn.Parameter(torch.zeros(2))
        self.other_fusion_bias = nn.Parameter(torch.zeros(1))
        self.class_fusion_log_weights = nn.Parameter(torch.zeros(9, 2))
        self.class_fusion_bias = nn.Parameter(torch.zeros(9))
        self.clinical_fusion_encoder = ClinicalEncoder(
            txt_fn=16, emb_dim=16, out_dim=32, dropout=dropout)
        self.clinical_fusion_norm = nn.LayerNorm(32)
        self.clinical_fusion_head = nn.Sequential(
            nn.Linear(32, 32), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(32, 20))

    def clinical_fusion_weights(self, clinical):
        features = self.clinical_fusion_norm(self.clinical_fusion_encoder(clinical))
        delta = self.clinical_fusion_head(features).reshape(-1, 10, 2)
        base = torch.cat([
            self.class_fusion_log_weights,
            self.other_fusion_log_weights.unsqueeze(0)], dim=0)
        return torch.softmax(base.unsqueeze(0) + delta, dim=-1) * 2.0

    def forward(self, image, clinical, roi_source=None, return_details=False):
        """image: B×3×256×256; clinical: normalized B×16; ROI source: B×3×512×512."""
        if image.ndim != 4 or image.shape[1:] != (3, 256, 256):
            raise ValueError("image must have shape B x 3 x 256 x 256")
        if clinical.ndim != 2 or clinical.shape != (image.shape[0], 16):
            raise ValueError("clinical must have shape B x 16")
        if roi_source is None or roi_source.shape != (image.shape[0], 3, 512, 512):
            raise ValueError("roi_source must have shape B x 3 x 512 x 512")
        focal, systemic, focal_map, systemic_map = self.model(
            image, clinical, roi_source=roi_source)
        weights = self.clinical_fusion_weights(clinical)
        specific = torch.cat([systemic[:, :6], focal[:, :3]], dim=1)
        complementary = torch.cat([
            focal[:, -1:].expand(-1, 6),
            systemic[:, -1:].expand(-1, 3)], dim=1)
        logits = weights[:, :9, 0] * specific + weights[:, :9, 1] * complementary
        logits = logits + self.class_fusion_bias.unsqueeze(0)
        other = (weights[:, 9, 0] * focal[:, -1]
                 + weights[:, 9, 1] * systemic[:, -1]
                 + self.other_fusion_bias)
        logits = torch.cat([logits, other.unsqueeze(1)], dim=1)
        if return_details:
            return dict(logits=logits, focal_logits=focal, systemic_logits=systemic,
                        focal_attention=focal_map.sigmoid(),
                        systemic_attention=systemic_map.sigmoid())
        return logits
