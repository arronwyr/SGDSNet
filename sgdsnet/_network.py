import torch
from torch import nn
import torch.nn.functional as tnf
from ._backbone import UNetExtractor
from ._specialists import ChannelIndependentSmallClassifier, LargeMultimodalClassifier

def select_roi_map(a_small, a_large, threshold_small):
    """a_small, a_large: B, 1, H, W"""
    B = a_small.shape[0]
    roi_maps = []
    for b in range(B):
        sm = a_small[b:b+1]
        lg = a_large[b:b+1]
        conf_s = sm.max()
        if conf_s >= threshold_small:
            roi_map = sm
        else:
            roi_map = lg
        roi_maps.append(roi_map)
    return torch.cat(roi_maps, dim=0)

def find_small_lesion(x, small_map, num_rois=3, crop_size=(96, 96), out_size=None,
                      map_threshold=1e-6, nms_radius_img=24, fallback_y=(0.30, 0.50, 0.70), return_centers=False):
    """
    Args:
        x: B, C, H, W
        small_map: B, 1, h, w
        num_rois: 每张图截取的 ROI 数量，默认 3
        crop_size: 在原始 x 上真正截取的区域大小
        out_size: ROI resize 后的大小。 如果为 None，则默认 resize 回原图 H, W。因此最终输出为： B, 3, C, H, W
        map_threshold: 如果 small_map 最大值 <= 此阈值，则认为没有可靠小病灶，使用中轴线 fallback。
        nms_radius_img: 每找到一个峰值后，在 small_map 上抑制周围区域，避免三个 ROI 全部落在几乎同一个位置。
        fallback_y: 无有效 small_map 时，在图像纵向中轴线上选三个位置。
        return_centers: 是否同时返回每个 ROI 的中心坐标。
    Returns:
        rois: B, num_rois, C, out_H, out_W
        centers (optional): B, num_rois, 2 每个中心为 (y, x)，坐标对应原始 x
    """
    assert x.ndim == 4, "x should have shape [B, C, H, W]"
    assert small_map.ndim == 4 and small_map.shape[1]==1, "small_map should have shape [B, 1, h, w]"
    B, C, H, W = x.shape
    _, _, h, w = small_map.shape
    nms_radius_y = max(1, int(round(nms_radius_img * h / H)))
    nms_radius_x = max(1, int(round(nms_radius_img * w / W)))
    crop_h, crop_w = crop_size
    assert crop_h <= H and crop_w <= W, f"crop_size {crop_size} cannot be larger than image {(H, W)}"
    if out_size is None:
        out_size = (H, W)
    # 默认的中轴线 fallback 位置
    fallback_centers = [(int(round(H * fy)), W // 2) for fy in fallback_y[:num_rois]]
    all_rois = []
    all_centers = []
    for b in range(B):
        # peak selection 不需要梯度
        score = small_map[b, 0].detach().clone()
        centers = []
        # 1. 没有小病灶 → 固定中轴线截取
        if score.max().item() <= map_threshold:
            centers = fallback_centers.copy()
        # 2. 有小病灶 → 根据 heatmap 找多个峰值
        else:
            work = score.clone()
            for _ in range(num_rois):
                max_value = work.max()
                if max_value.item() <= map_threshold:
                    break
                flat_index = int(work.argmax().item())
                py = flat_index // w
                px = flat_index % w
                # small_map 坐标映射回原始图像坐标
                cy = int(round((py + 0.5) * H / h - 0.5))
                cx = int(round((px + 0.5) * W / w - 0.5))
                cy = max(0, min(H - 1, cy))
                cx = max(0, min(W - 1, cx))
                centers.append((cy, cx))
                # NMS：抑制该峰值附近区域
                y1 = max(0, py - nms_radius_y)
                y2 = min(h, py + nms_radius_y + 1)
                x1 = max(0, px - nms_radius_x)
                x2 = min(w, px + nms_radius_x + 1)
                work[y1:y2, x1:x2] = 0
            # 如果有效峰值不足 3 个，用中轴线固定位置补足
            if len(centers) < num_rois:
                for c in fallback_centers:
                    if len(centers) >= num_rois:
                        break
                    centers.append(c)
        # 3. 根据 centers 从原始三通道 MRI 截 ROI
        sample_rois = []
        for cy, cx in centers[:num_rois]:
            top = cy - crop_h // 2
            left = cx - crop_w // 2
            # 保证 ROI 不越界
            top = max(0, min(top, H - crop_h))
            left = max(0, min(left, W - crop_w))
            roi = x[b:b+1, :, top:top+crop_h, left:left+crop_w]
            # 放大到统一尺寸
            roi = tnf.interpolate(roi, size=out_size, mode="bilinear", align_corners=False)
            sample_rois.append(roi.squeeze(0))
        sample_rois = torch.stack(sample_rois, dim=0)  # K, C, out_H, out_W
        all_rois.append(sample_rois)
        all_centers.append(centers[:num_rois])
    rois = torch.stack(all_rois, dim=0)  # B, K, C, out_H, out_W
    if return_centers:
        centers = torch.tensor( all_centers, device=x.device, dtype=torch.long)
        return rois, centers
    return rois

class DualSpecialistNetwork(nn.Module):

    def __init__(self, dropout=0.2):
        super().__init__()
        self.roi_num = 1
        self.backbone = UNetExtractor(ch_in=3, base_ch=32, pretrain=False)
        self.backbone_features = self.backbone.out_features
        self.img_classifier = ChannelIndependentSmallClassifier(global_ch=self.backbone_features, cls_num=4, dropout=dropout, roi_num=1, use_clinical=False, pretrain=False)
        self.mm_classifier = LargeMultimodalClassifier(self.backbone_features, cls_num=7, dropout=dropout, txt_fn=16)

    def forward(self, x, txt, roi_map=None, roi_source=None):
        backbone_out = self.backbone(x)
        roi_source = x if roi_source is None else roi_source
        scale_h = roi_source.shape[-2] / x.shape[-2]
        scale_w = roi_source.shape[-1] / x.shape[-1]
        crop_size = (min(roi_source.shape[-2], max(1, int(round(96 * scale_h)))), min(roi_source.shape[-1], max(1, int(round(96 * scale_w)))))
        nms_radius = max(1, int(round(24 * (scale_h + scale_w) / 2)))
        if roi_map is not None:
            small_x = find_small_lesion(roi_source, roi_map, num_rois=self.roi_num, crop_size=crop_size, out_size=x.shape[-2:], nms_radius_img=nms_radius)
        else:
            roi_map = select_roi_map(backbone_out['a_small'], backbone_out['a_large'], threshold_small=0.2)
            small_x = find_small_lesion(roi_source, roi_map, num_rois=self.roi_num, crop_size=crop_size, out_size=x.shape[-2:], map_threshold=0.2, nms_radius_img=nms_radius)
        img_pred = self.img_classifier(small_x, backbone_out['f_small'], txt)
        mm_pred = self.mm_classifier(backbone_out['f_large'], backbone_out['a_large'], txt)
        return (img_pred, mm_pred, backbone_out['logit_small'], backbone_out['logit_large'])
