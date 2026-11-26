# coding=utf-8
"""
ResNeXt101-FPN visual backbone used for LiLT document classification (RVL-CDIP).

LiLT paper, Appendix B ("Fine-tuning for Document Classification"):
    "we leverage the image features explicitly in the fine-tuning stage, following LayoutLMv2.
     We pool the visual feature of the ResNeXt101-FPN backbone into a global feature,
     concatenate it with the [CLS] output feature, and feed them into the final classification layer."

The backbone definition below mirrors the one in LayoutLMv2 / layoutlmft
(detectron2 build_resnet_fpn_backbone, ResNeXt-101 32x8d, output feature "p2", 256 channels),
so the pretrained LayoutLMv2 visual weights (or a detectron2 COCO X101-FPN checkpoint) load directly.
"""
import logging

import torch
from torch import nn

import detectron2
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone.fpn import build_resnet_fpn_backbone  # not re-exported by detectron2.modeling.backbone

logger = logging.getLogger(__name__)

# Same detectron2 settings as LayoutLMv2's `detectron2_config_args` (only the backbone-related ones matter here).
LAYOUTLMV2_DETECTRON2_ARGS = {
    "MODEL.BACKBONE.NAME": "build_resnet_fpn_backbone",
    "MODEL.FPN.IN_FEATURES": ["res2", "res3", "res4", "res5"],
    "MODEL.RESNETS.DEPTH": 101,
    "MODEL.RESNETS.NUM_GROUPS": 32,
    "MODEL.RESNETS.WIDTH_PER_GROUP": 8,
    "MODEL.RESNETS.STRIDE_IN_1X1": False,
    "MODEL.RESNETS.OUT_FEATURES": ["res2", "res3", "res4", "res5"],
    "MODEL.PIXEL_MEAN": [103.53, 116.28, 123.675],  # BGR
    "MODEL.PIXEL_STD": [57.375, 57.12, 58.395],
}


def build_detectron2_cfg():
    cfg = get_cfg()
    for k, v in LAYOUTLMV2_DETECTRON2_ARGS.items():
        node = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            node = getattr(node, kk)
        setattr(node, keys[-1], v)
    return cfg


class VisualBackbone(nn.Module):
    """Input: uint8/float tensor (B, 3, H, W) in BGR order, 0-255. Output: (B, C) global visual feature."""

    def __init__(self, out_feature_key="p2"):
        super().__init__()
        self.cfg = build_detectron2_cfg()
        self.backbone = build_resnet_fpn_backbone(self.cfg, ShapeSpec(channels=len(self.cfg.MODEL.PIXEL_MEAN)))
        num_channels = len(self.cfg.MODEL.PIXEL_MEAN)
        self.register_buffer("pixel_mean", torch.Tensor(self.cfg.MODEL.PIXEL_MEAN).view(num_channels, 1, 1))
        self.register_buffer("pixel_std", torch.Tensor(self.cfg.MODEL.PIXEL_STD).view(num_channels, 1, 1))
        self.out_feature_key = out_feature_key
        self.out_channels = self.backbone.output_shape()[out_feature_key].channels  # 256
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images):
        if not torch.is_tensor(images):  # detectron2 ImageList
            images = images.tensor
        x = (images.float() - self.pixel_mean) / self.pixel_std
        feat = self.backbone(x)[self.out_feature_key]  # (B, 256, H/4, W/4)
        return self.pool(feat).flatten(1)  # (B, 256)

    def load_pretrained(self, path):
        """
        Load backbone weights from either
          * a .pt/.bin produced by tools/extract_visual_backbone.py (keys: backbone.*, pixel_mean, pixel_std), or
          * a detectron2 model-zoo .pkl/.pth (e.g. COCO mask_rcnn_X_101_32x8d_FPN_3x).
        """
        if path.endswith(".pkl") or "model_final" in path:
            from detectron2.checkpoint import DetectionCheckpointer

            wrapper = nn.Module()
            wrapper.backbone = self.backbone
            DetectionCheckpointer(wrapper).load(path)
            logger.info("Loaded detectron2 checkpoint for visual backbone from %s", path)
            return

        state = torch.load(path, map_location="cpu")
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        missing, unexpected = self.load_state_dict(state, strict=False)
        n_loaded = len([k for k in state if k.startswith("backbone.")])
        logger.info("Loaded %d visual backbone tensors from %s", n_loaded, path)
        bb_missing = [k for k in missing if k.startswith("backbone.")]
        if bb_missing:
            raise RuntimeError(
                f"{len(bb_missing)} backbone weights missing when loading {path}, e.g. {bb_missing[:5]}. "
                "Check the checkpoint / key prefix."
            )
        if unexpected:
            logger.warning("Unexpected keys in visual checkpoint (ignored): %s", unexpected[:10])
