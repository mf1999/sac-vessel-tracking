"""RF-DETR detector (RF-DETR Large, submodule ``rf-detr``), for ``.pth`` weights."""

from __future__ import annotations

import sys
from functools import cached_property
from pathlib import Path

import cv2

from .base import Detector, register

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "rf-detr" / "src"))


def _trained_resolution(weights: Path) -> dict:
    """``resolution`` / ``positional_encoding_size`` from the checkpoint's
    model_config, when it has one and they differ from RF-DETR-Large's default."""
    import torch
    ck = torch.load(str(weights), map_location="cpu", weights_only=False)
    mc = ck.get("model_config") if isinstance(ck, dict) else None
    if mc is None:
        return {}
    mc = mc if isinstance(mc, dict) else vars(mc)
    if mc.get("resolution") in (None, 704):
        return {}
    return {"resolution": int(mc["resolution"]), "positional_encoding_size": int(mc["positional_encoding_size"])}


@register
class RfdetrDetector(Detector):
    name = "rfdetr"
    extensions = (".pth",)

    @cached_property
    def _model(self):
        from rfdetr import RFDETRLarge  # local import — heavy submodule
        # num_classes=1 + num_queries=300 match the fine-tuned checkpoint and silence
        # the mismatch/inference warnings RF-DETR prints when those args are omitted.
        # The detector of the paper has an input size of 896 pixels, not the default 704. The checkpoint
        # records it in its model_config.
        model = RFDETRLarge(pretrain_weights=str(self.weights_path), num_classes=1, num_queries=300,
                            **_trained_resolution(self.weights_path))
        model.optimize_for_inference()
        return model

    def detect(self, img_path: Path) -> list[tuple[float, float, float, float, float]]:
        """Run RF-DETR-Large on one frame; return single-class (vessel) boxes only."""
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = self._model.predict(rgb, threshold=self.conf_threshold, include_source_image=False)
        return [
            (float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(conf))
            for (x1, y1, x2, y2), conf in zip(det.xyxy, det.confidence)
        ]
