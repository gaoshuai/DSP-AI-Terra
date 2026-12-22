"""Semantic segmentation engines."""

import base64
from io import BytesIO
from pathlib import Path

from core.engines.object_detection_engine import SingleImageEngine
from core.models.segmentation import SegmentationModel


class UNetEngine(SingleImageEngine):
    """Run a trained U-Net exported as a TorchScript module."""

    model_class = SegmentationModel
    model: SegmentationModel

    def _load_detector(self):
        import torch

        checkpoint = Path(self.model.metadata.source_uri)
        if not checkpoint.is_file():
            raise ValueError(f"U-Net TorchScript checkpoint not found: {checkpoint}")
        return torch.jit.load(str(checkpoint), map_location=self._device).eval()

    def _detect(self, image: bytes, threshold: float) -> dict:
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        size = self.model.input_size
        with self.model.decode_image(image) as decoded:
            width, height = decoded.size
            with decoded.resize((size, size), Image.Resampling.BILINEAR) as resized:
                tensor = pil_to_tensor(resized).to(self._device, dtype=torch.float32) / 255
        with torch.inference_mode():
            logits = self._detector(tensor.unsqueeze(0))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or (
                logits.shape[0] != 1 or not 1 <= logits.shape[1] <= 256
                or min(logits.shape[2:]) < 1
            ):
                raise RuntimeError("U-Net must return logits shaped [1, classes, height, width]")
            if logits.shape[1] == 1:
                mask = logits[0, 0].sigmoid() >= threshold
            else:
                mask = logits[0].argmax(dim=0)
            pixels = mask.to(dtype=torch.uint8, device="cpu").numpy()
        with Image.fromarray(pixels) as small_mask, BytesIO() as encoded:
            with small_mask.resize((width, height), Image.Resampling.NEAREST) as output:
                output.save(encoded, format="PNG")
            return {
                "width": width,
                "height": height,
                "mask_png_base64": base64.b64encode(encoded.getvalue()).decode("ascii"),
            }
