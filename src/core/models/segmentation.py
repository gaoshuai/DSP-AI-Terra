"""Image input for semantic segmentation."""

from core.models.base import BaseAIModel
from core.models.media import decode_and_verify_image_bytes
from core.types import ModelType, Modality


class SegmentationModel(BaseAIModel):
    model_type = ModelType.SEGMENTATION

    @property
    def input_modalities(self) -> list[Modality]:
        return [Modality.IMAGE]

    @property
    def output_modalities(self) -> list[Modality]:
        return [Modality.IMAGE]

    def validate_metadata(self) -> None:
        if self.metadata.model_type != self.model_type:
            raise ValueError("Segmentation metadata is required")
        size = self.input_size
        if type(size) is not int or not 1 <= size <= 2048:
            raise ValueError("U-Net input size must be an integer between 1 and 2048")

    @property
    def input_size(self) -> int:
        return self._metadata.extra_config.get("input_size", 256)

    def validate_inference_payload(self, payload: dict) -> dict:
        image = payload.get("image")
        threshold = payload.get("threshold", 0.5)
        if not isinstance(image, bytes) or not image:
            raise ValueError("Provide nonempty image bytes")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        return {"image": image, "threshold": threshold}

    async def prepare_engine_input(self, raw_payload: dict) -> dict:
        return self.validate_inference_payload(raw_payload)

    def decode_image(self, image: bytes):
        return decode_and_verify_image_bytes(image)
