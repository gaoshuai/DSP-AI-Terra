"""Shared model metadata, inputs, and image decoding for object detectors."""

from typing import Any

from core.models.base import BaseAIModel
from core.models.media import decode_and_verify_image_bytes, load_and_verify_image
from core.types import Modality, ModelType


class ObjectDetectionModel(BaseAIModel):
    model_type = ModelType.OBJECT_DETECTION

    @property
    def input_modalities(self) -> list[Modality]:
        return [Modality.IMAGE]

    @property
    def output_modalities(self) -> list[Modality]:
        return [Modality.TEXT]

    def validate_metadata(self) -> None:
        if self.metadata.model_type != self.model_type:
            raise ValueError("ObjectDetectionModel requires object-detection metadata")

    def validate_inference_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        image = payload.get("image")
        image_url = payload.get("image_url")
        if image_url is not None:
            if image is not None or not isinstance(image_url, str) or not image_url.startswith(
                ("http://", "https://")
            ):
                raise ValueError("Provide one HTTP(S) image_url")
            if not self._metadata.extra_config.get("allow_http_urls", False):
                raise ValueError("HTTP image URLs are disabled")
            image = image_url
        elif not isinstance(image, bytes) or not image:
            raise ValueError("Provide nonempty image bytes or an image_url")
        confidence = payload.get("confidence", 0.25)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Confidence must be a number between 0 and 1")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        labels = payload.get("labels")
        if labels is not None:
            if not isinstance(labels, list) or not 1 <= len(labels) <= 32 or any(
                not isinstance(label, str) or not 1 <= len(label.strip()) <= 100
                for label in labels
            ):
                raise ValueError("Provide 1 to 32 nonempty labels of up to 100 characters each")
            labels = [label.strip() for label in labels]
        return {"image": image, "confidence": float(confidence), "labels": labels}

    async def prepare_engine_input(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        inputs = self.validate_inference_payload(raw_payload)
        if isinstance(inputs["image"], str):
            inputs["image"] = await load_and_verify_image(inputs["image"], allow_http_urls=True)
        return inputs

    def decode_image(self, image: bytes):
        return decode_and_verify_image_bytes(image)
