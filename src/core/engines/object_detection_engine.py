"""Inference engines for object-detection models."""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from collections.abc import AsyncGenerator
import re
from typing import TYPE_CHECKING, Any

from core.engines.base import BaseInferenceEngine, EngineNotReadyError
from core.models.base import BaseAIModel
from core.models.media import BoundedDecodeExecutor
from core.models.object_detection import ObjectDetectionModel
from core.resources.base import ResourceExecutionContext
from core.resources.device import verify_visible_gpu_vram

if TYPE_CHECKING:
    from PIL.Image import Image


class DetectorBusyError(RuntimeError):
    """The single detector is already processing an image."""


class SingleImageEngine(BaseInferenceEngine):
    """Load a checkpoint and run one image prediction at a time."""

    model_class: type[BaseAIModel]

    def __init__(
        self,
        model: BaseAIModel,
        execution_context: ResourceExecutionContext,
        runtime_params: dict[str, Any],
    ) -> None:
        super().__init__(model, execution_context, runtime_params)
        if not isinstance(model, self.model_class):
            raise TypeError(f"{type(self).__name__} requires {self.model_class.__name__}")
        self._executor: BoundedDecodeExecutor | None = None
        self._detector: Any = None

    async def load(self) -> None:
        if self.is_ready:
            return
        if not self.execution_context.is_ready:
            raise EngineNotReadyError("Inference resources are unavailable")
        context = self.execution_context
        if context.provider_name == "ray_serve":
            self._device = "cuda:0" if context.requirement.gpu_count else "cpu"
            if context.requirement.gpu_count:
                verify_visible_gpu_vram(context.requirement.min_vram_gb, required_gpu_count=1)
        else:
            self._device = context.scheduling_options["device"]
        self._executor = BoundedDecodeExecutor(max_workers=1, max_queue=0)
        self._detector = await self._executor.run(self._load_detector)
        self._is_ready = True

    async def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        executor = self._executor
        if not self.is_ready or executor is None:
            raise EngineNotReadyError("Detector is unavailable")
        inputs = await self.model.prepare_engine_input(request)
        if not self.is_ready or self._executor is not executor:
            raise EngineNotReadyError("Detector stopped while preparing the request")
        if executor.running_workers:
            raise DetectorBusyError("Detector is busy. Retry shortly.")
        return await executor.run(self._detect, **inputs)

    async def infer_stream(self, request: dict[str, Any]) -> AsyncGenerator[dict[str, Any], None]:
        yield await self.infer(request)

    async def unload(self) -> None:
        self._is_ready = False
        if self._executor is not None:
            await asyncio.to_thread(self._executor.shutdown)
        self._executor = None
        self._detector = None

    async def health_check(self, timeout_seconds: float = 5.0) -> bool:
        return self.is_ready and self._detector is not None

    @abstractmethod
    def _load_detector(self):
        ...

    @abstractmethod
    def _detect(self, **inputs) -> dict[str, Any]:
        ...


class ObjectDetectionEngine(SingleImageEngine):
    model_class = ObjectDetectionModel
    model: ObjectDetectionModel

    def _detect(self, image: bytes | Image, confidence: float, labels: list[str] | None = None) -> dict[str, Any]:
        decoded = self.model.decode_image(image) if isinstance(image, bytes) else image
        with decoded:
            width, height = decoded.size
            detections = self._predict(decoded, confidence, labels)
        return {"width": width, "height": height, "detections": detections}

    def _require_labels(self, labels: list[str] | None) -> list[str]:
        if not labels:
            raise ValueError("Supply at least one label for this detector")
        return labels

    @abstractmethod
    def _predict(self, image: Image, confidence: float, labels: list[str] | None):
        ...


class YOLOEngine(ObjectDetectionEngine):
    def _load_detector(self):
        from ultralytics import YOLO

        detector = YOLO(self.model.metadata.source_uri)
        if detector.task != "detect":
            raise ValueError("MODEL_PATH must select an object detection checkpoint")
        return detector.to(self._device)

    def _predict(self, image: Image, confidence: float, labels: list[str] | None):
        result, = self._detector.predict(
            source=image, conf=confidence, device=self._device, verbose=False
        )
        boxes = result.boxes.cpu()
        return [
            {
                "class_id": int(class_id),
                "label": result.names[int(class_id)],
                "confidence": score,
                "bbox_xyxy": coordinates,
            }
            for class_id, score, coordinates in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
            )
        ]


class SAMEngine(ObjectDetectionEngine):
    def _load_detector(self):
        from ultralytics import SAM

        return SAM(self.model.metadata.source_uri).to(self._device)

    def _predict(self, image: Image, confidence: float, labels: list[str] | None):
        result, = self._detector.predict(
            source=image, conf=confidence, device=self._device, verbose=False, save=False
        )
        if result.masks is None or result.boxes is None:
            return []
        boxes = result.boxes.cpu()
        return [
            {"class_id": None, "label": None, "confidence": score,
             "bbox_xyxy": box, "polygon_xy": polygon.tolist()}
            for box, score, polygon in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), result.masks.xy
            )
        ]


class GroundingDINOEngine(ObjectDetectionEngine):
    def _load_detector(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        source = self.model.metadata.source_uri
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(source)
        return processor, model.to(self._device).eval()

    def _predict(self, image: Image, confidence: float, labels: list[str] | None):
        import torch

        processor, model = self._detector
        prompt = ". ".join(label.rstrip(".") for label in self._require_labels(labels)) + "."
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result, = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=confidence,
            text_threshold=confidence,
            target_sizes=[(image.height, image.width)],
        )
        text_labels = result.get("text_labels")
        if text_labels is None:
            text_labels = result["labels"]
        return [
            {
                "class_id": None,
                "label": label,
                "confidence": score.item(),
                "bbox_xyxy": box.tolist(),
            }
            for box, score, label in zip(result["boxes"], result["scores"], text_labels)
        ]


class WeVisOneEngine(ObjectDetectionEngine):
    def _load_detector(self):
        from wevisone_vl import WeVisOneVL

        return WeVisOneVL(
            self.model.metadata.source_uri, backend="transformers", device=self._device,
            dtype="float32" if self._device == "cpu" else "bfloat16",
        )

    def _predict(self, image: Image, confidence: float, labels: list[str] | None):
        result = self._detector.predict(image, task="detection", query=self._require_labels(labels))
        detections = []
        for label, body in re.findall(r"<ref>(.*?)</ref>\s*<box>(.*?)</box>", result.response, re.S):
            for group in body.split(","):
                values = re.findall(r"<([0-9]{1,4})>", group)
                if len(values) != 4:
                    continue
                x1, y1, x2, y2 = map(int, values)
                if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000:
                    detections.append({
                        "class_id": None,
                        "label": label.strip(),
                        "confidence": None,
                        "bbox_xyxy": [
                            x1 * image.width / 1000, y1 * image.height / 1000,
                            x2 * image.width / 1000, y2 * image.height / 1000,
                        ],
                    })
        return detections
