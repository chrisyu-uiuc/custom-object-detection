"""Data models for the bronze artifact detection system."""

from dataclasses import dataclass
from typing import List
from enum import Enum
import numpy as np
from numpy.typing import NDArray

from bronze_detection.errors import ConfigurationError


@dataclass
class BoundingBox:
    """Bounding box coordinates."""
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class Frame:
    """Video frame with metadata."""
    frame_id: str
    timestamp: float
    image_data: NDArray[np.uint8]
    width: int
    height: int


@dataclass
class Detection:
    """Object detection result."""
    bbox: BoundingBox
    confidence: float
    class_label: str
    similarity_score: float = 0.0


@dataclass
class Mask:
    """Instance segmentation mask."""
    mask_data: NDArray[np.bool_]
    bbox: BoundingBox


@dataclass
class DetectionResult:
    """Complete detection result for a frame."""
    frame_id: str
    timestamp: float
    detections: List[Detection]
    masks: List[Mask]
    processing_time: float


class ProcessingMode(Enum):
    """Video processing mode."""
    REALTIME = "realtime"
    BATCH = "batch"


class Backend(Enum):
    """Inference backend."""
    MPS = "mps"
    CPU = "cpu"


class DetectionMode(Enum):
    """Detection mode."""
    ZERO_SHOT = "zero_shot"
    ONE_SHOT = "one_shot"


@dataclass
class DetectionConfig:
    """Configuration for detection parameters."""
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    processing_mode: ProcessingMode = ProcessingMode.BATCH
    backend: Backend = Backend.CPU

    def __post_init__(self):
        """Validate configuration parameters."""
        self.validate()

    def validate(self) -> None:
        """
        Validate configuration parameters.
        
        Raises:
            ConfigurationError: If threshold values are outside valid range [0.0, 1.0]
        """
        if not (0.0 <= self.confidence_threshold <= 1.0):
            raise ConfigurationError(
                f"Confidence threshold must be between 0.0 and 1.0",
                parameter="confidence_threshold",
                value=self.confidence_threshold,
                valid_range="[0.0, 1.0]"
            )
        
        if not (0.0 <= self.nms_threshold <= 1.0):
            raise ConfigurationError(
                f"NMS threshold must be between 0.0 and 1.0",
                parameter="nms_threshold",
                value=self.nms_threshold,
                valid_range="[0.0, 1.0]"
            )
