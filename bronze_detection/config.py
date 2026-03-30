"""Configuration management for the bronze artifact detection system."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import torch

from bronze_detection.errors import ConfigurationError


class ProcessingMode(Enum):
    """Video processing mode."""
    REALTIME = "realtime"
    BATCH = "batch"


class Backend(Enum):
    """Inference backend."""
    MPS = "mps"
    CPU = "cpu"


@dataclass
class DetectionConfig:
    """Configuration for detection parameters."""
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    processing_mode: ProcessingMode = ProcessingMode.BATCH
    backend: Optional[Backend] = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.backend is None:
            self.backend = detect_backend()
        self.validate()

    def validate(self) -> None:
        """Validate configuration parameters.
        
        Raises:
            ConfigurationError: If any configuration parameter is invalid.
        """
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ConfigurationError(
                f"Confidence threshold must be between 0.0 and 1.0",
                parameter="confidence_threshold",
                value=self.confidence_threshold,
                valid_range="[0.0, 1.0]"
            )
        
        if not 0.0 <= self.nms_threshold <= 1.0:
            raise ConfigurationError(
                f"NMS threshold must be between 0.0 and 1.0",
                parameter="nms_threshold",
                value=self.nms_threshold,
                valid_range="[0.0, 1.0]"
            )


def detect_backend() -> Backend:
    """Detect available backend for inference.
    
    Returns:
        Backend.MPS if Apple Silicon MPS is available, otherwise Backend.CPU.
    """
    if torch.backends.mps.is_available():
        return Backend.MPS
    return Backend.CPU


def verify_mps_availability() -> bool:
    """Check if Apple Silicon MPS backend is available.
    
    Returns:
        True if MPS is available, False otherwise.
    """
    return torch.backends.mps.is_available()
