"""Bronze Artifact Detection System

A video analysis system for detecting bronze head statues using YOLO-E.
Supports both text-based (zero-shot) and visual-based (one-shot) detection modes.
"""

__version__ = "0.1.0"

from bronze_detection.model_manager import ModelManager
from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.config import DetectionConfig, ProcessingMode, Backend

__all__ = [
    "ModelManager",
    "BronzeDetectionPipeline",
    "DetectionConfig",
    "ProcessingMode",
    "Backend"
]
