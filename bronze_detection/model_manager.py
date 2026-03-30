"""Model management for YOLO-E detection."""

import logging
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

from bronze_detection.config import Backend, verify_mps_availability
from bronze_detection.errors import ModelLoadError, ModelNotFoundError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelManager:
    """Manages YOLO-E model loading and backend configuration."""

    def __init__(self):
        """Initialize the ModelManager."""
        self.model: Optional[YOLO] = None
        self.backend: Optional[Backend] = None
        self.device: Optional[str] = None

    def load_model(self, model_path: str) -> YOLO:
        """Load YOLO-E model from the specified path.
        
        Args:
            model_path: Path to the YOLO-E model weights file.
            
        Returns:
            Loaded YOLO model instance.
            
        Raises:
            ModelNotFoundError: If the model file does not exist.
            ModelLoadError: If model loading fails.
        """
        # Check if model file exists
        model_file = Path(model_path)
        if not model_file.exists():
            raise ModelNotFoundError(
                f"Model file not found",
                model_path=model_path
            )
        
        try:
            # Configure backend before loading model
            self.backend = self.configure_backend()
            
            # Load the YOLO model
            logger.info(f"Loading YOLO-E model from: {model_path}")
            self.model = YOLO(model_path)
            
            # Move model to the appropriate device
            if self.device:
                self.model.to(self.device)
            
            logger.info(f"Model loaded successfully on {self.backend.value} backend")
            return self.model
            
        except ModelNotFoundError:
            # Re-raise ModelNotFoundError without wrapping
            raise
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load model",
                model_path=model_path,
                underlying_error=str(e)
            ) from e

    def configure_backend(self) -> Backend:
        """Configure and select the inference backend.
        
        Selects MPS backend if available on Apple Silicon, otherwise falls back to CPU.
        Logs the selected backend for transparency.
        
        Returns:
            The selected Backend (MPS or CPU).
        """
        if self.verify_mps_availability():
            self.backend = Backend.MPS
            self.device = "mps"
            logger.info("MPS backend available - using Apple Silicon GPU acceleration")
        else:
            self.backend = Backend.CPU
            self.device = "cpu"
            logger.warning("MPS backend not available - falling back to CPU processing")
        
        return self.backend

    def verify_mps_availability(self) -> bool:
        """Check if Apple Silicon MPS backend is available.
        
        Returns:
            True if MPS is available, False otherwise.
        """
        return verify_mps_availability()

    def get_backend(self) -> Optional[Backend]:
        """Get the currently configured backend.
        
        Returns:
            The active Backend, or None if not yet configured.
        """
        return self.backend

    def get_model(self) -> Optional[YOLO]:
        """Get the loaded model instance.
        
        Returns:
            The loaded YOLO model, or None if not yet loaded.
        """
        return self.model
