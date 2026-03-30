"""Custom exception classes for the bronze artifact detection system."""

import logging
from datetime import datetime
from typing import Optional, Dict, Any

# Configure module logger
logger = logging.getLogger(__name__)


class BronzeDetectionError(Exception):
    """Base exception for bronze detection system with context tracking."""
    
    def __init__(
        self,
        message: str,
        error_type: str = "BronzeDetectionError",
        context: Optional[Dict[str, Any]] = None
    ):
        """Initialize error with message and context.
        
        Args:
            message: Human-readable error message.
            error_type: Type/category of the error.
            context: Additional context information (frame_number, file_path, etc.).
        """
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.context = context or {}
        self.timestamp = datetime.now()
        
        # Log the error with timestamp and context
        self._log_error()
    
    def _log_error(self):
        """Log error with timestamp and context information."""
        context_str = ", ".join(
            f"{key}={value}" for key, value in self.context.items()
        ) if self.context else "no additional context"
        
        log_message = (
            f"[{self.timestamp.isoformat()}] {self.error_type}: {self.message} "
            f"(Context: {context_str})"
        )
        logger.error(log_message)
    
    def format_message(self) -> str:
        """Format error message with context information.
        
        Returns:
            Formatted error message including context.
        """
        if not self.context:
            return self.message
        
        context_parts = [self.message]
        for key, value in self.context.items():
            context_parts.append(f"{key}: {value}")
        
        return " | ".join(context_parts)
    
    def __str__(self) -> str:
        """Return formatted error message."""
        return self.format_message()


class FileNotFoundError(BronzeDetectionError):
    """Raised when a file is not found."""
    
    def __init__(self, message: str, file_path: Optional[str] = None):
        """Initialize with file path context.
        
        Args:
            message: Error message.
            file_path: Path to the missing file.
        """
        context = {"file_path": file_path} if file_path else {}
        super().__init__(message, "FileNotFoundError", context)


class UnsupportedFormatError(BronzeDetectionError):
    """Raised when a file format is not supported."""
    
    def __init__(
        self,
        message: str,
        file_path: Optional[str] = None,
        format_type: Optional[str] = None
    ):
        """Initialize with format context.
        
        Args:
            message: Error message.
            file_path: Path to the file.
            format_type: The unsupported format type.
        """
        context = {}
        if file_path:
            context["file_path"] = file_path
        if format_type:
            context["format_type"] = format_type
        super().__init__(message, "UnsupportedFormatError", context)


class CorruptedVideoError(BronzeDetectionError):
    """Raised when a video file is corrupted."""
    
    def __init__(
        self,
        message: str,
        file_path: Optional[str] = None,
        frame_number: Optional[int] = None
    ):
        """Initialize with video and frame context.
        
        Args:
            message: Error message.
            file_path: Path to the corrupted video.
            frame_number: Frame number where corruption was detected.
        """
        context = {}
        if file_path:
            context["file_path"] = file_path
        if frame_number is not None:
            context["frame_number"] = frame_number
        super().__init__(message, "CorruptedVideoError", context)


class ModelNotFoundError(BronzeDetectionError):
    """Raised when a model file is not found."""
    
    def __init__(self, message: str, model_path: Optional[str] = None):
        """Initialize with model path context.
        
        Args:
            message: Error message.
            model_path: Path to the missing model file.
        """
        context = {"model_path": model_path} if model_path else {}
        super().__init__(message, "ModelNotFoundError", context)


class ModelLoadError(BronzeDetectionError):
    """Raised when model loading fails."""
    
    def __init__(
        self,
        message: str,
        model_path: Optional[str] = None,
        underlying_error: Optional[str] = None
    ):
        """Initialize with model loading context.
        
        Args:
            message: Error message.
            model_path: Path to the model file.
            underlying_error: The underlying error that caused the failure.
        """
        context = {}
        if model_path:
            context["model_path"] = model_path
        if underlying_error:
            context["underlying_error"] = underlying_error
        super().__init__(message, "ModelLoadError", context)


class OutOfMemoryError(BronzeDetectionError):
    """Raised when insufficient memory is available."""
    
    def __init__(
        self,
        message: str,
        suggested_action: Optional[str] = None
    ):
        """Initialize with memory error context.
        
        Args:
            message: Error message.
            suggested_action: Suggested remediation action.
        """
        context = {}
        if suggested_action:
            context["suggested_action"] = suggested_action
        super().__init__(message, "OutOfMemoryError", context)


class InvalidPromptError(BronzeDetectionError):
    """Raised when a text prompt is invalid."""
    
    def __init__(self, message: str, prompt: Optional[str] = None):
        """Initialize with prompt context.
        
        Args:
            message: Error message.
            prompt: The invalid prompt text.
        """
        context = {"prompt": prompt} if prompt else {}
        super().__init__(message, "InvalidPromptError", context)


class InvalidReferenceImageError(BronzeDetectionError):
    """Raised when a reference image is invalid."""
    
    def __init__(
        self,
        message: str,
        image_path: Optional[str] = None,
        reason: Optional[str] = None
    ):
        """Initialize with image context.
        
        Args:
            message: Error message.
            image_path: Path to the invalid image.
            reason: Reason why the image is invalid.
        """
        context = {}
        if image_path:
            context["image_path"] = image_path
        if reason:
            context["reason"] = reason
        super().__init__(message, "InvalidReferenceImageError", context)


class DetectionModeError(BronzeDetectionError):
    """Raised when detection mode selection is ambiguous."""
    
    def __init__(
        self,
        message: str,
        has_text_prompt: Optional[bool] = None,
        has_reference_image: Optional[bool] = None
    ):
        """Initialize with mode selection context.
        
        Args:
            message: Error message.
            has_text_prompt: Whether text prompt was provided.
            has_reference_image: Whether reference image was provided.
        """
        context = {}
        if has_text_prompt is not None:
            context["has_text_prompt"] = has_text_prompt
        if has_reference_image is not None:
            context["has_reference_image"] = has_reference_image
        super().__init__(message, "DetectionModeError", context)


class ConfigurationError(BronzeDetectionError):
    """Raised when configuration is invalid."""
    
    def __init__(
        self,
        message: str,
        parameter: Optional[str] = None,
        value: Optional[Any] = None,
        valid_range: Optional[str] = None
    ):
        """Initialize with configuration context.
        
        Args:
            message: Error message.
            parameter: The invalid configuration parameter.
            value: The invalid value.
            valid_range: Description of valid value range.
        """
        context = {}
        if parameter:
            context["parameter"] = parameter
        if value is not None:
            context["value"] = value
        if valid_range:
            context["valid_range"] = valid_range
        super().__init__(message, "ConfigurationError", context)


class BackendError(BronzeDetectionError):
    """Raised when backend initialization fails."""
    
    def __init__(
        self,
        message: str,
        backend: Optional[str] = None,
        fallback: Optional[str] = None
    ):
        """Initialize with backend context.
        
        Args:
            message: Error message.
            backend: The backend that failed.
            fallback: The fallback backend being used.
        """
        context = {}
        if backend:
            context["backend"] = backend
        if fallback:
            context["fallback"] = fallback
        super().__init__(message, "BackendError", context)


class FrameExtractionError(BronzeDetectionError):
    """Raised when frame extraction fails."""
    
    def __init__(
        self,
        message: str,
        frame_number: Optional[int] = None,
        video_path: Optional[str] = None
    ):
        """Initialize with frame extraction context.
        
        Args:
            message: Error message.
            frame_number: The frame number where extraction failed.
            video_path: Path to the video file.
        """
        context = {}
        if frame_number is not None:
            context["frame_number"] = frame_number
        if video_path:
            context["video_path"] = video_path
        super().__init__(message, "FrameExtractionError", context)


class SegmentationError(BronzeDetectionError):
    """Raised when segmentation fails."""
    
    def __init__(
        self,
        message: str,
        frame_number: Optional[int] = None,
        detection_index: Optional[int] = None
    ):
        """Initialize with segmentation context.
        
        Args:
            message: Error message.
            frame_number: The frame number where segmentation failed.
            detection_index: Index of the detection that failed segmentation.
        """
        context = {}
        if frame_number is not None:
            context["frame_number"] = frame_number
        if detection_index is not None:
            context["detection_index"] = detection_index
        super().__init__(message, "SegmentationError", context)
