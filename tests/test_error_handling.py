"""Unit tests for error handling infrastructure."""

import pytest
import logging
from bronze_detection.errors import (
    BronzeDetectionError,
    FileNotFoundError,
    ModelNotFoundError,
    ModelLoadError,
    FrameExtractionError,
    ConfigurationError,
    InvalidPromptError,
    InvalidReferenceImageError,
    DetectionModeError,
    CorruptedVideoError,
)


class TestErrorHandlingInfrastructure:
    """Tests for error handling infrastructure."""

    def test_base_error_includes_timestamp(self):
        """Test that base error includes timestamp."""
        error = BronzeDetectionError("Test error")
        assert error.timestamp is not None
        assert error.error_type == "BronzeDetectionError"

    def test_base_error_includes_context(self):
        """Test that base error includes context information."""
        context = {"key1": "value1", "key2": 42}
        error = BronzeDetectionError("Test error", context=context)
        assert error.context == context

    def test_base_error_format_message_with_context(self):
        """Test error message formatting with context."""
        context = {"frame_number": 42, "file_path": "/path/to/file"}
        error = BronzeDetectionError("Test error", context=context)
        formatted = error.format_message()
        assert "Test error" in formatted
        assert "frame_number: 42" in formatted
        assert "file_path: /path/to/file" in formatted

    def test_model_not_found_error_includes_model_path(self):
        """Test ModelNotFoundError includes model path in context."""
        error = ModelNotFoundError("Model not found", model_path="/path/to/model.pt")
        assert error.context["model_path"] == "/path/to/model.pt"
        assert "model_path: /path/to/model.pt" in str(error)

    def test_model_load_error_includes_model_path(self):
        """Test ModelLoadError includes model path in context."""
        error = ModelLoadError(
            "Failed to load model",
            model_path="/path/to/model.pt",
            underlying_error="Out of memory"
        )
        assert error.context["model_path"] == "/path/to/model.pt"
        assert error.context["underlying_error"] == "Out of memory"
        assert "model_path: /path/to/model.pt" in str(error)

    def test_frame_extraction_error_includes_frame_number(self):
        """Test FrameExtractionError includes frame number in context."""
        error = FrameExtractionError(
            "Failed to extract frame",
            frame_number=42,
            video_path="/path/to/video.mp4"
        )
        assert error.context["frame_number"] == 42
        assert error.context["video_path"] == "/path/to/video.mp4"
        assert "frame_number: 42" in str(error)

    def test_corrupted_video_error_includes_frame_number(self):
        """Test CorruptedVideoError includes frame number in context."""
        error = CorruptedVideoError(
            "Video corrupted",
            file_path="/path/to/video.mp4",
            frame_number=10
        )
        assert error.context["frame_number"] == 10
        assert error.context["file_path"] == "/path/to/video.mp4"

    def test_configuration_error_includes_parameter_info(self):
        """Test ConfigurationError includes parameter information."""
        error = ConfigurationError(
            "Invalid threshold",
            parameter="confidence_threshold",
            value=1.5,
            valid_range="[0.0, 1.0]"
        )
        assert error.context["parameter"] == "confidence_threshold"
        assert error.context["value"] == 1.5
        assert error.context["valid_range"] == "[0.0, 1.0]"

    def test_invalid_prompt_error_includes_prompt(self):
        """Test InvalidPromptError includes prompt in context."""
        error = InvalidPromptError("Invalid prompt", prompt="   ")
        assert error.context["prompt"] == "   "

    def test_invalid_reference_image_error_includes_path_and_reason(self):
        """Test InvalidReferenceImageError includes path and reason."""
        error = InvalidReferenceImageError(
            "Invalid image",
            image_path="/path/to/image.jpg",
            reason="File corrupted"
        )
        assert error.context["image_path"] == "/path/to/image.jpg"
        assert error.context["reason"] == "File corrupted"

    def test_detection_mode_error_includes_mode_flags(self):
        """Test DetectionModeError includes mode selection flags."""
        error = DetectionModeError(
            "Ambiguous mode",
            has_text_prompt=True,
            has_reference_image=True
        )
        assert error.context["has_text_prompt"] is True
        assert error.context["has_reference_image"] is True

    def test_error_logging_is_triggered(self, caplog):
        """Test that errors are automatically logged with timestamp and context."""
        with caplog.at_level(logging.ERROR):
            error = BronzeDetectionError(
                "Test error",
                context={"frame_number": 42}
            )
        
        # Check that error was logged
        assert len(caplog.records) == 1
        log_record = caplog.records[0]
        assert log_record.levelname == "ERROR"
        assert "Test error" in log_record.message
        assert "frame_number=42" in log_record.message
        # Timestamp should be in ISO format
        assert "T" in log_record.message  # ISO format includes 'T'

    def test_file_not_found_error_includes_file_path(self):
        """Test FileNotFoundError includes file path in context."""
        error = FileNotFoundError("File not found", file_path="/path/to/file.txt")
        assert error.context["file_path"] == "/path/to/file.txt"
        assert "file_path: /path/to/file.txt" in str(error)
