"""Unit tests for data models."""

import pytest
import numpy as np
from bronze_detection.models import (
    BoundingBox,
    Frame,
    Detection,
    Mask,
    DetectionResult,
    DetectionConfig,
    ProcessingMode,
    Backend,
)
from bronze_detection.errors import ConfigurationError


class TestBoundingBox:
    """Tests for BoundingBox data class."""

    def test_bounding_box_creation(self):
        """Test creating a bounding box."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 100
        assert bbox.y2 == 200


class TestFrame:
    """Tests for Frame data class."""

    def test_frame_creation(self):
        """Test creating a frame."""
        image_data = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = Frame(
            frame_id="frame_001",
            timestamp=0.5,
            image_data=image_data,
            width=640,
            height=480,
        )
        assert frame.frame_id == "frame_001"
        assert frame.timestamp == 0.5
        assert frame.width == 640
        assert frame.height == 480
        assert frame.image_data.shape == (480, 640, 3)


class TestDetection:
    """Tests for Detection data class."""

    def test_detection_creation(self):
        """Test creating a detection."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze head statue",
            similarity_score=0.9,
        )
        assert detection.bbox == bbox
        assert detection.confidence == 0.85
        assert detection.class_label == "bronze head statue"
        assert detection.similarity_score == 0.9

    def test_detection_default_similarity_score(self):
        """Test detection with default similarity score."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze head statue",
        )
        assert detection.similarity_score == 0.0


class TestMask:
    """Tests for Mask data class."""

    def test_mask_creation(self):
        """Test creating a mask."""
        mask_data = np.zeros((480, 640), dtype=bool)
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        mask = Mask(mask_data=mask_data, bbox=bbox)
        assert mask.mask_data.shape == (480, 640)
        assert mask.bbox == bbox


class TestDetectionResult:
    """Tests for DetectionResult data class."""

    def test_detection_result_creation(self):
        """Test creating a detection result."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze head statue",
        )
        mask_data = np.zeros((480, 640), dtype=bool)
        mask = Mask(mask_data=mask_data, bbox=bbox)
        
        result = DetectionResult(
            frame_id="frame_001",
            timestamp=0.5,
            detections=[detection],
            masks=[mask],
            processing_time=15.5,
        )
        assert result.frame_id == "frame_001"
        assert result.timestamp == 0.5
        assert len(result.detections) == 1
        assert len(result.masks) == 1
        assert result.processing_time == 15.5


class TestDetectionConfig:
    """Tests for DetectionConfig data class."""

    def test_config_creation_with_defaults(self):
        """Test creating config with default values."""
        config = DetectionConfig()
        assert config.confidence_threshold == 0.5
        assert config.nms_threshold == 0.45
        assert config.processing_mode == ProcessingMode.BATCH
        assert config.backend == Backend.CPU

    def test_config_creation_with_custom_values(self):
        """Test creating config with custom values."""
        config = DetectionConfig(
            confidence_threshold=0.7,
            nms_threshold=0.3,
            processing_mode=ProcessingMode.REALTIME,
            backend=Backend.MPS,
        )
        assert config.confidence_threshold == 0.7
        assert config.nms_threshold == 0.3
        assert config.processing_mode == ProcessingMode.REALTIME
        assert config.backend == Backend.MPS

    def test_config_validation_confidence_threshold_below_zero(self):
        """Test config validation rejects confidence threshold below 0.0."""
        with pytest.raises(ConfigurationError, match="Confidence threshold must be between 0.0 and 1.0"):
            DetectionConfig(confidence_threshold=-0.1)

    def test_config_validation_confidence_threshold_above_one(self):
        """Test config validation rejects confidence threshold above 1.0."""
        with pytest.raises(ConfigurationError, match="Confidence threshold must be between 0.0 and 1.0"):
            DetectionConfig(confidence_threshold=1.5)

    def test_config_validation_nms_threshold_below_zero(self):
        """Test config validation rejects NMS threshold below 0.0."""
        with pytest.raises(ConfigurationError, match="NMS threshold must be between 0.0 and 1.0"):
            DetectionConfig(nms_threshold=-0.1)

    def test_config_validation_nms_threshold_above_one(self):
        """Test config validation rejects NMS threshold above 1.0."""
        with pytest.raises(ConfigurationError, match="NMS threshold must be between 0.0 and 1.0"):
            DetectionConfig(nms_threshold=1.5)

    def test_config_validation_boundary_values(self):
        """Test config validation accepts boundary values 0.0 and 1.0."""
        # Test 0.0 boundaries
        config1 = DetectionConfig(confidence_threshold=0.0, nms_threshold=0.0)
        assert config1.confidence_threshold == 0.0
        assert config1.nms_threshold == 0.0
        
        # Test 1.0 boundaries
        config2 = DetectionConfig(confidence_threshold=1.0, nms_threshold=1.0)
        assert config2.confidence_threshold == 1.0
        assert config2.nms_threshold == 1.0
