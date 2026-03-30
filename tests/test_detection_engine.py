"""Tests for the DetectionEngine module."""

import numpy as np
import pytest
from pathlib import Path
from PIL import Image

from bronze_detection.detection_engine import DetectionEngine, select_detection_mode
from bronze_detection.models import Frame, DetectionConfig, ProcessingMode, DetectionMode
from bronze_detection.config import Backend
from bronze_detection.errors import InvalidPromptError, InvalidReferenceImageError, DetectionModeError


# Mock YOLO model for testing
class MockYOLOModel:
    """Mock YOLO model for testing."""
    
    def __init__(self):
        self.names = {0: "object"}
    
    def predict(self, image, conf=0.5, iou=0.45, verbose=False):
        """Mock predict method."""
        # Return mock results
        return [MockResult()]


class MockResult:
    """Mock YOLO result."""
    
    def __init__(self):
        self.boxes = MockBoxes()
        self.names = {0: "object"}


class MockBoxes:
    """Mock YOLO boxes."""
    
    def __init__(self):
        # Mock detection: one box
        self.xyxy = MockTensor([[100, 100, 200, 200]])
        self.conf = MockTensor([0.85])
        self.cls = MockTensor([0])
    
    def __len__(self):
        return 1


class MockTensor:
    """Mock tensor with cpu() and numpy() methods."""
    
    def __init__(self, data):
        self.data = np.array(data)
    
    def cpu(self):
        return self
    
    def numpy(self):
        return self.data


@pytest.fixture
def mock_model():
    """Create a mock YOLO model."""
    return MockYOLOModel()


@pytest.fixture
def detection_engine(mock_model):
    """Create a DetectionEngine with mock model."""
    return DetectionEngine(mock_model)


@pytest.fixture
def sample_frame():
    """Create a sample frame for testing."""
    image_data = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return Frame(
        frame_id="frame_001",
        timestamp=0.0,
        image_data=image_data,
        width=640,
        height=480
    )


@pytest.fixture
def sample_config():
    """Create a sample detection config."""
    return DetectionConfig(
        confidence_threshold=0.5,
        nms_threshold=0.45,
        processing_mode=ProcessingMode.BATCH,
        backend=Backend.CPU
    )


@pytest.fixture
def temp_reference_image(tmp_path):
    """Create a temporary reference image."""
    img_path = tmp_path / "reference.jpg"
    img = Image.new('RGB', (100, 100), color='red')
    img.save(img_path)
    return str(img_path)


def test_detect_with_text_valid_prompt(detection_engine, sample_frame, sample_config):
    """Test text-based detection with valid prompt."""
    prompts = ["bronze statue"]
    detections = detection_engine.detect_with_text(sample_frame, prompts, sample_config)
    
    assert isinstance(detections, list)
    assert len(detections) > 0
    assert detections[0].confidence > 0


def test_detect_with_text_empty_prompt(detection_engine, sample_frame, sample_config):
    """Test that empty text prompts are rejected."""
    with pytest.raises(InvalidPromptError):
        detection_engine.detect_with_text(sample_frame, [""], sample_config)


def test_detect_with_text_whitespace_prompt(detection_engine, sample_frame, sample_config):
    """Test that whitespace-only prompts are rejected."""
    with pytest.raises(InvalidPromptError):
        detection_engine.detect_with_text(sample_frame, ["   "], sample_config)


def test_detect_with_text_multiple_prompts(detection_engine, sample_frame, sample_config):
    """Test detection with multiple text prompts."""
    prompts = ["bronze statue", "ancient artifact"]
    detections = detection_engine.detect_with_text(sample_frame, prompts, sample_config)
    
    assert isinstance(detections, list)


def test_detect_with_image_valid_reference(
    detection_engine, sample_frame, sample_config, temp_reference_image
):
    """Test visual-based detection with valid reference image."""
    detections = detection_engine.detect_with_image(
        sample_frame, temp_reference_image, sample_config
    )
    
    assert isinstance(detections, list)
    assert len(detections) > 0
    assert detections[0].similarity_score >= 0.0
    assert detections[0].similarity_score <= 1.0


def test_detect_with_image_nonexistent_file(
    detection_engine, sample_frame, sample_config
):
    """Test that nonexistent reference images raise error."""
    with pytest.raises(InvalidReferenceImageError) as exc_info:
        detection_engine.detect_with_image(
            sample_frame, "/nonexistent/image.jpg", sample_config
        )
    assert "not found" in str(exc_info.value).lower()


def test_detect_with_image_unsupported_format(
    detection_engine, sample_frame, sample_config, tmp_path
):
    """Test that unsupported image formats raise error."""
    unsupported_file = tmp_path / "image.txt"
    unsupported_file.write_text("not an image")
    
    with pytest.raises(InvalidReferenceImageError) as exc_info:
        detection_engine.detect_with_image(
            sample_frame, str(unsupported_file), sample_config
        )
    assert "unsupported" in str(exc_info.value).lower()


def test_detect_with_image_corrupted_file(
    detection_engine, sample_frame, sample_config, tmp_path
):
    """Test that corrupted images raise descriptive error."""
    corrupted_file = tmp_path / "corrupted.jpg"
    corrupted_file.write_bytes(b"corrupted image data")
    
    with pytest.raises(InvalidReferenceImageError) as exc_info:
        detection_engine.detect_with_image(
            sample_frame, str(corrupted_file), sample_config
        )
    assert "corrupted" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()


def test_compute_visual_similarity_identical_images(detection_engine):
    """Test similarity computation with identical images."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    similarity = detection_engine.compute_visual_similarity(img, img.copy())
    
    # Identical images should have high similarity
    assert similarity > 0.9


def test_compute_visual_similarity_different_images(detection_engine):
    """Test similarity computation with different images."""
    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2 = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    similarity = detection_engine.compute_visual_similarity(img1, img2)
    
    # Different images should have lower similarity
    assert 0.0 <= similarity <= 1.0


def test_compute_visual_similarity_empty_region(detection_engine):
    """Test similarity computation with empty region."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    empty = np.array([])
    
    similarity = detection_engine.compute_visual_similarity(img, empty)
    assert similarity == 0.0


def test_load_reference_image_jpeg(detection_engine, tmp_path):
    """Test loading JPEG reference image."""
    img_path = tmp_path / "test.jpg"
    img = Image.new('RGB', (100, 100), color='blue')
    img.save(img_path)
    
    loaded = detection_engine._load_reference_image(str(img_path))
    assert loaded.shape == (100, 100, 3)


def test_load_reference_image_png(detection_engine, tmp_path):
    """Test loading PNG reference image."""
    img_path = tmp_path / "test.png"
    img = Image.new('RGB', (100, 100), color='green')
    img.save(img_path)
    
    loaded = detection_engine._load_reference_image(str(img_path))
    assert loaded.shape == (100, 100, 3)


def test_load_reference_image_bmp(detection_engine, tmp_path):
    """Test loading BMP reference image."""
    img_path = tmp_path / "test.bmp"
    img = Image.new('RGB', (100, 100), color='yellow')
    img.save(img_path)
    
    loaded = detection_engine._load_reference_image(str(img_path))
    assert loaded.shape == (100, 100, 3)



# Tests for mode selection function

def test_select_mode_text_only():
    """Test mode selection with only text prompt provided."""
    mode = select_detection_mode(text_prompt="bronze statue")
    assert mode == DetectionMode.ZERO_SHOT


def test_select_mode_image_only():
    """Test mode selection with only reference image provided."""
    mode = select_detection_mode(reference_image="/path/to/image.jpg")
    assert mode == DetectionMode.ONE_SHOT


def test_select_mode_both_provided():
    """Test that providing both text and image raises error."""
    with pytest.raises(DetectionModeError) as exc_info:
        select_detection_mode(
            text_prompt="bronze statue",
            reference_image="/path/to/image.jpg"
        )
    assert "both" in str(exc_info.value).lower()


def test_select_mode_neither_provided():
    """Test that providing neither text nor image raises error."""
    with pytest.raises(DetectionModeError) as exc_info:
        select_detection_mode()
    assert "no detection mode" in str(exc_info.value).lower()


def test_select_mode_empty_text():
    """Test that empty text prompt is treated as not provided."""
    mode = select_detection_mode(
        text_prompt="",
        reference_image="/path/to/image.jpg"
    )
    assert mode == DetectionMode.ONE_SHOT


def test_select_mode_whitespace_text():
    """Test that whitespace-only text prompt is treated as not provided."""
    mode = select_detection_mode(
        text_prompt="   ",
        reference_image="/path/to/image.jpg"
    )
    assert mode == DetectionMode.ONE_SHOT


def test_select_mode_empty_image():
    """Test that empty image path is treated as not provided."""
    mode = select_detection_mode(
        text_prompt="bronze statue",
        reference_image=""
    )
    assert mode == DetectionMode.ZERO_SHOT


def test_select_mode_whitespace_image():
    """Test that whitespace-only image path is treated as not provided."""
    mode = select_detection_mode(
        text_prompt="bronze statue",
        reference_image="   "
    )
    assert mode == DetectionMode.ZERO_SHOT


def test_select_mode_none_text_with_image():
    """Test explicit None text with valid image."""
    mode = select_detection_mode(
        text_prompt=None,
        reference_image="/path/to/image.jpg"
    )
    assert mode == DetectionMode.ONE_SHOT


def test_select_mode_text_with_none_image():
    """Test valid text with explicit None image."""
    mode = select_detection_mode(
        text_prompt="bronze statue",
        reference_image=None
    )
    assert mode == DetectionMode.ZERO_SHOT
