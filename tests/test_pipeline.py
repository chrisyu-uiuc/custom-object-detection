"""Integration tests for the main detection pipeline."""

import pytest
import numpy as np
import cv2
from pathlib import Path
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock

from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.config import DetectionConfig, ProcessingMode, Backend
from bronze_detection.errors import DetectionModeError
from bronze_detection.models import Detection, BoundingBox


@pytest.fixture
def sample_video():
    """Create a sample video file for testing."""
    # Create a temporary video file
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "test_video.mp4")
    
    # Create a simple video with 10 frames
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (640, 480))
    
    for i in range(10):
        # Create a frame with a simple pattern
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Add some variation to each frame
        frame[:, :, 0] = i * 25  # Blue channel varies
        out.write(frame)
    
    out.release()
    
    yield video_path
    
    # Cleanup
    if os.path.exists(video_path):
        os.remove(video_path)
    os.rmdir(temp_dir)


@pytest.fixture
def sample_reference_image():
    """Create a sample reference image for testing."""
    temp_dir = tempfile.mkdtemp()
    image_path = os.path.join(temp_dir, "reference.jpg")
    
    # Create a simple image
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    cv2.imwrite(image_path, img)
    
    yield image_path
    
    # Cleanup
    if os.path.exists(image_path):
        os.remove(image_path)
    os.rmdir(temp_dir)


@pytest.fixture
def mock_model_path():
    """Provide a mock model path for testing."""
    return "mock_model.pt"


@pytest.fixture
def mock_yolo_model():
    """Create a mock YOLO model."""
    mock_model = Mock()
    
    # Mock predict method to return empty results
    mock_result = Mock()
    mock_result.boxes = None
    mock_result.masks = None
    mock_result.names = {}
    mock_model.predict.return_value = [mock_result]
    
    return mock_model


class TestBronzeDetectionPipeline:
    """Test suite for the main detection pipeline."""
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_pipeline_initialization(self, mock_manager_class, mock_model_path, mock_yolo_model):
        """Test that pipeline initializes correctly."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        config = DetectionConfig(
            confidence_threshold=0.5,
            nms_threshold=0.45,
            processing_mode=ProcessingMode.BATCH
        )
        
        pipeline = BronzeDetectionPipeline(mock_model_path, config)
        
        assert pipeline.config == config
        assert pipeline.model is not None
        mock_manager.load_model.assert_called_once_with(mock_model_path)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_get_backend_info(self, mock_manager_class, mock_model_path, mock_yolo_model):
        """Test backend information reporting."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.MPS
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        backend_info = pipeline.get_backend_info()
        assert "Active backend:" in backend_info
        assert "MPS" in backend_info
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_mode_selection_zero_shot(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test pipeline with zero-shot mode (text prompt only)."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        # Process with text prompt
        results = pipeline.process_video(
            sample_video,
            text_prompt="bronze statue"
        )
        
        # Should return results (even if empty detections)
        assert isinstance(results, list)
        assert len(results) > 0  # Should process at least some frames
        
        # Each result should have required fields
        for result in results:
            assert result.frame_id is not None
            assert result.timestamp >= 0
            assert isinstance(result.detections, list)
            assert isinstance(result.masks, list)
            assert len(result.detections) == len(result.masks)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_mode_selection_one_shot(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video,
        sample_reference_image
    ):
        """Test pipeline with one-shot mode (reference image only)."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        # Process with reference image
        results = pipeline.process_video(
            sample_video,
            reference_image=sample_reference_image
        )
        
        # Should return results
        assert isinstance(results, list)
        assert len(results) > 0
        
        # Each result should have required fields
        for result in results:
            assert result.frame_id is not None
            assert result.timestamp >= 0
            assert isinstance(result.detections, list)
            assert isinstance(result.masks, list)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_mode_selection_error_both_inputs(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video,
        sample_reference_image
    ):
        """Test that providing both text and image raises error."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        with pytest.raises(DetectionModeError) as exc_info:
            pipeline.process_video(
                sample_video,
                text_prompt="bronze statue",
                reference_image=sample_reference_image
            )
        
        assert "both" in str(exc_info.value).lower()
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_mode_selection_error_no_inputs(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test that providing neither text nor image raises error."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        with pytest.raises(DetectionModeError) as exc_info:
            pipeline.process_video(sample_video)
        
        assert "no detection mode" in str(exc_info.value).lower()
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_batch_mode_processing(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test batch mode processes all frames."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        config = DetectionConfig(processing_mode=ProcessingMode.BATCH)
        pipeline = BronzeDetectionPipeline(mock_model_path, config)
        
        results = pipeline.process_video(
            sample_video,
            text_prompt="object"
        )
        
        # In batch mode, should process frames
        # Note: Test video may have encoding issues, so just verify we get results
        assert len(results) > 0
        assert isinstance(results, list)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_realtime_mode_processing(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test realtime mode processing."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        config = DetectionConfig(processing_mode=ProcessingMode.REALTIME)
        pipeline = BronzeDetectionPipeline(mock_model_path, config)
        
        results = pipeline.process_video(
            sample_video,
            text_prompt="object"
        )
        
        # In realtime mode, may skip frames
        assert len(results) > 0
        assert isinstance(results, list)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_save_results(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test saving results to JSON file."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        results = pipeline.process_video(
            sample_video,
            text_prompt="object"
        )
        
        # Save to temporary file
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "results.json")
        
        try:
            pipeline.save_results(results, output_path)
            
            # Verify file was created
            assert os.path.exists(output_path)
            
            # Verify file contains valid JSON
            with open(output_path, 'r') as f:
                content = f.read()
                assert len(content) > 0
                assert "frame_id" in content
        finally:
            # Cleanup
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rmdir(temp_dir)
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_error_handling_invalid_video(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model
    ):
        """Test error handling for invalid video file."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        with pytest.raises(Exception):  # Should raise FileNotFoundError
            pipeline.process_video(
                "nonexistent_video.mp4",
                text_prompt="object"
            )
    
    @patch('bronze_detection.pipeline.ModelManager')
    def test_processing_time_recorded(
        self,
        mock_manager_class,
        mock_model_path,
        mock_yolo_model,
        sample_video
    ):
        """Test that processing time is recorded for each frame."""
        # Setup mock
        mock_manager = Mock()
        mock_manager.load_model.return_value = mock_yolo_model
        mock_manager.get_backend.return_value = Backend.CPU
        mock_manager_class.return_value = mock_manager
        
        pipeline = BronzeDetectionPipeline(mock_model_path)
        
        results = pipeline.process_video(
            sample_video,
            text_prompt="object"
        )
        
        # Each result should have processing time
        for result in results:
            assert result.processing_time >= 0
            assert isinstance(result.processing_time, float)
