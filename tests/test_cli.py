"""Tests for the command-line interface."""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import sys

from bronze_detection.cli import create_parser, validate_arguments, display_results, main
from bronze_detection.models import DetectionResult, Detection, BoundingBox, Mask
import numpy as np


class TestArgumentParser:
    """Test argument parsing."""
    
    def test_parser_with_text_prompt(self):
        """Test parser accepts text prompt."""
        parser = create_parser()
        args = parser.parse_args([
            'video.mp4',
            '--model', 'model.pt',
            '--text', 'bronze head'
        ])
        
        assert args.video == 'video.mp4'
        assert args.model == 'model.pt'
        assert args.text == 'bronze head'
        assert args.image is None
    
    def test_parser_with_reference_image(self):
        """Test parser accepts reference image."""
        parser = create_parser()
        args = parser.parse_args([
            'video.mp4',
            '--model', 'model.pt',
            '--image', 'ref.jpg'
        ])
        
        assert args.video == 'video.mp4'
        assert args.model == 'model.pt'
        assert args.image == 'ref.jpg'
        assert args.text is None
    
    def test_parser_with_configuration_params(self):
        """Test parser accepts configuration parameters."""
        parser = create_parser()
        args = parser.parse_args([
            'video.mp4',
            '--model', 'model.pt',
            '--text', 'bronze',
            '--confidence', '0.7',
            '--nms', '0.5',
            '--mode', 'realtime'
        ])
        
        assert args.confidence == 0.7
        assert args.nms == 0.5
        assert args.mode == 'realtime'
    
    def test_parser_with_output_file(self):
        """Test parser accepts output file path."""
        parser = create_parser()
        args = parser.parse_args([
            'video.mp4',
            '--model', 'model.pt',
            '--text', 'bronze',
            '--output', 'results.json'
        ])
        
        assert args.output == 'results.json'
    
    def test_parser_requires_model(self):
        """Test parser requires model argument."""
        parser = create_parser()
        
        with pytest.raises(SystemExit):
            parser.parse_args(['video.mp4', '--text', 'bronze'])
    
    def test_parser_requires_detection_mode(self):
        """Test parser requires either text or image."""
        parser = create_parser()
        
        with pytest.raises(SystemExit):
            parser.parse_args(['video.mp4', '--model', 'model.pt'])


class TestArgumentValidation:
    """Test argument validation."""
    
    def test_validate_missing_video_file(self):
        """Test validation fails for missing video file."""
        parser = create_parser()
        args = parser.parse_args([
            'nonexistent.mp4',
            '--model', 'model.pt',
            '--text', 'bronze'
        ])
        
        with pytest.raises(ValueError, match="Video file not found"):
            validate_arguments(args)
    
    def test_validate_missing_model_file(self, tmp_path):
        """Test validation fails for missing model file."""
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        
        parser = create_parser()
        args = parser.parse_args([
            str(video_file),
            '--model', 'nonexistent.pt',
            '--text', 'bronze'
        ])
        
        with pytest.raises(ValueError, match="Model file not found"):
            validate_arguments(args)
    
    def test_validate_invalid_confidence_threshold(self, tmp_path):
        """Test validation fails for invalid confidence threshold."""
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        model_file = tmp_path / "model.pt"
        model_file.touch()
        
        parser = create_parser()
        args = parser.parse_args([
            str(video_file),
            '--model', str(model_file),
            '--text', 'bronze',
            '--confidence', '1.5'
        ])
        
        with pytest.raises(ValueError, match="Confidence must be 0.0-1.0"):
            validate_arguments(args)
    
    def test_validate_invalid_nms_threshold(self, tmp_path):
        """Test validation fails for invalid NMS threshold."""
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        model_file = tmp_path / "model.pt"
        model_file.touch()
        
        parser = create_parser()
        args = parser.parse_args([
            str(video_file),
            '--model', str(model_file),
            '--text', 'bronze',
            '--nms', '-0.1'
        ])
        
        with pytest.raises(ValueError, match="NMS must be 0.0-1.0"):
            validate_arguments(args)


class TestDisplayResults:
    """Test result display functionality."""
    
    def test_display_results_with_detections(self, capsys):
        """Test displaying results with detections."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze head",
            similarity_score=0.0
        )
        mask = Mask(
            mask_data=np.zeros((480, 640), dtype=bool),
            bbox=bbox
        )
        result = DetectionResult(
            frame_id="frame_0001",
            timestamp=0.1,
            detections=[detection],
            masks=[mask],
            processing_time=50.5
        )
        
        display_results([result], "Active backend: MPS")
        
        captured = capsys.readouterr()
        assert "DETECTION RESULTS" in captured.out
        assert "Active backend: MPS" in captured.out
        assert "Processed 1 frames" in captured.out
        assert "Total detections: 1" in captured.out
        assert "frame_0001" in captured.out
        assert "bronze head" in captured.out
        assert "0.850" in captured.out
    
    def test_display_results_no_detections(self, capsys):
        """Test displaying results with no detections."""
        result = DetectionResult(
            frame_id="frame_0001",
            timestamp=0.1,
            detections=[],
            masks=[],
            processing_time=50.5
        )
        
        display_results([result], "Active backend: CPU")
        
        captured = capsys.readouterr()
        assert "No bronze artifacts detected" in captured.out
        assert "Active backend: CPU" in captured.out


class TestMainFunction:
    """Test main CLI function."""
    
    @patch('bronze_detection.cli.BronzeDetectionPipeline')
    def test_main_with_text_prompt(self, mock_pipeline_class, tmp_path):
        """Test main function with text prompt."""
        # Create temporary files
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        model_file = tmp_path / "model.pt"
        model_file.touch()
        
        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline_class.return_value = mock_pipeline
        mock_pipeline.get_backend_info.return_value = "Active backend: MPS"
        mock_pipeline.process_video.return_value = []
        
        # Run CLI
        exit_code = main([
            str(video_file),
            '--model', str(model_file),
            '--text', 'bronze head'
        ])
        
        assert exit_code == 0
        mock_pipeline.process_video.assert_called_once()
    
    @patch('bronze_detection.cli.BronzeDetectionPipeline')
    def test_main_with_output_file(self, mock_pipeline_class, tmp_path):
        """Test main function saves output file."""
        # Create temporary files
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        model_file = tmp_path / "model.pt"
        model_file.touch()
        output_file = tmp_path / "results.json"
        
        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline_class.return_value = mock_pipeline
        mock_pipeline.get_backend_info.return_value = "Active backend: CPU"
        mock_pipeline.process_video.return_value = []
        
        # Run CLI
        exit_code = main([
            str(video_file),
            '--model', str(model_file),
            '--text', 'bronze',
            '--output', str(output_file)
        ])
        
        assert exit_code == 0
        mock_pipeline.save_results.assert_called_once()
    
    def test_main_with_invalid_video(self):
        """Test main function handles invalid video file."""
        exit_code = main([
            'nonexistent.mp4',
            '--model', 'model.pt',
            '--text', 'bronze'
        ])
        
        assert exit_code == 1
    
    @patch('bronze_detection.cli.BronzeDetectionPipeline')
    def test_main_handles_detection_error(self, mock_pipeline_class, tmp_path):
        """Test main function handles detection errors."""
        from bronze_detection.errors import BronzeDetectionError
        
        # Create temporary files
        video_file = tmp_path / "video.mp4"
        video_file.touch()
        model_file = tmp_path / "model.pt"
        model_file.touch()
        
        # Mock pipeline to raise error
        mock_pipeline = MagicMock()
        mock_pipeline_class.return_value = mock_pipeline
        mock_pipeline.get_backend_info.return_value = "Active backend: CPU"
        mock_pipeline.process_video.side_effect = BronzeDetectionError(
            "Test error",
            error_type="TestError"
        )
        
        # Run CLI
        exit_code = main([
            str(video_file),
            '--model', str(model_file),
            '--text', 'bronze'
        ])
        
        assert exit_code == 1
