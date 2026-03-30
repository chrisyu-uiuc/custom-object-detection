"""Tests for ResultFormatter class."""

import pytest
import numpy as np
from bronze_detection.result_formatter import ResultFormatter
from bronze_detection.models import DetectionResult, Detection, Mask, BoundingBox


class TestResultFormatter:
    """Test suite for ResultFormatter."""
    
    def test_format_results_basic(self):
        """Test basic result formatting with single detection."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=120)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze_head",
            similarity_score=0.9
        )
        
        mask_data = np.zeros((100, 100), dtype=bool)
        mask_data[20:120, 10:100] = True
        mask = Mask(mask_data=mask_data, bbox=bbox)
        
        result = ResultFormatter.format_results(
            detections=[detection],
            masks=[mask],
            frame_id="frame_001",
            timestamp=1.5,
            processing_time=50.0
        )
        
        assert result.frame_id == "frame_001"
        assert result.timestamp == 1.5
        assert result.processing_time == 50.0
        assert len(result.detections) == 1
        assert len(result.masks) == 1
        assert result.detections[0].confidence == 0.85
    
    def test_format_results_multiple_detections(self):
        """Test formatting with multiple detections."""
        detections = []
        masks = []
        
        for i in range(3):
            bbox = BoundingBox(x1=i*10, y1=i*20, x2=i*10+50, y2=i*20+60)
            detection = Detection(
                bbox=bbox,
                confidence=0.7 + i*0.1,
                class_label=f"object_{i}",
                similarity_score=0.8
            )
            detections.append(detection)
            
            mask_data = np.zeros((100, 100), dtype=bool)
            mask = Mask(mask_data=mask_data, bbox=bbox)
            masks.append(mask)
        
        result = ResultFormatter.format_results(
            detections=detections,
            masks=masks,
            frame_id="frame_002",
            timestamp=2.0,
            processing_time=75.0
        )
        
        assert len(result.detections) == 3
        assert len(result.masks) == 3
        assert result.detections[0].confidence == 0.7
        assert abs(result.detections[2].confidence - 0.9) < 1e-10
    
    def test_format_results_empty(self):
        """Test formatting with no detections."""
        result = ResultFormatter.format_results(
            detections=[],
            masks=[],
            frame_id="frame_003",
            timestamp=3.0,
            processing_time=10.0
        )
        
        assert result.frame_id == "frame_003"
        assert len(result.detections) == 0
        assert len(result.masks) == 0
    
    def test_format_results_mismatched_lengths(self):
        """Test that mismatched detection and mask counts raise error."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=120)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze_head"
        )
        
        with pytest.raises(ValueError, match="must match"):
            ResultFormatter.format_results(
                detections=[detection],
                masks=[],
                frame_id="frame_004",
                timestamp=4.0
            )
    
    def test_serialize_to_json_single_result(self):
        """Test JSON serialization with single result."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=120)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze_head",
            similarity_score=0.9
        )
        
        mask_data = np.array([[True, False], [False, True]], dtype=bool)
        mask = Mask(mask_data=mask_data, bbox=bbox)
        
        result = DetectionResult(
            frame_id="frame_001",
            timestamp=1.5,
            detections=[detection],
            masks=[mask],
            processing_time=50.0
        )
        
        json_str = ResultFormatter.serialize_to_json([result])
        
        assert "frame_001" in json_str
        assert "1.5" in json_str
        assert "0.85" in json_str
        assert "bronze_head" in json_str
        assert "50.0" in json_str
    
    def test_serialize_to_json_multiple_results(self):
        """Test JSON serialization with multiple results."""
        results = []
        
        for i in range(2):
            bbox = BoundingBox(x1=i*10, y1=i*20, x2=i*10+50, y2=i*20+60)
            detection = Detection(
                bbox=bbox,
                confidence=0.8,
                class_label=f"object_{i}"
            )
            
            mask_data = np.zeros((2, 2), dtype=bool)
            mask = Mask(mask_data=mask_data, bbox=bbox)
            
            result = DetectionResult(
                frame_id=f"frame_{i:03d}",
                timestamp=float(i),
                detections=[detection],
                masks=[mask],
                processing_time=50.0
            )
            results.append(result)
        
        json_str = ResultFormatter.serialize_to_json(results)
        
        assert "frame_000" in json_str
        assert "frame_001" in json_str
    
    def test_deserialize_from_json_single_result(self):
        """Test JSON deserialization with single result."""
        json_str = """[
            {
                "frame_id": "frame_001",
                "timestamp": 1.5,
                "detections": [
                    {
                        "bbox": {"x1": 10, "y1": 20, "x2": 100, "y2": 120},
                        "confidence": 0.85,
                        "class_label": "bronze_head",
                        "similarity_score": 0.9
                    }
                ],
                "masks": [
                    {
                        "mask_data": [[true, false], [false, true]],
                        "bbox": {"x1": 10, "y1": 20, "x2": 100, "y2": 120}
                    }
                ],
                "processing_time": 50.0
            }
        ]"""
        
        results = ResultFormatter.deserialize_from_json(json_str)
        
        assert len(results) == 1
        assert results[0].frame_id == "frame_001"
        assert results[0].timestamp == 1.5
        assert results[0].processing_time == 50.0
        assert len(results[0].detections) == 1
        assert results[0].detections[0].confidence == 0.85
        assert results[0].detections[0].class_label == "bronze_head"
        assert results[0].detections[0].similarity_score == 0.9
        assert len(results[0].masks) == 1
        assert results[0].masks[0].mask_data.shape == (2, 2)
    
    def test_deserialize_from_json_invalid_json(self):
        """Test deserialization with invalid JSON."""
        with pytest.raises(ValueError, match="Invalid JSON"):
            ResultFormatter.deserialize_from_json("not valid json")
    
    def test_deserialize_from_json_missing_field(self):
        """Test deserialization with missing required field."""
        json_str = """[
            {
                "frame_id": "frame_001",
                "timestamp": 1.5,
                "detections": []
            }
        ]"""
        
        with pytest.raises(ValueError, match="Missing required field"):
            ResultFormatter.deserialize_from_json(json_str)
    
    def test_deserialize_from_json_not_list(self):
        """Test deserialization with non-list JSON."""
        json_str = """{"frame_id": "frame_001"}"""
        
        with pytest.raises(ValueError, match="must contain a list"):
            ResultFormatter.deserialize_from_json(json_str)
    
    def test_serialization_round_trip(self):
        """Test that serialization and deserialization are inverse operations."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=120)
        detection = Detection(
            bbox=bbox,
            confidence=0.85,
            class_label="bronze_head",
            similarity_score=0.9
        )
        
        mask_data = np.array([[True, False], [False, True]], dtype=bool)
        mask = Mask(mask_data=mask_data, bbox=bbox)
        
        original_result = DetectionResult(
            frame_id="frame_001",
            timestamp=1.5,
            detections=[detection],
            masks=[mask],
            processing_time=50.0
        )
        
        # Serialize
        json_str = ResultFormatter.serialize_to_json([original_result])
        
        # Deserialize
        deserialized_results = ResultFormatter.deserialize_from_json(json_str)
        
        # Verify round-trip
        assert len(deserialized_results) == 1
        result = deserialized_results[0]
        
        assert result.frame_id == original_result.frame_id
        assert result.timestamp == original_result.timestamp
        assert result.processing_time == original_result.processing_time
        assert len(result.detections) == len(original_result.detections)
        assert len(result.masks) == len(original_result.masks)
        
        # Check detection details
        assert result.detections[0].bbox.x1 == original_result.detections[0].bbox.x1
        assert result.detections[0].bbox.y1 == original_result.detections[0].bbox.y1
        assert result.detections[0].bbox.x2 == original_result.detections[0].bbox.x2
        assert result.detections[0].bbox.y2 == original_result.detections[0].bbox.y2
        assert result.detections[0].confidence == original_result.detections[0].confidence
        assert result.detections[0].class_label == original_result.detections[0].class_label
        assert result.detections[0].similarity_score == original_result.detections[0].similarity_score
        
        # Check mask details
        assert np.array_equal(result.masks[0].mask_data, original_result.masks[0].mask_data)
        assert result.masks[0].bbox.x1 == original_result.masks[0].bbox.x1
