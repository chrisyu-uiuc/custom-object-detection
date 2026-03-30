"""Tests for SegmentationProcessor."""

import numpy as np
import pytest

from bronze_detection.models import BoundingBox, Detection, Frame, Mask
from bronze_detection.segmentation import SegmentationProcessor


class TestSegmentationProcessor:
    """Test suite for SegmentationProcessor."""

    def test_generate_masks_empty_detections(self):
        """Test that empty detection list returns empty mask list."""
        processor = SegmentationProcessor()
        frame = Frame(
            frame_id="test_001",
            timestamp=0.0,
            image_data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480
        )
        
        masks = processor.generate_masks([], frame)
        
        assert masks == []
        assert len(masks) == 0

    def test_generate_masks_single_detection(self):
        """Test mask generation for a single detection."""
        processor = SegmentationProcessor()
        frame = Frame(
            frame_id="test_001",
            timestamp=0.0,
            image_data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480
        )
        
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        detection = Detection(
            bbox=bbox,
            confidence=0.9,
            class_label="bronze statue",
            similarity_score=0.0
        )
        
        masks = processor.generate_masks([detection], frame)
        
        assert len(masks) == 1
        assert isinstance(masks[0], Mask)
        assert masks[0].bbox == bbox
        assert masks[0].mask_data.shape == (frame.height, frame.width)
        assert masks[0].mask_data.dtype == np.bool_

    def test_generate_masks_multiple_detections(self):
        """Test mask generation for multiple detections."""
        processor = SegmentationProcessor()
        frame = Frame(
            frame_id="test_001",
            timestamp=0.0,
            image_data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480
        )
        
        detections = [
            Detection(
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
                confidence=0.9,
                class_label="bronze statue",
                similarity_score=0.0
            ),
            Detection(
                bbox=BoundingBox(x1=300, y1=300, x2=400, y2=400),
                confidence=0.85,
                class_label="bronze head",
                similarity_score=0.0
            )
        ]
        
        masks = processor.generate_masks(detections, frame)
        
        assert len(masks) == 2
        assert all(isinstance(mask, Mask) for mask in masks)
        assert masks[0].bbox == detections[0].bbox
        assert masks[1].bbox == detections[1].bbox

    def test_align_mask_with_bbox(self):
        """Test mask alignment with bounding box."""
        processor = SegmentationProcessor()
        
        # Create a mask that extends beyond the bbox
        mask_data = np.ones((480, 640), dtype=np.bool_)
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        
        aligned_mask = processor.align_mask_with_bbox(mask_data, bbox)
        
        # Check that pixels outside bbox are False
        assert not aligned_mask[0:100, :].any()  # Above bbox
        assert not aligned_mask[200:, :].any()   # Below bbox
        assert not aligned_mask[:, 0:100].any()  # Left of bbox
        assert not aligned_mask[:, 200:].any()   # Right of bbox
        
        # Check that pixels inside bbox are True
        assert aligned_mask[100:200, 100:200].all()

    def test_align_mask_with_bbox_partial_overlap(self):
        """Test mask alignment when mask has partial coverage."""
        processor = SegmentationProcessor()
        
        # Create a mask with only partial coverage
        mask_data = np.zeros((480, 640), dtype=np.bool_)
        mask_data[50:250, 50:250] = True  # Larger than bbox
        
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        
        aligned_mask = processor.align_mask_with_bbox(mask_data, bbox)
        
        # Check that only the bbox region remains
        assert not aligned_mask[0:100, :].any()
        assert not aligned_mask[200:, :].any()
        assert not aligned_mask[:, 0:100].any()
        assert not aligned_mask[:, 200:].any()
        
        # The intersection should still be True
        assert aligned_mask[100:200, 100:200].all()

    def test_create_mask_from_bbox(self):
        """Test rectangular mask creation from bounding box."""
        processor = SegmentationProcessor()
        frame = Frame(
            frame_id="test_001",
            timestamp=0.0,
            image_data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480
        )
        
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        
        mask = processor._create_mask_from_bbox(bbox, frame)
        
        assert isinstance(mask, Mask)
        assert mask.bbox == bbox
        assert mask.mask_data.shape == (frame.height, frame.width)
        
        # Check that only the bbox region is True
        assert mask.mask_data[100:200, 100:200].all()
        assert not mask.mask_data[0:100, :].any()
        assert not mask.mask_data[200:, :].any()
        assert not mask.mask_data[:, 0:100].any()
        assert not mask.mask_data[:, 200:].any()

    def test_mask_bbox_boundary_conditions(self):
        """Test mask generation with edge case bounding boxes."""
        processor = SegmentationProcessor()
        frame = Frame(
            frame_id="test_001",
            timestamp=0.0,
            image_data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480
        )
        
        # Bbox at frame edge
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        detection = Detection(
            bbox=bbox,
            confidence=0.9,
            class_label="bronze statue",
            similarity_score=0.0
        )
        
        masks = processor.generate_masks([detection], frame)
        
        assert len(masks) == 1
        assert masks[0].mask_data[0:100, 0:100].all()
