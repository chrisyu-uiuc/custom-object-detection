"""Result formatting and serialization for detection results."""

import json
from typing import List, Dict, Any
import numpy as np
from bronze_detection.models import DetectionResult, Detection, Mask, BoundingBox


class ResultFormatter:
    """Formats and serializes detection results."""
    
    @staticmethod
    def format_results(
        detections: List[Detection],
        masks: List[Mask],
        frame_id: str,
        timestamp: float,
        processing_time: float = 0.0
    ) -> DetectionResult:
        """
        Format detection results into a structured DetectionResult object.
        
        Args:
            detections: List of Detection objects
            masks: List of Mask objects (should match detections length)
            frame_id: Unique identifier for the frame
            timestamp: Frame timestamp in seconds
            processing_time: Time taken to process frame in milliseconds
            
        Returns:
            DetectionResult object with all required fields
            
        Raises:
            ValueError: If detections and masks lists have different lengths
        """
        if len(detections) != len(masks):
            raise ValueError(
                f"Number of detections ({len(detections)}) must match "
                f"number of masks ({len(masks)})"
            )
        
        return DetectionResult(
            frame_id=frame_id,
            timestamp=timestamp,
            detections=detections,
            masks=masks,
            processing_time=processing_time
        )
    
    @staticmethod
    def serialize_to_json(results: List[DetectionResult]) -> str:
        """
        Serialize detection results to JSON format.
        
        Args:
            results: List of DetectionResult objects
            
        Returns:
            JSON string representation of results
        """
        serialized_results = []
        
        for result in results:
            serialized_detections = []
            for detection in result.detections:
                serialized_detections.append({
                    "bbox": {
                        "x1": detection.bbox.x1,
                        "y1": detection.bbox.y1,
                        "x2": detection.bbox.x2,
                        "y2": detection.bbox.y2
                    },
                    "confidence": detection.confidence,
                    "class_label": detection.class_label,
                    "similarity_score": detection.similarity_score
                })
            
            serialized_masks = []
            for mask in result.masks:
                serialized_masks.append({
                    "mask_data": mask.mask_data.tolist(),
                    "bbox": {
                        "x1": mask.bbox.x1,
                        "y1": mask.bbox.y1,
                        "x2": mask.bbox.x2,
                        "y2": mask.bbox.y2
                    }
                })
            
            serialized_results.append({
                "frame_id": result.frame_id,
                "timestamp": result.timestamp,
                "detections": serialized_detections,
                "masks": serialized_masks,
                "processing_time": result.processing_time
            })
        
        return json.dumps(serialized_results, indent=2)
    
    @staticmethod
    def deserialize_from_json(json_str: str) -> List[DetectionResult]:
        """
        Deserialize detection results from JSON format.
        
        Args:
            json_str: JSON string representation of results
            
        Returns:
            List of DetectionResult objects
            
        Raises:
            ValueError: If JSON is invalid or missing required fields
        """
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")
        
        if not isinstance(data, list):
            raise ValueError("JSON must contain a list of results")
        
        results = []
        
        for item in data:
            # Validate required fields
            required_fields = ["frame_id", "timestamp", "detections", "masks", "processing_time"]
            for field in required_fields:
                if field not in item:
                    raise ValueError(f"Missing required field: {field}")
            
            # Deserialize detections
            detections = []
            for det in item["detections"]:
                bbox = BoundingBox(
                    x1=det["bbox"]["x1"],
                    y1=det["bbox"]["y1"],
                    x2=det["bbox"]["x2"],
                    y2=det["bbox"]["y2"]
                )
                detections.append(Detection(
                    bbox=bbox,
                    confidence=det["confidence"],
                    class_label=det["class_label"],
                    similarity_score=det.get("similarity_score", 0.0)
                ))
            
            # Deserialize masks
            masks = []
            for mask_data in item["masks"]:
                bbox = BoundingBox(
                    x1=mask_data["bbox"]["x1"],
                    y1=mask_data["bbox"]["y1"],
                    x2=mask_data["bbox"]["x2"],
                    y2=mask_data["bbox"]["y2"]
                )
                masks.append(Mask(
                    mask_data=np.array(mask_data["mask_data"], dtype=bool),
                    bbox=bbox
                ))
            
            results.append(DetectionResult(
                frame_id=item["frame_id"],
                timestamp=item["timestamp"],
                detections=detections,
                masks=masks,
                processing_time=item["processing_time"]
            ))
        
        return results
