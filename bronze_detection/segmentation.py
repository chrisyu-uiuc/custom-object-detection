"""Segmentation processing module for instance segmentation."""

import logging
from typing import List

import numpy as np
from ultralytics.engine.results import Results

from bronze_detection.models import BoundingBox, Detection, Frame, Mask

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SegmentationProcessor:
    """Processor for generating instance segmentation masks from YOLO-E output."""

    def generate_masks(
        self,
        detections: List[Detection],
        frame: Frame,
        yolo_results: Results = None
    ) -> List[Mask]:
        """Generate instance segmentation masks from detections.
        
        Creates one mask per detection. If no detections are provided,
        returns an empty list.
        
        Args:
            detections: List of Detection objects with bounding boxes.
            frame: Video frame containing the image data.
            yolo_results: Optional YOLO results object containing segmentation masks.
            
        Returns:
            List of Mask objects, one per detection. Empty list if no detections.
        """
        # Handle empty detection case
        if not detections:
            logger.info("No detections provided, returning empty mask list")
            return []
        
        masks = []
        
        # If YOLO results with segmentation masks are provided, use them
        if yolo_results is not None and hasattr(yolo_results, 'masks') and yolo_results.masks is not None:
            # Extract masks from YOLO results
            yolo_masks = yolo_results.masks.data.cpu().numpy()
            
            # Ensure we have one mask per detection
            for i, detection in enumerate(detections):
                if i < len(yolo_masks):
                    # Get the mask for this detection
                    mask_data = yolo_masks[i]
                    
                    # Resize mask to frame dimensions if needed
                    if mask_data.shape != (frame.height, frame.width):
                        import cv2
                        mask_data = cv2.resize(
                            mask_data.astype(np.float32),
                            (frame.width, frame.height),
                            interpolation=cv2.INTER_LINEAR
                        )
                    
                    # Convert to boolean mask
                    mask_data = mask_data > 0.5
                    
                    # Align mask with bounding box
                    aligned_mask = self.align_mask_with_bbox(
                        mask_data,
                        detection.bbox
                    )
                    
                    mask = Mask(
                        mask_data=aligned_mask,
                        bbox=detection.bbox
                    )
                    masks.append(mask)
                else:
                    # Fallback: create mask from bounding box
                    mask = self._create_mask_from_bbox(detection.bbox, frame)
                    masks.append(mask)
        else:
            # No YOLO segmentation masks available, create masks from bounding boxes
            for detection in detections:
                mask = self._create_mask_from_bbox(detection.bbox, frame)
                masks.append(mask)
        
        logger.info(f"Generated {len(masks)} segmentation masks for frame {frame.frame_id}")
        return masks

    def align_mask_with_bbox(
        self,
        mask_data: np.ndarray,
        bbox: BoundingBox
    ) -> np.ndarray:
        """Ensure mask boundaries align with bounding box coordinates.
        
        Clips the mask so that all non-zero pixels fall within the
        bounding box coordinates.
        
        Args:
            mask_data: Binary mask array (H, W).
            bbox: Bounding box coordinates.
            
        Returns:
            Aligned binary mask array.
        """
        # Create a copy to avoid modifying the original
        aligned_mask = mask_data.copy()
        
        # Get mask dimensions
        height, width = aligned_mask.shape
        
        # Ensure bbox coordinates are within image bounds
        x1 = max(0, min(bbox.x1, width))
        y1 = max(0, min(bbox.y1, height))
        x2 = max(0, min(bbox.x2, width))
        y2 = max(0, min(bbox.y2, height))
        
        # Zero out pixels outside the bounding box
        # Top region (above bbox)
        if y1 > 0:
            aligned_mask[:y1, :] = False
        
        # Bottom region (below bbox)
        if y2 < height:
            aligned_mask[y2:, :] = False
        
        # Left region (left of bbox)
        if x1 > 0:
            aligned_mask[:, :x1] = False
        
        # Right region (right of bbox)
        if x2 < width:
            aligned_mask[:, x2:] = False
        
        return aligned_mask

    def _create_mask_from_bbox(
        self,
        bbox: BoundingBox,
        frame: Frame
    ) -> Mask:
        """Create a rectangular mask from a bounding box.
        
        Used as fallback when YOLO segmentation masks are not available.
        
        Args:
            bbox: Bounding box coordinates.
            frame: Video frame for dimensions.
            
        Returns:
            Mask object with rectangular mask data.
        """
        # Create empty mask
        mask_data = np.zeros((frame.height, frame.width), dtype=np.bool_)
        
        # Ensure bbox coordinates are within frame bounds
        x1 = max(0, min(bbox.x1, frame.width))
        y1 = max(0, min(bbox.y1, frame.height))
        x2 = max(0, min(bbox.x2, frame.width))
        y2 = max(0, min(bbox.y2, frame.height))
        
        # Fill the bounding box region with True
        mask_data[y1:y2, x1:x2] = True
        
        return Mask(
            mask_data=mask_data,
            bbox=bbox
        )
