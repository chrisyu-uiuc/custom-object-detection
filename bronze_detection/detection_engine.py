"""Detection engine for bronze artifact detection using YOLO-E."""

import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from bronze_detection.config import DetectionConfig
from bronze_detection.errors import InvalidPromptError, InvalidReferenceImageError, DetectionModeError
from bronze_detection.models import BoundingBox, Detection, Frame, DetectionMode
from bronze_detection.similarity_matcher import DeepSimilarityMatcher
from bronze_detection.fast_similarity_matcher import FastSimilarityMatcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def select_detection_mode(
    text_prompt: Optional[str] = None,
    reference_image: Optional[str] = None
) -> DetectionMode:
    """Select detection mode based on provided inputs.
    
    Args:
        text_prompt: Optional text prompt for zero-shot detection.
        reference_image: Optional reference image path for one-shot detection.
        
    Returns:
        DetectionMode.ZERO_SHOT if only text prompt provided.
        DetectionMode.ONE_SHOT if only reference image provided.
        
    Raises:
        DetectionModeError: If both inputs provided, neither provided, or inputs are invalid.
    """
    # Check if text prompt is provided and non-empty
    has_text = text_prompt is not None and text_prompt.strip() != ""
    
    # Check if reference image is provided and non-empty
    has_image = reference_image is not None and reference_image.strip() != ""
    
    # Both provided - ambiguous
    if has_text and has_image:
        raise DetectionModeError(
            "Cannot specify both text prompt and reference image. "
            "Please provide only one detection mode input.",
            has_text_prompt=True,
            has_reference_image=True
        )
    
    # Neither provided - missing input
    if not has_text and not has_image:
        raise DetectionModeError(
            "No detection mode specified. "
            "Please provide either a text prompt (zero-shot mode) "
            "or a reference image (one-shot mode).",
            has_text_prompt=False,
            has_reference_image=False
        )
    
    # Only text prompt provided
    if has_text:
        logger.info("Selected Zero-Shot detection mode (text-based)")
        return DetectionMode.ZERO_SHOT
    
    # Only reference image provided
    logger.info("Selected One-Shot detection mode (visual-based)")
    return DetectionMode.ONE_SHOT


class DetectionEngine:
    """Engine for object detection using YOLO-E in zero-shot and one-shot modes."""

    def __init__(self, model: YOLO, use_deep_similarity: bool = True, fast_mode: bool = False):
        """Initialize the DetectionEngine.
        
        Args:
            model: Loaded YOLO model instance.
            use_deep_similarity: Whether to use deep learning-based similarity (FaceNet-style).
            fast_mode: Use faster ResNet18 + batch processing (2-3x speedup, slightly less accurate).
        """
        self.model = model
        self.use_deep_similarity = use_deep_similarity
        self.similarity_matcher = None
        
        if use_deep_similarity:
            if fast_mode:
                logger.info("Initializing FAST similarity matcher (ResNet18 + batching)")
                self.similarity_matcher = FastSimilarityMatcher()
                logger.info("Fast similarity matcher ready (optimized for speed)")
            else:
                logger.info("Initializing deep similarity matcher (FaceNet-style)")
                self.similarity_matcher = DeepSimilarityMatcher()
                logger.info("Deep similarity matcher ready")

    def detect_with_text(
        self,
        frame: Frame,
        text_prompts: List[str],
        config: DetectionConfig
    ) -> List[Detection]:
        """Perform zero-shot detection using text prompts.
        
        Args:
            frame: Video frame to process.
            text_prompts: List of text descriptions for objects to detect.
            config: Detection configuration parameters.
            
        Returns:
            List of Detection objects with bounding boxes and confidence scores.
            
        Raises:
            InvalidPromptError: If any text prompt is empty or whitespace-only.
        """
        # Validate text prompts
        for prompt in text_prompts:
            if not prompt or prompt.strip() == "":
                raise InvalidPromptError(
                    "Text prompt cannot be empty or contain only whitespace",
                    prompt=prompt
                )
        
        detections = []
        
        # Process each text prompt
        for prompt in text_prompts:
            # Run YOLO inference with text prompt
            results = self.model.predict(
                frame.image_data,
                conf=config.confidence_threshold,
                iou=config.nms_threshold,
                verbose=False
            )
            
            # Extract detections from results
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    
                    # Get class labels if available
                    if result.boxes.cls is not None:
                        class_ids = result.boxes.cls.cpu().numpy()
                        class_labels = [
                            result.names[int(cls_id)] if result.names else prompt
                            for cls_id in class_ids
                        ]
                    else:
                        class_labels = [prompt] * len(boxes)
                    
                    # Create Detection objects
                    for box, conf, label in zip(boxes, confidences, class_labels):
                        bbox = BoundingBox(
                            x1=int(box[0]),
                            y1=int(box[1]),
                            x2=int(box[2]),
                            y2=int(box[3])
                        )
                        detection = Detection(
                            bbox=bbox,
                            confidence=float(conf),
                            class_label=label,
                            similarity_score=0.0
                        )
                        detections.append(detection)
        
        logger.info(
            f"Text-based detection found {len(detections)} objects "
            f"in frame {frame.frame_id}"
        )
        return detections

    def detect_with_image(
        self,
        frame: Frame,
        reference_image: str,
        config: DetectionConfig
    ) -> List[Detection]:
        """Perform one-shot detection using a reference image.
        
        Args:
            frame: Video frame to process.
            reference_image: Path to reference image file.
            config: Detection configuration parameters.
            
        Returns:
            List of Detection objects with bounding boxes and similarity scores.
            
        Raises:
            InvalidReferenceImageError: If reference image is invalid or corrupted.
        """
        # Validate and load reference image
        ref_img = self._load_reference_image(reference_image)
        
        # Encode reference image with deep similarity matcher if enabled
        if self.use_deep_similarity and self.similarity_matcher is not None:
            if not hasattr(self, '_reference_encoded') or self._reference_encoded != reference_image:
                logger.info("Encoding reference image with deep similarity matcher")
                self.similarity_matcher.encode_reference_image(reference_image)
                self._reference_encoded = reference_image
        
        # Run YOLO inference on the frame
        results = self.model.predict(
            frame.image_data,
            conf=config.confidence_threshold,
            iou=config.nms_threshold,
            verbose=False
        )
        
        detections = []
        
        # Extract detections and compute similarity scores
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                
                # Get class labels if available
                if result.boxes.cls is not None:
                    class_ids = result.boxes.cls.cpu().numpy()
                    class_labels = [
                        result.names[int(cls_id)] if result.names else "object"
                        for cls_id in class_ids
                    ]
                else:
                    class_labels = ["object"] * len(boxes)
                
                # Extract all detected regions first (for batch processing)
                detected_regions = []
                bboxes = []
                for box in boxes:
                    bbox = BoundingBox(
                        x1=int(box[0]),
                        y1=int(box[1]),
                        x2=int(box[2]),
                        y2=int(box[3])
                    )
                    bboxes.append(bbox)
                    detected_region = frame.image_data[bbox.y1:bbox.y2, bbox.x1:bbox.x2]
                    detected_regions.append(detected_region)
                
                # Compute similarities in batch (MUCH FASTER!)
                if self.use_deep_similarity and self.similarity_matcher is not None:
                    similarities = self.similarity_matcher.compute_batch_similarity(detected_regions)
                else:
                    # Fallback to individual computation
                    similarities = [
                        self.compute_visual_similarity(ref_img, region)
                        for region in detected_regions
                    ]
                
                # Create Detection objects
                for bbox, conf, label, similarity in zip(bboxes, confidences, class_labels, similarities):
                    # Relabel as "bronze_head" if similarity is high
                    if similarity >= 0.5:
                        label = "bronze_head"
                    
                    detection = Detection(
                        bbox=bbox,
                        confidence=float(conf),
                        class_label=label,
                        similarity_score=similarity
                    )
                    detections.append(detection)
        
        logger.info(
            f"Visual-based detection found {len(detections)} objects "
            f"in frame {frame.frame_id}"
        )
        return detections

    def _load_reference_image(self, image_path: str) -> np.ndarray:
        """Load and validate a reference image.
        
        Args:
            image_path: Path to the reference image file.
            
        Returns:
            Loaded image as numpy array.
            
        Raises:
            InvalidReferenceImageError: If image is invalid or corrupted.
        """
        # Check if file exists
        img_file = Path(image_path)
        if not img_file.exists():
            raise InvalidReferenceImageError(
                f"Reference image not found",
                image_path=image_path,
                reason="File does not exist"
            )
        
        # Check file format
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp'}
        if img_file.suffix.lower() not in supported_formats:
            raise InvalidReferenceImageError(
                f"Unsupported image format",
                image_path=image_path,
                reason=f"Format {img_file.suffix} not supported. Supported: {', '.join(supported_formats)}"
            )
        
        try:
            # Try loading with PIL first
            pil_img = Image.open(image_path)
            pil_img.verify()  # Verify image integrity
            
            # Reload after verify (verify closes the file)
            pil_img = Image.open(image_path)
            img_array = np.array(pil_img)
            
            # Convert to RGB if needed
            if len(img_array.shape) == 2:  # Grayscale
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            elif img_array.shape[2] == 4:  # RGBA
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            
            return img_array
            
        except InvalidReferenceImageError:
            # Re-raise our custom error
            raise
        except Exception as e:
            raise InvalidReferenceImageError(
                f"Failed to load reference image",
                image_path=image_path,
                reason=f"Image may be corrupted or invalid: {str(e)}"
            )

    def compute_visual_similarity(
        self,
        reference: np.ndarray,
        candidate: np.ndarray
    ) -> float:
        """Compute visual similarity between reference and candidate images.
        
        Uses histogram-based comparison and structural similarity.
        
        Args:
            reference: Reference image as numpy array.
            candidate: Candidate image region as numpy array.
            
        Returns:
            Similarity score between 0.0 and 1.0.
        """
        # Handle empty or invalid regions
        if candidate.size == 0 or reference.size == 0:
            return 0.0
        
        try:
            # Resize candidate to match reference dimensions for comparison
            ref_h, ref_w = reference.shape[:2]
            cand_resized = cv2.resize(candidate, (ref_w, ref_h))
            
            # Convert to same color space if needed
            if len(reference.shape) == 2:
                reference = cv2.cvtColor(reference, cv2.COLOR_GRAY2RGB)
            if len(cand_resized.shape) == 2:
                cand_resized = cv2.cvtColor(cand_resized, cv2.COLOR_GRAY2RGB)
            
            # Compute histogram similarity for each channel
            similarity_scores = []
            for i in range(3):  # RGB channels
                ref_hist = cv2.calcHist(
                    [reference], [i], None, [256], [0, 256]
                )
                cand_hist = cv2.calcHist(
                    [cand_resized], [i], None, [256], [0, 256]
                )
                
                # Normalize histograms
                ref_hist = cv2.normalize(ref_hist, ref_hist).flatten()
                cand_hist = cv2.normalize(cand_hist, cand_hist).flatten()
                
                # Compute correlation
                correlation = cv2.compareHist(
                    ref_hist, cand_hist, cv2.HISTCMP_CORREL
                )
                similarity_scores.append(correlation)
            
            # Average similarity across channels
            avg_similarity = np.mean(similarity_scores)
            
            # Ensure result is in [0, 1] range
            return float(np.clip(avg_similarity, 0.0, 1.0))
            
        except Exception as e:
            logger.warning(f"Error computing visual similarity: {str(e)}")
            return 0.0
