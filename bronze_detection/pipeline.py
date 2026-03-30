"""Main detection pipeline for bronze artifact detection system."""

import logging
import time
from pathlib import Path
from typing import List, Optional, Iterator

from bronze_detection.config import DetectionConfig
from bronze_detection.detection_engine import DetectionEngine, select_detection_mode
from bronze_detection.errors import (
    BronzeDetectionError,
    FrameExtractionError,
    SegmentationError
)
from bronze_detection.frame_extractor import FrameExtractor
from bronze_detection.model_manager import ModelManager
from bronze_detection.models import (
    DetectionMode,
    DetectionResult,
    Frame,
    ProcessingMode
)
from bronze_detection.result_formatter import ResultFormatter
from bronze_detection.segmentation import SegmentationProcessor
from bronze_detection.video_input import VideoInputHandler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BronzeDetectionPipeline:
    """Main pipeline for bronze artifact detection in video files."""
    
    def __init__(
        self,
        model_path: str,
        config: Optional[DetectionConfig] = None,
        fast_mode: bool = False
    ):
        """Initialize the detection pipeline.
        
        Args:
            model_path: Path to the YOLO-E model weights file.
            config: Detection configuration. If None, uses default configuration.
            fast_mode: Use fast similarity matching (2-3x speedup, slightly less accurate).
        """
        self.config = config or DetectionConfig()
        self.fast_mode = fast_mode
        
        # Initialize components
        logger.info("Initializing Bronze Detection Pipeline")
        
        # Load model
        self.model_manager = ModelManager()
        self.model = self.model_manager.load_model(model_path)
        
        # Initialize pipeline components
        self.video_handler = VideoInputHandler()
        self.frame_extractor = FrameExtractor()
        self.detection_engine = DetectionEngine(self.model, fast_mode=self.fast_mode)
        self.segmentation_processor = SegmentationProcessor()
        self.result_formatter = ResultFormatter()
        
        logger.info(
            f"Pipeline initialized with backend: {self.model_manager.get_backend().value}"
        )
    
    def process_video(
        self,
        video_path: str,
        text_prompt: Optional[str] = None,
        reference_image: Optional[str] = None
    ) -> List[DetectionResult]:
        """Process a video file and detect bronze artifacts.
        
        This is the main entry point for the detection pipeline. It:
        1. Selects detection mode based on inputs
        2. Opens and validates the video file
        3. Extracts frames based on processing mode
        4. Runs detection on each frame
        5. Generates segmentation masks
        6. Formats and returns results
        
        Args:
            video_path: Path to the video file to process.
            text_prompt: Optional text prompt for zero-shot detection.
            reference_image: Optional reference image path for one-shot detection.
            
        Returns:
            List of DetectionResult objects, one per processed frame.
            
        Raises:
            DetectionModeError: If mode selection is ambiguous or missing.
            FileNotFoundError: If video or reference image file not found.
            CorruptedVideoError: If video file is corrupted.
            Various other errors from pipeline stages.
        """
        try:
            # Step 1: Select detection mode
            detection_mode = select_detection_mode(text_prompt, reference_image)
            logger.info(f"Processing video in {detection_mode.value} mode")
            
            # Step 2: Open and validate video
            if not self.video_handler.validate_format(video_path):
                logger.warning(
                    f"Video format may not be supported: {Path(video_path).suffix}"
                )
            
            video_stream = self.video_handler.open_video(video_path)
            metadata = self.video_handler.get_video_metadata(video_stream)
            logger.info(
                f"Video opened: {metadata.width}x{metadata.height}, "
                f"{metadata.frame_rate:.2f} fps, {metadata.total_frames} frames"
            )
            
            # Step 3: Process frames
            results = []
            
            try:
                if self.config.processing_mode == ProcessingMode.BATCH:
                    results = self._process_batch_mode(
                        video_stream,
                        detection_mode,
                        text_prompt,
                        reference_image
                    )
                else:  # REALTIME mode
                    results = self._process_realtime_mode(
                        video_stream,
                        detection_mode,
                        text_prompt,
                        reference_image
                    )
            finally:
                # Always release video resources
                video_stream.release()
            
            logger.info(
                f"Pipeline completed: processed {len(results)} frames, "
                f"found {sum(len(r.detections) for r in results)} total detections"
            )
            
            return results
            
        except BronzeDetectionError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            # Wrap unexpected errors
            logger.error(f"Unexpected error in pipeline: {str(e)}")
            raise BronzeDetectionError(
                f"Pipeline processing failed: {str(e)}",
                error_type="PipelineError",
                context={"video_path": video_path}
            ) from e
    
    def _process_batch_mode(
        self,
        video_stream,
        detection_mode: DetectionMode,
        text_prompt: Optional[str],
        reference_image: Optional[str]
    ) -> List[DetectionResult]:
        """Process video in batch mode (all frames).
        
        Args:
            video_stream: Opened video stream.
            detection_mode: Selected detection mode.
            text_prompt: Text prompt for zero-shot mode.
            reference_image: Reference image for one-shot mode.
            
        Returns:
            List of DetectionResult objects.
        """
        logger.info("Processing in BATCH mode (all frames)")
        results = []
        
        for frame in self.frame_extractor.extract_frames(
            video_stream,
            ProcessingMode.BATCH
        ):
            try:
                result = self._process_single_frame(
                    frame,
                    detection_mode,
                    text_prompt,
                    reference_image
                )
                results.append(result)
            except Exception as e:
                logger.error(
                    f"Error processing frame {frame.frame_id}: {str(e)}"
                )
                # In batch mode, continue processing other frames
                continue
        
        return results
    
    def _process_realtime_mode(
        self,
        video_stream,
        detection_mode: DetectionMode,
        text_prompt: Optional[str],
        reference_image: Optional[str]
    ) -> List[DetectionResult]:
        """Process video in realtime mode (may skip frames).
        
        Args:
            video_stream: Opened video stream.
            detection_mode: Selected detection mode.
            text_prompt: Text prompt for zero-shot mode.
            reference_image: Reference image for one-shot mode.
            
        Returns:
            List of DetectionResult objects.
        """
        logger.info("Processing in REALTIME mode (may skip frames if lagging)")
        results = []
        
        for frame in self.frame_extractor.extract_frames(
            video_stream,
            ProcessingMode.REALTIME
        ):
            try:
                result = self._process_single_frame(
                    frame,
                    detection_mode,
                    text_prompt,
                    reference_image
                )
                results.append(result)
            except Exception as e:
                logger.error(
                    f"Error processing frame {frame.frame_id}: {str(e)}"
                )
                # In realtime mode, continue to next frame
                continue
        
        return results
    
    def _process_single_frame(
        self,
        frame: Frame,
        detection_mode: DetectionMode,
        text_prompt: Optional[str],
        reference_image: Optional[str]
    ) -> DetectionResult:
        """Process a single frame through the detection pipeline.
        
        Args:
            frame: Frame to process.
            detection_mode: Detection mode to use.
            text_prompt: Text prompt for zero-shot mode.
            reference_image: Reference image for one-shot mode.
            
        Returns:
            DetectionResult for this frame.
        """
        start_time = time.time()
        
        try:
            # Step 1: Run detection
            if detection_mode == DetectionMode.ZERO_SHOT:
                # Convert single prompt to list if needed
                prompts = [text_prompt] if text_prompt else []
                detections = self.detection_engine.detect_with_text(
                    frame,
                    prompts,
                    self.config
                )
            else:  # ONE_SHOT mode
                detections = self.detection_engine.detect_with_image(
                    frame,
                    reference_image,
                    self.config
                )
            
            # Step 2: Generate segmentation masks
            try:
                masks = self.segmentation_processor.generate_masks(
                    detections,
                    frame
                )
            except Exception as e:
                raise SegmentationError(
                    f"Failed to generate segmentation masks",
                    frame_number=int(frame.frame_id.split('_')[-1])
                ) from e
            
            # Step 3: Format results
            processing_time = (time.time() - start_time) * 1000  # Convert to ms
            result = self.result_formatter.format_results(
                detections,
                masks,
                frame.frame_id,
                frame.timestamp,
                processing_time
            )
            
            return result
            
        except BronzeDetectionError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            # Wrap unexpected errors with frame context
            raise FrameExtractionError(
                f"Failed to process frame: {str(e)}",
                frame_number=int(frame.frame_id.split('_')[-1])
            ) from e
    
    def get_backend_info(self) -> str:
        """Get information about the active backend.
        
        Returns:
            String describing the active backend (MPS or CPU).
        """
        backend = self.model_manager.get_backend()
        if backend:
            return f"Active backend: {backend.value.upper()}"
        return "Backend not initialized"
    
    def save_results(
        self,
        results: List[DetectionResult],
        output_path: str
    ) -> None:
        """Save detection results to a JSON file.
        
        Args:
            results: List of DetectionResult objects to save.
            output_path: Path where JSON file should be saved.
        """
        json_str = self.result_formatter.serialize_to_json(results)
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write(json_str)
        
        logger.info(f"Results saved to: {output_path}")
