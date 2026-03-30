"""Command-line interface for the bronze artifact detection system."""

import argparse
import logging
import sys
from pathlib import Path

from bronze_detection.config import DetectionConfig, ProcessingMode
from bronze_detection.errors import BronzeDetectionError
from bronze_detection.pipeline import BronzeDetectionPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_parser():
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description='Bronze Artifact Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('video', type=str, help='Path to input video file')
    parser.add_argument('--model', type=str, required=True, help='Path to YOLO-E model weights')
    
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--text', type=str, help='Text prompt for zero-shot detection')
    mode_group.add_argument('--image', type=str, help='Reference image for one-shot detection')
    
    parser.add_argument('--confidence', type=float, default=0.5, help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--nms', type=float, default=0.45, help='NMS threshold (0.0-1.0)')
    parser.add_argument('--mode', type=str, choices=['batch', 'realtime'], default='batch')
    parser.add_argument('--output', type=str, help='Output JSON file path')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    parser.add_argument('--fast', action='store_true', help='Use fast mode (2-3x speedup with ResNet18 + batch processing)')
    
    return parser


def validate_arguments(args):
    """Validate command-line arguments."""
    if not Path(args.video).exists():
        raise ValueError(f"Video file not found: {args.video}")
    if not Path(args.model).exists():
        raise ValueError(f"Model file not found: {args.model}")
    if args.image and not Path(args.image).exists():
        raise ValueError(f"Reference image not found: {args.image}")
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError(f"Confidence must be 0.0-1.0, got: {args.confidence}")
    if not 0.0 <= args.nms <= 1.0:
        raise ValueError(f"NMS must be 0.0-1.0, got: {args.nms}")


def display_results(results, backend_info):
    """Display detection results to console."""
    print("\n" + "=" * 70)
    print("DETECTION RESULTS")
    print("=" * 70)
    print(f"\n{backend_info}")
    print(f"\nProcessed {len(results)} frames")
    
    total_detections = sum(len(r.detections) for r in results)
    print(f"Total detections: {total_detections}")
    
    if total_detections == 0:
        print("\nNo bronze artifacts detected.")
        return
    
    print("\nDetailed Results:")
    print("-" * 70)
    
    for result in results:
        if result.detections:
            print(f"\nFrame: {result.frame_id} (timestamp: {result.timestamp:.2f}s)")
            print(f"Processing time: {result.processing_time:.2f}ms")
            print(f"Detections: {len(result.detections)}")
            
            for i, detection in enumerate(result.detections, 1):
                bbox = detection.bbox
                print(f"  {i}. {detection.class_label}")
                print(f"     Confidence: {detection.confidence:.3f}")
                print(f"     Box: ({bbox.x1}, {bbox.y1}) to ({bbox.x2}, {bbox.y2})")
                if detection.similarity_score > 0:
                    print(f"     Similarity: {detection.similarity_score:.3f}")
    
    print("\n" + "=" * 70)


def main(argv=None):
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        validate_arguments(args)
        
        processing_mode = ProcessingMode.BATCH if args.mode == 'batch' else ProcessingMode.REALTIME
        config = DetectionConfig(
            confidence_threshold=args.confidence,
            nms_threshold=args.nms,
            processing_mode=processing_mode
        )
        
        logger.info("Initializing detection pipeline...")
        pipeline = BronzeDetectionPipeline(model_path=args.model, config=config, fast_mode=args.fast)
        
        backend_info = pipeline.get_backend_info()
        logger.info(backend_info)
        
        logger.info(f"Processing video: {args.video}")
        results = pipeline.process_video(
            video_path=args.video,
            text_prompt=args.text,
            reference_image=args.image
        )
        
        if args.output:
            pipeline.save_results(results, args.output)
            logger.info(f"Results saved to: {args.output}")
        
        display_results(results, backend_info)
        
        return 0
        
    except BronzeDetectionError as e:
        logger.error(f"Detection error: {e}")
        return 1
    except ValueError as e:
        logger.error(f"Invalid argument: {e}")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
