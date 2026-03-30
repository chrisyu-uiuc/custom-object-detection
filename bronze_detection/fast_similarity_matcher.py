"""Optimized fast similarity matcher using batch processing and lighter model."""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


class FastSimilarityMatcher:
    """
    Optimized similarity matcher using ResNet18 (lighter) and batch processing.
    2-3x faster than ResNet50 with similar accuracy.
    """
    
    def __init__(self, device='mps'):
        """Initialize the fast similarity matcher.
        
        Args:
            device: Device to run on ('mps', 'cuda', or 'cpu')
        """
        self.device = device if torch.backends.mps.is_available() else 'cpu'
        
        # Use ResNet18 instead of ResNet50 (much faster!)
        logger.info(f"Loading ResNet18 (fast) for similarity matching on {self.device}")
        resnet = models.resnet18(pretrained=True)
        
        # Remove final FC layer
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Smaller input size for speed (224 -> 128)
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),  # Smaller = faster
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.reference_embedding = None
        logger.info("Fast similarity matcher initialized")
    
    def encode_reference_image(self, image_path: str) -> torch.Tensor:
        """Encode reference image into embedding vector.
        
        Args:
            image_path: Path to reference image
            
        Returns:
            Embedding tensor
        """
        logger.info(f"Encoding reference image: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.model(image_tensor)
            embedding = embedding.squeeze()
            embedding = embedding / embedding.norm()
        
        self.reference_embedding = embedding
        logger.info(f"Reference embedding shape: {embedding.shape}")
        return embedding
    
    def compute_batch_similarity(self, detection_images: List[np.ndarray]) -> List[float]:
        """Compute similarity for multiple detections efficiently (BATCHED).
        
        This is the key optimization - process all detections at once!
        
        Args:
            detection_images: List of cropped detection images
            
        Returns:
            List of similarity scores
        """
        if self.reference_embedding is None:
            raise ValueError("Reference image not encoded.")
        
        if not detection_images:
            return []
        
        # Prepare batch (all at once!)
        batch_tensors = []
        for det_img in detection_images:
            if det_img.dtype == np.uint8:
                image = Image.fromarray(det_img)
            else:
                image = Image.fromarray((det_img * 255).astype(np.uint8))
            
            image_tensor = self.transform(image)
            batch_tensors.append(image_tensor)
        
        batch = torch.stack(batch_tensors).to(self.device)
        
        # Process entire batch in one forward pass (FAST!)
        with torch.no_grad():
            embeddings = self.model(batch)
            embeddings = embeddings.squeeze()
            
            if len(embeddings.shape) == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        
        # Compute all similarities at once
        similarities = torch.matmul(embeddings, self.reference_embedding).cpu().numpy()
        similarities = (similarities + 1) / 2
        
        return similarities.tolist()
    
    def compute_similarity(self, detection_image: np.ndarray) -> float:
        """Compute single similarity (uses batch method internally)."""
        return self.compute_batch_similarity([detection_image])[0]


def create_fast_similarity_matcher(device='mps') -> FastSimilarityMatcher:
    """Factory function to create a fast similarity matcher."""
    return FastSimilarityMatcher(device=device)
