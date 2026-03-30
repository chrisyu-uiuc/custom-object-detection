"""Enhanced similarity matching using deep features for better one-shot detection."""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class DeepSimilarityMatcher:
    """
    FaceNet-style similarity matcher using ResNet embeddings.
    Provides much better similarity scores than basic YOLO comparison.
    """
    
    def __init__(self, device='mps'):
        """Initialize the similarity matcher with a pre-trained ResNet model.
        
        Args:
            device: Device to run on ('mps', 'cuda', or 'cpu')
        """
        self.device = device if torch.backends.mps.is_available() else 'cpu'
        
        # Load pre-trained ResNet50 and remove final classification layer
        logger.info(f"Loading ResNet50 for similarity matching on {self.device}")
        resnet = models.resnet50(pretrained=True)
        
        # Remove the final FC layer to get embeddings
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Standard ImageNet normalization
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.reference_embedding = None
        logger.info("Similarity matcher initialized successfully")
    
    def encode_reference_image(self, image_path: str) -> torch.Tensor:
        """Encode reference image into embedding vector.
        
        Args:
            image_path: Path to reference image
            
        Returns:
            Embedding tensor
        """
        logger.info(f"Encoding reference image: {image_path}")
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get embedding
        with torch.no_grad():
            embedding = self.model(image_tensor)
            embedding = embedding.squeeze()
            # Normalize for cosine similarity
            embedding = embedding / embedding.norm()
        
        self.reference_embedding = embedding
        logger.info(f"Reference embedding shape: {embedding.shape}")
        return embedding
    
    def compute_similarity(self, detection_image: np.ndarray) -> float:
        """Compute similarity between detection and reference image.
        
        Args:
            detection_image: Cropped detection image (numpy array)
            
        Returns:
            Similarity score (0.0 to 1.0)
        """
        if self.reference_embedding is None:
            raise ValueError("Reference image not encoded. Call encode_reference_image() first.")
        
        # Convert numpy array to PIL Image
        if detection_image.dtype == np.uint8:
            image = Image.fromarray(detection_image)
        else:
            image = Image.fromarray((detection_image * 255).astype(np.uint8))
        
        # Preprocess
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get embedding
        with torch.no_grad():
            embedding = self.model(image_tensor)
            embedding = embedding.squeeze()
            # Normalize
            embedding = embedding / embedding.norm()
        
        # Compute cosine similarity
        similarity = torch.dot(self.reference_embedding, embedding).item()
        
        # Convert from [-1, 1] to [0, 1]
        similarity = (similarity + 1) / 2
        
        return similarity
    
    def compute_batch_similarity(self, detection_images: List[np.ndarray]) -> List[float]:
        """Compute similarity for multiple detections efficiently.
        
        Args:
            detection_images: List of cropped detection images
            
        Returns:
            List of similarity scores
        """
        if self.reference_embedding is None:
            raise ValueError("Reference image not encoded. Call encode_reference_image() first.")
        
        if not detection_images:
            return []
        
        # Prepare batch
        batch_tensors = []
        for det_img in detection_images:
            if det_img.dtype == np.uint8:
                image = Image.fromarray(det_img)
            else:
                image = Image.fromarray((det_img * 255).astype(np.uint8))
            
            image_tensor = self.transform(image)
            batch_tensors.append(image_tensor)
        
        batch = torch.stack(batch_tensors).to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            embeddings = self.model(batch)
            embeddings = embeddings.squeeze()
            
            # Normalize
            if len(embeddings.shape) == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        
        # Compute similarities
        similarities = torch.matmul(embeddings, self.reference_embedding).cpu().numpy()
        
        # Convert from [-1, 1] to [0, 1]
        similarities = (similarities + 1) / 2
        
        return similarities.tolist()


def create_similarity_matcher(device='mps') -> DeepSimilarityMatcher:
    """Factory function to create a similarity matcher.
    
    Args:
        device: Device to run on
        
    Returns:
        Initialized DeepSimilarityMatcher
    """
    return DeepSimilarityMatcher(device=device)
