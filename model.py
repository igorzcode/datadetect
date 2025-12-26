"""
Feature extraction and object matching using MobileNetV3-Small.
Optimized for real-time performance with grid-based detection.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from config import INPUT_SIZE, DEFAULT_THRESHOLD, NMS_THRESHOLD


class ObjectMatcher:
    """
    Lightweight object detection via embedding comparison.
    Uses MobileNetV3-Small as feature extractor with grid-based search.
    """

    def __init__(self):
        # Load pretrained model
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.model = mobilenet_v3_small(weights=weights)

        # Remove classifier, keep feature extractor
        self.model.classifier = torch.nn.Identity()
        self.model.eval()

        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Template embedding (averaged from reference images)
        self.template: torch.Tensor | None = None
        self.threshold = DEFAULT_THRESHOLD

        # Grid settings for fast detection
        self.grid_rows = 3
        self.grid_cols = 4

        # Cache for batch processing
        self._batch_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def load_reference_images(self, image_paths: list[str]) -> bool:
        """
        Load 3 reference images and compute averaged embedding.
        Returns True if successful.
        """
        if len(image_paths) != 3:
            print(f"Need exactly 3 images, got {len(image_paths)}")
            return False

        embeddings = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                print(f"Failed to load: {path}")
                return False

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            emb = self._extract_embedding(img_rgb)
            embeddings.append(emb)

        # Average and normalize
        self.template = torch.stack(embeddings).mean(dim=0)
        self.template = F.normalize(self.template, dim=0)
        print(f"Loaded {len(image_paths)} reference images")
        return True

    def _extract_embedding(self, img_rgb: np.ndarray) -> torch.Tensor:
        """Extract normalized embedding from RGB image."""
        tensor = self.transform(img_rgb).unsqueeze(0)
        with torch.no_grad():
            emb = self.model(tensor).squeeze()
        return F.normalize(emb, dim=0)

    def _extract_embeddings_batch(self, images: list[np.ndarray]) -> torch.Tensor:
        """Extract embeddings from multiple images in a single batch."""
        # Resize all images to INPUT_SIZE
        resized = []
        for img in images:
            img_resized = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
            tensor = self._batch_transform(img_resized)
            resized.append(tensor)

        batch = torch.stack(resized)
        with torch.no_grad():
            embeddings = self.model(batch)
        return F.normalize(embeddings, dim=1)

    def _cosine_similarity_batch(self, embeddings: torch.Tensor) -> np.ndarray:
        """Compute cosine similarity between embeddings and template."""
        if self.template is None:
            return np.zeros(len(embeddings))
        # template: (576,) embeddings: (N, 576)
        sims = torch.mv(embeddings, self.template)
        return sims.numpy()

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """
        Detect object in frame using grid-based search.
        Returns list of (x, y, w, h, confidence) detections.
        """
        if self.template is None:
            return []

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        # Generate grid cells + multi-scale overlapping regions
        regions = []
        coords = []  # (x, y, w, h) for each region

        cell_h = h // self.grid_rows
        cell_w = w // self.grid_cols

        # Standard grid cells
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                y1 = row * cell_h
                x1 = col * cell_w
                y2 = min((row + 1) * cell_h, h)
                x2 = min((col + 1) * cell_w, w)

                region = frame_rgb[y1:y2, x1:x2]
                regions.append(region)
                coords.append((x1, y1, x2 - x1, y2 - y1))

        # Add 2x2 merged cells for larger objects
        for row in range(self.grid_rows - 1):
            for col in range(self.grid_cols - 1):
                y1 = row * cell_h
                x1 = col * cell_w
                y2 = min((row + 2) * cell_h, h)
                x2 = min((col + 2) * cell_w, w)

                region = frame_rgb[y1:y2, x1:x2]
                regions.append(region)
                coords.append((x1, y1, x2 - x1, y2 - y1))

        # Add center region (often where object is)
        center_y = h // 4
        center_x = w // 4
        center_region = frame_rgb[center_y:center_y + h // 2, center_x:center_x + w // 2]
        regions.append(center_region)
        coords.append((center_x, center_y, w // 2, h // 2))

        # Batch process all regions
        embeddings = self._extract_embeddings_batch(regions)
        similarities = self._cosine_similarity_batch(embeddings)

        # Collect detections above threshold
        detections = []
        for i, sim in enumerate(similarities):
            if sim >= self.threshold:
                x, y, rw, rh = coords[i]
                detections.append((x, y, rw, rh, float(sim)))

        # Non-maximum suppression
        return self._nms(detections)

    def _nms(self, detections: list) -> list:
        """Apply non-maximum suppression to remove overlapping boxes."""
        if not detections:
            return []

        # Sort by confidence (descending)
        detections = sorted(detections, key=lambda d: d[4], reverse=True)
        kept = []

        while detections:
            best = detections.pop(0)
            kept.append(best)

            # Remove boxes with high IoU
            detections = [
                d for d in detections
                if self._iou(best, d) < NMS_THRESHOLD
            ]

        return kept

    def _iou(self, box1: tuple, box2: tuple) -> float:
        """Compute intersection-over-union of two boxes."""
        x1, y1, w1, h1, _ = box1
        x2, y2, w2, h2, _ = box2

        # Intersection
        xi = max(x1, x2)
        yi = max(y1, y2)
        wi = max(0, min(x1 + w1, x2 + w2) - xi)
        hi = max(0, min(y1 + h1, y2 + h2) - yi)
        intersection = wi * hi

        # Union
        union = w1 * h1 + w2 * h2 - intersection
        return intersection / union if union > 0 else 0

    def reset(self):
        """Clear the learned object template."""
        self.template = None
        print("Object template reset")

    def adjust_threshold(self, delta: float):
        """Adjust detection threshold."""
        from config import THRESHOLD_MIN, THRESHOLD_MAX
        self.threshold = max(THRESHOLD_MIN, min(THRESHOLD_MAX, self.threshold + delta))
        print(f"Threshold: {self.threshold:.2f}")
