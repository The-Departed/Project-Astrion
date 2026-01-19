"""
Spatial validation for scene graph triplets.
"""

from typing import List, Optional
from .refinement_config import IOU_THRESHOLD

class SpatialValidator:
    """
    Validates spatial relationships between bounding boxes.
    """

    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        """
        Computes Intersection Over Union (IoU) for two bounding boxes.
        Bbox format: [x1, y1, x2, y2]
        """
        # Intersection
        xi1 = max(bbox1[0], bbox2[0])
        yi1 = max(bbox1[1], bbox2[1])
        xi2 = min(bbox1[2], bbox2[2])
        yi2 = min(bbox1[3], bbox2[3])
        
        inter_width = max(0, xi2 - xi1)
        inter_height = max(0, yi2 - yi1)
        inter_area = inter_width * inter_height
        
        # Areas
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        # Avoid division by zero
        union_area = area1 + area2 - inter_area
        if union_area == 0:
            return 0.0
            
        return inter_area / union_area

    def is_redundant(self, bbox_subject: List[float], bbox_object: List[float]) -> bool:
        """
        Checks if the subject and object are essentially the same entity 
        based on extreme spatial overlap.
        """
        iou = self.calculate_iou(bbox_subject, bbox_object)
        return iou > IOU_THRESHOLD

    def validate_spatial_relation(self, 
                                 predicate: str, 
                                 bbox_subject: List[float], 
                                 bbox_object: List[float]) -> bool:
        """
        Validates if the predicate is spatially plausible given the bboxes.
        Example: 'inside' should have high intersection area relative to subject.
        """
        # Placeholder for more complex rules
        # For now, we assume if they exist and are not perfectly identical for a 
        # non-identity relation, they might be valid.
        
        iou = self.calculate_iou(bbox_subject, bbox_object)
        
        # If IoU is very low and predicate is 'in', 'on', or 'at', it might be suspicious
        # but let's be conservative as per instructions.
        return True
