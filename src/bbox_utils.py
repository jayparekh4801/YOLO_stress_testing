"""
Bounding Box Utilities Module

This module provides centralized bounding box format conversion and utilities.
All internal processing uses xyxyxyxy format as the standard.

Supported formats:
- xywh: [x_center, y_center, width, height]
- xyxy: [x1, y1, x2, y2] (top-left, bottom-right)
- xyxyxyxy: [x1, y1, x2, y2, x3, y3, x4, y4] (oriented bounding box)
"""

import numpy as np
from shapely.geometry import Polygon
from typing import List
import logging

logger = logging.getLogger(__name__)

def normalize_bbox_to_xyxyxyxy(coords: List[float], bbox_format: str) -> List[float]:
    """
    Convert any bbox format to standard xyxyxyxy format.
    
    Args:
        coords: Bounding box coordinates
        bbox_format: Format type ("xywh", "xyxy", "xyxyxyxy")
        
    Returns:
        List[float]: Coordinates in xyxyxyxy format [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    if bbox_format == "xywh":
        # x_center, y_center, width, height -> xyxyxyxy
        x_center, y_center, width, height = coords
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center - height / 2
        x3 = x_center + width / 2
        y3 = y_center + height / 2
        x4 = x_center - width / 2
        y4 = y_center + height / 2
        return [x1, y1, x2, y2, x3, y3, x4, y4]
    elif bbox_format == "xyxy":
        # x1, y1, x2, y2 (top-left, bottom-right) -> xyxyxyxy
        x1, y1, x2, y2 = coords
        return [x1, y1, x2, y1, x2, y2, x1, y2]
    elif bbox_format == "xyxyxyxy":
        # Already in target format
        return coords
    else:
        raise ValueError(f"Unsupported bbox_format: {bbox_format}")

def parse_annotation_line(line: str, bbox_format: str) -> tuple:
    """
    Parse annotation line and return normalized coordinates.
    
    Args:
        line: Annotation line from file
        bbox_format: Input format ("xywh", "xyxy", "xyxyxyxy")
        
    Returns:
        tuple: (class_id, normalized_coords_xyxyxyxy, confidence)
    """
    parts = line.strip().split()
    class_id = parts[0]
    
    if bbox_format == "xywh":
        coords = [float(part) for part in parts[1:5]]
        confidence = float(parts[5]) if len(parts) > 5 else 1.0
    elif bbox_format == "xyxy":
        coords = [float(part) for part in parts[1:5]]
        confidence = float(parts[5]) if len(parts) > 5 else 1.0
    elif bbox_format == "xyxyxyxy":
        coords = [float(part) for part in parts[1:9]]
        confidence = float(parts[9]) if len(parts) > 9 else 1.0
    else:
        raise ValueError(f"Unsupported bbox_format: {bbox_format}")
    
    # Convert to standard xyxyxyxy format
    normalized_coords = normalize_bbox_to_xyxyxyxy(coords, bbox_format)
    
    return class_id, normalized_coords, confidence

def get_bbox_polygon(coords: List[float]) -> Polygon:
    """
    Create Shapely Polygon from xyxyxyxy coordinates.
    
    Args:
        coords: Coordinates in xyxyxyxy format
        
    Returns:
        Polygon: Shapely polygon object
    """
    return Polygon([(coords[i], coords[i + 1]) for i in range(0, 8, 2)])

def calculate_bbox_overlap(bbox1: List[float], bbox2: List[float], threshold: float = 0.75) -> bool:
    """
    Check if bbox1 significantly overlaps with bbox2.
    
    Args:
        bbox1: First bounding box in xyxyxyxy format
        bbox2: Second bounding box in xyxyxyxy format
        threshold: Overlap threshold (default 0.75)
        
    Returns:
        bool: True if overlap exceeds threshold
    """
    try:
        poly1 = get_bbox_polygon(bbox1)
        poly2 = get_bbox_polygon(bbox2)
        
        intersection_area = poly1.intersection(poly2).area
        bbox1_area = poly1.area
        
        if bbox1_area > 0:
            overlap_ratio = intersection_area / bbox1_area
            return overlap_ratio >= threshold
        return False
    except Exception as e:
        logger.warning(f"Error calculating bbox overlap: {e}")
        return False

def read_annotations(annotation_path: str, bbox_format: str) -> List[List]:
    """
    Read and parse annotation file with format conversion.
    
    Args:
        annotation_path: Path to annotation file
        bbox_format: Input format ("xywh", "xyxy", "xyxyxyxy")
        
    Returns:
        List[List]: Annotations as [class_id, *normalized_coords_xyxyxyxy]
    """
    annotations = []
    try:
        with open(annotation_path, 'r') as file:
            for line in file:
                if line.strip():
                    class_id, coords, confidence = parse_annotation_line(line, bbox_format)
                    annotations.append([int(class_id)] + coords)
        return annotations
    except Exception as e:
        logger.error(f"Error reading annotation file {annotation_path}: {e}")
        return []