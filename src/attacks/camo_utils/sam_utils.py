import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor
import logging

# Create a logger
logger = logging.getLogger(__name__)

def initialize_sam(sam_checkpoint, model_type, device):
    """
    Initialize the Segment Anything Model (SAM).
    
    Args:
        sam_checkpoint: Path to the SAM checkpoint file
        model_type: SAM model type (e.g., 'vit_h')
        device: Device to run the model on ('cuda' or 'cpu')
        
    Returns:
        SamPredictor: Initialized SAM predictor
    """
    logger.info(f"Initializing SAM with model type {model_type} on {device}")
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    return SamPredictor(sam)

def parse_line(line, bbox_format="xyxyxyxy"):
    """
    Parse a single annotation line with format conversion to xyxyxyxy.
    
    Args:
        line: A string containing the annotation 
        bbox_format: Input format ("xywh", "xyxy", "xyxyxyxy")
        
    Returns:
        tuple: (class_id, coordinates array in xyxyxyxy format, confidence)
    """
    from src.bbox_utils import parse_annotation_line
    class_id, coords, confidence = parse_annotation_line(line, bbox_format)
    return int(class_id), np.array(coords).reshape((-1, 2)), confidence

def generate_mask_for_annotation(predictor, image, annotation):
    """
    Generate a mask for a single annotation using SAM.
    
    Args:
        predictor: SAM predictor
        image: Input image
        annotation: A string containing the annotation
        
    Returns:
        numpy.ndarray: Boolean mask
    """
    class_id, coords, _ = parse_line(annotation)
    
    original_height, original_width, _ = image.shape
    points = np.int32(coords * [[original_width, original_height]])
    rect = cv2.boundingRect(points)
    x, y, w, h = rect
    
    # Calculate center point for prompt
    center_point = np.array([[x + w // 2, y + h // 2]])
    
    predictor.set_image(image)
    masks, _, _ = predictor.predict(
        point_coords=center_point,
        point_labels=np.array([1]),  # 1 indicates foreground
        box=np.array([x, y, x+w, y+h])[None, :],
        multimask_output=False,
    )
    
    # Create a mask from the bounding box
    bbox_mask = np.zeros((original_height, original_width), dtype=bool)
    bbox_mask[y:y+h, x:x+w] = True
    
    # Combine SAM mask with bounding box mask
    combined_mask = np.logical_and(masks[0], bbox_mask)
    
    # Optional: Erode the mask slightly
    kernel = np.ones((3,3), np.uint8)
    eroded_mask = cv2.erode(combined_mask.astype(np.uint8), kernel, iterations=1)
    
    return eroded_mask.astype(bool) 