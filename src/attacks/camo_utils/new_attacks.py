import numpy as np
import cv2
from skimage.measure import regionprops, label
import random 
from shapely.geometry import Polygon
import os
import logging

# Create a logger
logger = logging.getLogger(__name__)

def get_random_patch(base_image, bbox, other_bboxes, patch_size=16):
    """
    Selects a random patch from adjacent region for patch attack.
    Has functionality to discard other ships' bboxes.
    
    Args:
        base_image: Original image
        bbox: Bounding box (x, y, w, h)
        other_bboxes: List of other bounding boxes to avoid
        patch_size: Size of the patch
        
    Returns:
        numpy.ndarray: Random patch
    """
    x, y, w, h = bbox
    height, width = base_image.shape[:2]
    
    possible_locations = [
        (max(0, y - patch_size), max(0, x - patch_size)),  # Top-left
        (max(0, y - patch_size), min(width - patch_size, x + w)),  # Top-right
        (min(height - patch_size, y + h), max(0, x - patch_size)),  # Bottom-left
        (min(height - patch_size, y + h), min(width - patch_size, x + w))  # Bottom-right
    ]
    
    while True:
        patch_y, patch_x = random.choice(possible_locations)
        patch_bbox = Polygon([
            (patch_x, patch_y),
            (patch_x + patch_size, patch_y),
            (patch_x + patch_size, patch_y + patch_size),
            (patch_x, patch_y + patch_size)
        ])
        
        # Check if the patch overlaps with any other oriented bounding boxes
        if all(not patch_bbox.intersects(Polygon(other_bbox)) for other_bbox in other_bboxes):
            break
    
    patch = base_image[patch_y:patch_y + patch_size, patch_x:patch_x + patch_size]
    return patch

def overlay_patch_on_segment(base_image, mask_cutout, patch, opacity):
    """
    Overlay a patch on a segment with a given opacity.
    
    Args:
        base_image: Original image
        mask_cutout: Boolean mask of the segment
        patch: Patch to overlay
        opacity: Opacity level (0 to 1)
        
    Returns:
        numpy.ndarray: Image with patch overlaid on segment
    """
    mask_cutout = mask_cutout.astype(bool)
    result = base_image.copy()
    
    # Generate the tiled patch to match the base image size
    tiled_patch = np.tile(patch, (base_image.shape[0] // patch.shape[0] + 1, base_image.shape[1] // patch.shape[1] + 1, 1))[:base_image.shape[0], :base_image.shape[1]]
    
    result[mask_cutout] = cv2.addWeighted(base_image[mask_cutout], 1 - opacity, tiled_patch[mask_cutout], opacity, 0)
    return result

def adjust_gamma(image, gamma=1.0):
    """
    Adjust the gamma of the image.
    
    Args:
        image: Input image
        gamma: Gamma value
        
    Returns:
        numpy.ndarray: Gamma-adjusted image
    """
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_camo_patch_attack(base_image, boolean_mask, patch_opacity, patch_size=16, other_bboxes=[]):
    """
    Apply the camouflage patch attack to each segment in the image.
    
    Args:
        base_image: Original image
        boolean_mask: Boolean mask where True represents the segment
        patch_opacity: Opacity level (0 to 1) for the patch
        patch_size: Size of the patch
        other_bboxes: List of other bounding boxes to avoid
        
    Returns:
        numpy.ndarray: Image with patches overlaid on each segment
    """
    result_image = base_image.copy()
    labeled_mask = label(boolean_mask, return_num=False)
    regions = regionprops(labeled_mask)
    
    for region in regions:
        minr, minc, maxr, maxc = region.bbox
        bbox = (minc, minr, maxc - minc, maxr - minr)
        patch = get_random_patch(base_image, bbox, other_bboxes, patch_size)
        segment_mask = labeled_mask == region.label
        
        result_image = overlay_patch_on_segment(result_image, segment_mask, patch, patch_opacity)

    return result_image

def apply_color_attack(image, boolean_mask, color, color_opacity):
    """
    Apply the color attack to each segment in the image.
    
    Args:
        image: Input image
        boolean_mask: Boolean mask where True represents the segment
        color: Target color in RGB format
        color_opacity: Opacity level (0 to 1) for the color change
        
    Returns:
        numpy.ndarray: Image with the color changed on each segment
    """
    color_layer = np.full_like(image, color, dtype=np.uint8)
    segment_mask = boolean_mask.astype(bool)
    result = image.copy()
    result[segment_mask] = cv2.addWeighted(image[segment_mask], 1 - color_opacity, color_layer[segment_mask], color_opacity, 0)
    return result

def apply_gamma_attack(image, boolean_mask, gamma_value):
    """
    Apply the gamma adjustment attack to each segment in the image.
    
    Args:
        image: Input image
        boolean_mask: Boolean mask where True represents the segment
        gamma_value: Gamma correction value
        
    Returns:
        numpy.ndarray: Image with gamma adjusted on each segment
    """
    masked_image = image.copy()
    masked_image[boolean_mask] = adjust_gamma(image[boolean_mask], gamma_value)
    return masked_image

def clip_mask_to_obb(mask, coords, base_img):
    """
    Clip masks if much bigger than the objects bbox.
    
    Args:
        mask: Boolean mask
        coords: Coordinates array
        base_img: Original image
        
    Returns:
        numpy.ndarray: Clipped mask
    """
    mask_uint8 = mask.astype(np.uint8)
    clipped_mask = np.zeros_like(mask_uint8)
    coords[:, 0] *= base_img.shape[1]  
    coords[:, 1] *= base_img.shape[0]  
    coords = coords.astype(np.int32)
    cv2.fillPoly(clipped_mask, [coords], 255)
    clipped_mask = np.logical_and(mask_uint8, clipped_mask).astype(np.uint8)
    return clipped_mask 