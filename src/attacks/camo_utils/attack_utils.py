import os
import cv2
import numpy as np
import json
from src.attacks.camo_utils.new_attacks import apply_camo_patch_attack, apply_color_attack, apply_gamma_attack, clip_mask_to_obb
from src.attacks.camo_utils.sam_utils import generate_mask_for_annotation, parse_line
import logging

# Create a logger
logger = logging.getLogger(__name__)

def process_images_with_attacks(base_image_folder, annotation_folder, images_dir, data_dir, config, sam_predictor):
    """
    Process images with the camouflage attack methods using SAM-generated masks.
    
    Args:
        base_image_folder: Folder containing original images
        annotation_folder: Folder containing annotations
        images_dir: Folder to save attacked images
        data_dir: Folder to save attack data/parameters
        config: Configuration dictionary
        sam_predictor: SAM predictor
    """
    logger.info(f"Processing images with camouflage attacks from {base_image_folder} to {images_dir}")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # Get opacity levels from config - use the current scale value passed from stress_test
    # For now, we'll use the first opacity level from the config
    opacity_levels = config['camo_attack']['opacity_levels']['levels']
    current_opacity = opacity_levels[0] if opacity_levels else 0.5
    
    # Get overlap threshold - could be specified directly or passed from the overlap_thresholds list
    overlap_threshold = config['camo_attack'].get('overlap_threshold', 0.6)
    
    # Save attack parameters
    params = {
        "attack_type": "camouflage",
        "opacity": current_opacity,
        "overlap_threshold": overlap_threshold,
        "config": config['camo_attack']
    }
    with open(os.path.join(data_dir, "camo_params.json"), "w") as f:
        json.dump(params, f, indent=4)
    
    # Convert config_by_class list to a mapping for fast lookup
    config_by_class_list = config['camo_attack']['config_by_class']
    config_by_class_map = {str(cfg['class_id']): cfg for cfg in config_by_class_list}
    attack_classes = [int(cfg['class_id']) for cfg in config_by_class_list]
    ignore_classes = config['camo_attack']['ignore_classes']

    for image_name in os.listdir(base_image_folder):
        image_path = os.path.join(base_image_folder, image_name)
        annotation_path = os.path.join(annotation_folder, os.path.splitext(image_name)[0] + '.txt')
        
        if not os.path.exists(annotation_path):
            logger.warning(f"Annotation file not found for {image_name}. Skipping this image.")
            continue
        
        with open(annotation_path, 'r') as f:
            annotations = f.readlines()
        
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create a dictionary to store masks for each relevant class
        class_masks = {}
        other_bboxes = []

        # First, generate masks for all relevant classes
        for annotation in annotations:
            class_id, coords, _ = parse_line(annotation)
            class_id_str = str(class_id)
            
            if class_id in attack_classes and class_id not in ignore_classes:
                # Check if the class has a selection rate and if it passes the random selection
                class_config = config_by_class_map.get(class_id_str, {})
                selection_rate = class_config.get('selection_rate', 1.0)
                
                if np.random.random() > selection_rate:
                    continue
                
                mask = generate_mask_for_annotation(sam_predictor, image, annotation)
                mask = clip_mask_to_obb(mask, coords, image)
                
                if mask is not None:
                    if class_id in class_masks:
                        class_masks[class_id] = np.logical_or(class_masks[class_id], mask)
                    else:
                        class_masks[class_id] = mask
                        
                    # Save mask for debugging/analysis
                    mask_path = os.path.join(data_dir, f"{os.path.splitext(image_name)[0]}_class_{class_id}_mask.png")
                    cv2.imwrite(mask_path, mask.astype(np.uint8) * 255)
            
            coords[:, 0] *= image.shape[1]  
            coords[:, 1] *= image.shape[0]  
            coords = coords.astype(np.int32)
            other_bboxes.append(coords.tolist())

        attacked_image = image.copy()
        
        # Apply attacks for each class separately
        for class_id, mask in class_masks.items():
            class_id_str = str(class_id)
            class_config = config_by_class_map.get(class_id_str, {})
            attack_type = class_config.get('attack_type', 'patch')
            
            if attack_type == 'patch':
                attacked_image = apply_camo_patch_attack(
                    base_image=attacked_image, 
                    boolean_mask=mask,
                    patch_opacity=current_opacity,
                    patch_size=class_config.get('patch_size', 16),
                    other_bboxes=other_bboxes
                )
            elif attack_type == 'color':
                attacked_image = apply_color_attack(
                    image=attacked_image,
                    boolean_mask=mask,
                    color=class_config.get('color', [128, 128, 128]),
                    color_opacity=current_opacity
                )
            elif attack_type == 'gamma':
                attacked_image = apply_gamma_attack(
                    image=attacked_image,
                    boolean_mask=mask,
                    gamma_value=class_config.get('gamma_value', 0.5)
                )
        
        # Save with original filename (no prefix) for label matching
        output_path = os.path.join(images_dir, image_name)
        cv2.imwrite(output_path, cv2.cvtColor(attacked_image, cv2.COLOR_RGB2BGR))
        logger.info(f"Processed: {output_path}")

    logger.info(f"Processed images saved in: {images_dir}")
    return images_dir 