import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import torch
from segment_anything import sam_model_registry, SamPredictor


def load_sam_model(model_type="vit_h", checkpoint_path=None):
    """
    Load SAM model
    model_type: 'vit_h', 'vit_l', or 'vit_b'
    """
    if checkpoint_path is None:
        raise ValueError("Please provide SAM checkpoint path")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    
    print(f"SAM model loaded on {device}")
    return predictor


def read_yolo_label(label_path):
    """
    Read YOLO format labels with oriented bounding boxes
    Format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (normalized coordinates)
    """
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 9:  # class_id + 8 coordinates
                class_id = int(parts[0])
                if class_id == 0:
                    coords = [float(x) for x in parts[1:]]
                    boxes.append({'class_id': class_id, 'coords': coords})
    return boxes


def denormalize_coordinates(coords, img_width, img_height):
    """Convert normalized coordinates to pixel coordinates"""
    points = []
    for i in range(0, len(coords), 2):
        x = int(coords[i] * img_width)
        y = int(coords[i + 1] * img_height)
        points.append([x, y])
    return np.array(points, dtype=np.int32)


def get_sam_mask(predictor, image, points):
    """
    Get precise segmentation mask using SAM
    """
    # Set image for SAM
    predictor.set_image(image)
    
    # Get bounding box from points
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    
    # Create box prompt for SAM [x_min, y_min, x_max, y_max]
    box = np.array([x_min, y_min, x_max, y_max])
    
    # Get mask from SAM
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box[None, :],
        multimask_output=False
    )
    
    # Return the best mask
    mask = masks[0].astype(np.uint8) * 255
    
    return mask


def get_averaged_nearby_patches(image, points, mask, patch_size=32, num_patches=10, 
                                min_distance=10, max_distance=150):
    """
    Sample multiple patches from nearby region and average their color values
    Creates a single patch with averaged colors for better blending
    """
    h, w = image.shape[:2]
    
    # Get bounding box from points
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    
    # Create a mask for this specific box region
    box_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(box_mask, [points], 255)
    
    # Create inner boundary (min_distance from the box)
    kernel_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                             (min_distance*2, min_distance*2))
    inner_boundary = cv2.dilate(box_mask, kernel_inner, iterations=1)
    
    # Create outer boundary (max_distance from the box)
    kernel_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                             (max_distance*2, max_distance*2))
    outer_boundary = cv2.dilate(box_mask, kernel_outer, iterations=1)
    
    # Nearby region is between inner and outer boundaries (annular/donut region)
    nearby_region = cv2.bitwise_and(outer_boundary, cv2.bitwise_not(inner_boundary))
    
    # Also make sure we don't sample from the mask itself
    nearby_region = cv2.bitwise_and(nearby_region, cv2.bitwise_not(mask))
    
    # Find valid sampling locations in nearby region
    nearby_coords = np.where(nearby_region > 0)
    
    if len(nearby_coords[0]) == 0:
        print(f"    Warning: No nearby region found, trying fallback...")
        # Fallback: just use background outside the mask
        bg_mask = cv2.bitwise_not(mask)
        # Dilate mask slightly to avoid edges
        kernel = np.ones((patch_size, patch_size), np.uint8)
        dilated_mask = cv2.dilate(mask, kernel, iterations=1)
        bg_mask = cv2.bitwise_not(dilated_mask)
        nearby_coords = np.where(bg_mask > 0)
        
        if len(nearby_coords[0]) == 0:
            return None
    
    # Collect multiple patches from nearby region
    collected_patches = []
    max_attempts = num_patches * 10
    attempts = 0
    
    while len(collected_patches) < num_patches and attempts < max_attempts:
        attempts += 1
        
        # Random sampling location from nearby region
        idx = np.random.randint(0, len(nearby_coords[0]))
        cy, cx = nearby_coords[0][idx], nearby_coords[1][idx]
        
        # Calculate patch boundaries
        y1 = max(0, cy - patch_size // 2)
        y2 = min(h, cy + patch_size // 2)
        x1 = max(0, cx - patch_size // 2)
        x2 = min(w, cx + patch_size // 2)
        
        # Check if patch has the correct size
        if (y2 - y1) == patch_size and (x2 - x1) == patch_size:
            patch_region = nearby_region[y1:y2, x1:x2]
            mask_check = mask[y1:y2, x1:x2]
            
            # Ensure patch is mostly in nearby region and doesn't overlap with object
            if (patch_region.size > 0 and 
                np.sum(patch_region > 0) / patch_region.size > 0.7 and
                np.sum(mask_check > 0) == 0):
                
                patch = image[y1:y2, x1:x2].copy()
                collected_patches.append(patch)
    
    # If couldn't collect enough perfect patches, try with relaxed constraints
    if len(collected_patches) < num_patches:
        attempts = 0
        while len(collected_patches) < num_patches and attempts < max_attempts:
            attempts += 1
            
            idx = np.random.randint(0, len(nearby_coords[0]))
            cy, cx = nearby_coords[0][idx], nearby_coords[1][idx]
            
            y1 = max(0, cy - patch_size // 2)
            y2 = min(h, cy + patch_size // 2)
            x1 = max(0, cx - patch_size // 2)
            x2 = min(w, cx + patch_size // 2)
            
            if y2 > y1 and x2 > x1:
                patch = image[y1:y2, x1:x2].copy()
                if patch.shape[0] > 0 and patch.shape[1] > 0:
                    # Resize to patch_size if needed
                    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                        patch = cv2.resize(patch, (patch_size, patch_size))
                    collected_patches.append(patch)
    
    if len(collected_patches) == 0:
        return None
    
    # Average all collected patches to create a blended patch
    # Stack all patches and compute mean across them
    patches_array = np.array(collected_patches, dtype=np.float32)
    averaged_patch = np.mean(patches_array, axis=0).astype(np.uint8)
    
    print(f"    Averaged {len(collected_patches)} nearby patches into one blended patch")
    
    return averaged_patch


def apply_camouflage(image, mask, selected_patch, alpha=0.5):
    """
    Apply camouflage to object region using pre-selected patch
    """
    if selected_patch is None:
        print("    Warning: No patch available, skipping camouflage")
        return image
    
    ph, pw = selected_patch.shape[:2]
    
    # Get bounding box of the masked object
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return image
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    bbox_h = y_max - y_min + 1
    bbox_w = x_max - x_min + 1
    
    # Create a camouflage texture by tiling the SAME patch
    camo_texture = np.zeros((bbox_h, bbox_w, 3), dtype=np.uint8)
    
    for i in range(0, bbox_h, ph):
        for j in range(0, bbox_w, pw):
            # Calculate placement boundaries
            y_end = min(i + ph, bbox_h)
            x_end = min(j + pw, bbox_w)
            py_end = y_end - i
            px_end = x_end - j
            
            # Place the SAME patch repeatedly
            camo_texture[i:y_end, j:x_end] = selected_patch[:py_end, :px_end]
    
    # Apply Gaussian blur for smoother appearance
    camo_texture = cv2.GaussianBlur(camo_texture, (5, 5), 0)
    
    # Blend camouflage with original object region using the precise SAM mask
    result = image.copy()
    roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    for c in range(3):
        result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
            roi_mask > 0,
            (alpha * camo_texture[:, :, c] + (1 - alpha) * result[y_min:y_max+1, x_min:x_max+1, c]).astype(np.uint8),
            result[y_min:y_max+1, x_min:x_max+1, c]
        )
    
    return result


def generate_camouflage_images(image_dir, label_dir, output_dir, sam_predictor,
                                alpha=0.5, patch_size=32, num_patches=10,
                                min_distance=10, max_distance=150, save_masks=False):
    """
    Generate camouflaged images using SAM for precise segmentation
    Each object gets an averaged patch from multiple nearby samples
    """
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if save_masks:
        mask_dir = output_dir / "masks"
        mask_dir.mkdir(exist_ok=True)
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # Get all image files
    image_files = [f for f in image_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_files)} images to process")
    
    for img_idx, img_path in enumerate(image_files):
        print(f"\nProcessing [{img_idx+1}/{len(image_files)}]: {img_path.name}")
        
        # Find corresponding label file
        label_path = label_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            print(f"  Warning: No label file, skipping...")
            continue
        
        # Read image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Error: Could not read image, skipping...")
            continue
        
        # Convert BGR to RGB for SAM
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # Read labels
        boxes = read_yolo_label(label_path)
        
        if not boxes:
            print(f"  Warning: No boxes in label file, copying original...")
            cv2.imwrite(str(output_dir / img_path.name), image)
            continue
        
        print(f"  Found {len(boxes)} object(s) to camouflage")
        
        # Apply camouflage to each object
        result_image = image.copy()
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        for box_idx, box in enumerate(boxes):
            points = denormalize_coordinates(box['coords'], w, h)
            
            # Get SAM segmentation mask
            try:
                sam_mask = get_sam_mask(sam_predictor, image_rgb, points)
                combined_mask = cv2.bitwise_or(combined_mask, sam_mask)
                
                # Get averaged patch from multiple nearby samples
                averaged_patch = get_averaged_nearby_patches(
                    result_image, points, sam_mask, patch_size, num_patches, 
                    min_distance, max_distance
                )
                
                if averaged_patch is None:
                    print(f"  Object {box_idx+1}/{len(boxes)}: Could not create averaged patch, skipping")
                    continue
                
                # Apply camouflage using the averaged patch
                result_image = apply_camouflage(
                    result_image, sam_mask, averaged_patch, alpha
                )
                print(f"  Object {box_idx+1}/{len(boxes)}: Camouflaged with averaged nearby patch")
                
            except Exception as e:
                print(f"  Object {box_idx+1}/{len(boxes)}: Error - {e}")
                continue
        
        # Save result
        output_path = output_dir / img_path.name
        cv2.imwrite(str(output_path), result_image)
        
        # Save masks if requested
        if save_masks:
            mask_path = mask_dir / f"{img_path.stem}_mask.png"
            cv2.imwrite(str(mask_path), combined_mask)
        
        print(f"  ✓ Saved: {img_path.name}")
    
    print(f"\n{'='*60}")
    print(f"Camouflage attack completed! Images saved to {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(
    #     description="Generate camouflaged images using averaged nearby patches"
    # )
    # parser.add_argument(
    #     "--image_dir", type=str, required=True,
    #     help="Directory containing original images"
    # )
    # parser.add_argument(
    #     "--label_dir", type=str, required=True,
    #     help="Directory containing YOLO label files"
    # )
    # parser.add_argument(
    #     "--output_dir", type=str, required=True,
    #     help="Directory to save camouflaged images"
    # )
    # parser.add_argument(
    #     "--sam_checkpoint", type=str, required=True,
    #     help="Path to SAM model checkpoint (e.g., sam_vit_h_4b8939.pth)"
    # )
    # parser.add_argument(
    #     "--sam_model_type", type=str, default="vit_h",
    #     choices=["vit_h", "vit_l", "vit_b"],
    #     help="SAM model type"
    # )
    # parser.add_argument(
    #     "--alpha", type=float, default=0.5,
    #     help="Camouflage strength (0.0 to 1.0, higher = more camouflage)"
    # )
    # parser.add_argument(
    #     "--patch_size", type=int, default=32,
    #     help="Size of patch to sample from nearby region"
    # )
    # parser.add_argument(
    #     "--num_patches", type=int, default=10,
    #     help="Number of nearby patches to sample and average"
    # )
    # parser.add_argument(
    #     "--min_distance", type=int, default=10,
    #     help="Minimum distance from box to start sampling patches (pixels)"
    # )
    # parser.add_argument(
    #     "--max_distance", type=int, default=150,
    #     help="Maximum distance from box to sample patches (pixels)"
    # )
    # parser.add_argument(
    #     "--save_masks", action="store_true",
    #     help="Save SAM segmentation masks"
    # )
    
    image_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_ai_test_dataset/images"
    label_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_ai_test_dataset/non_xai_labels"
    output_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/camo_images_test/camo_attack_scale0.8"
    alpha = 0.8
    patch_size = 8
    num_patches = 100
    save_masks = "store_false"
    sam_checkpoint = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_attacks/sam_vit_h_4b8939.pth"
    sam_model_type = "vit_h"
    min_distance = 10
    max_distance = 20
    # Load SAM model
    print("Loading SAM model...")
    sam_predictor = load_sam_model(sam_model_type, sam_checkpoint)
    
    # Generate camouflaged images
    generate_camouflage_images(
        image_dir,
        label_dir,
        output_dir,
        sam_predictor,
        alpha,
        patch_size,
        num_patches,
        min_distance,
        max_distance,
        save_masks
    )