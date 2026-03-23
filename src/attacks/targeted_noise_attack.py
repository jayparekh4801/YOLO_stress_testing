import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import torch
from segment_anything import sam_model_registry, SamPredictor

def set_global_seed(seed_value):
    np.random.seed(seed_value)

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


def add_gaussian_noise(image, mask, mean=0, std=25):
    """
    Add Gaussian noise to the masked region
    """
    result = image.copy()
    
    # Get bounding box of the masked object
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return result
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    
    # Extract region
    roi = result[y_min:y_max+1, x_min:x_max+1].astype(np.float32)
    roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    # Generate Gaussian noise
    noise = np.random.normal(mean, std, roi.shape).astype(np.float32)
    
    # Add noise only to masked pixels
    for c in range(3):
        roi[:, :, c] = np.where(
            roi_mask > 0,
            roi[:, :, c] + noise[:, :, c],
            roi[:, :, c]
        )
    
    # Clip values to valid range
    roi = np.clip(roi, 0, 255).astype(np.uint8)
    result[y_min:y_max+1, x_min:x_max+1] = roi
    
    return result


def add_speckle_noise(image, mask, variance=0.1):
    """
    Add speckle (multiplicative) noise to the masked region
    """
    result = image.copy()
    
    # Get bounding box of the masked object
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return result
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    
    # Extract region
    roi = result[y_min:y_max+1, x_min:x_max+1].astype(np.float32)
    roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    # Generate speckle noise (multiplicative)
    noise = np.random.randn(*roi.shape) * variance
    
    # Apply speckle noise only to masked pixels
    for c in range(3):
        roi[:, :, c] = np.where(
            roi_mask > 0,
            roi[:, :, c] + roi[:, :, c] * noise[:, :, c],
            roi[:, :, c]
        )
    
    # Clip values to valid range
    roi = np.clip(roi, 0, 255).astype(np.uint8)
    result[y_min:y_max+1, x_min:x_max+1] = roi
    
    return result


def add_salt_pepper_noise(image, mask, salt_prob=0.05, pepper_prob=0.05):
    """
    Add salt and pepper noise to the masked region
    """
    result = image.copy()
    
    # Get bounding box of the masked object
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return result
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    
    # Extract region
    roi = result[y_min:y_max+1, x_min:x_max+1].copy()
    roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    # Get masked pixels only
    masked_coords = np.where(roi_mask > 0)
    num_pixels = len(masked_coords[0])
    
    if num_pixels == 0:
        return result
    
    # Add salt (white pixels)
    num_salt = int(num_pixels * salt_prob)
    if num_salt > 0:
        salt_indices = np.random.choice(num_pixels, num_salt, replace=False)
        for idx in salt_indices:
            y, x = masked_coords[0][idx], masked_coords[1][idx]
            roi[y, x] = 255
    
    # Add pepper (black pixels)
    num_pepper = int(num_pixels * pepper_prob)
    if num_pepper > 0:
        pepper_indices = np.random.choice(num_pixels, num_pepper, replace=False)
        for idx in pepper_indices:
            y, x = masked_coords[0][idx], masked_coords[1][idx]
            roi[y, x] = 0
    
    result[y_min:y_max+1, x_min:x_max+1] = roi
    
    return result


def apply_noise_attack(image, mask, noise_type="gaussian", alpha=0.5, **noise_params):
    """
    Apply noise attack to the masked region with alpha blending
    
    Args:
        image: Original image
        mask: SAM segmentation mask
        noise_type: "gaussian", "speckle", or "salt_pepper"
        alpha: Blending factor (0.0 = no noise, 1.0 = full noise)
        **noise_params: Additional parameters for specific noise types
    """
    if noise_type == "gaussian":
        mean = noise_params.get('mean', 0)
        std = noise_params.get('std', 25)
        noisy_image = add_gaussian_noise(image, mask, mean, std)
    elif noise_type == "speckle":
        variance = noise_params.get('variance', 0.1)
        noisy_image = add_speckle_noise(image, mask, variance)
    elif noise_type == "saltpepper":
        base_salt_prob = noise_params.get('salt_prob', 0.5)
        base_pepper_prob = noise_params.get('pepper_prob', 0.5)
        scaled_salt_prob = base_salt_prob * alpha
        scaled_pepper_prob = base_pepper_prob * alpha
        noisy_image = add_salt_pepper_noise(image, mask, scaled_salt_prob, scaled_pepper_prob)
        return noisy_image
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    # Blend noisy image with original using alpha
    
    result = image.copy()
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return result
    
    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()
    roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    for c in range(3):
        result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
            roi_mask > 0,
            (alpha * noisy_image[y_min:y_max+1, x_min:x_max+1, c] + 
             (1 - alpha) * image[y_min:y_max+1, x_min:x_max+1, c]).astype(np.uint8),
            result[y_min:y_max+1, x_min:x_max+1, c]
        )
    
    return result


def generate_noise_attack_images(image_dir, label_dir, output_dir, sam_predictor,
                                  noise_type="gaussian", alpha=0.5, save_masks=False, seed_value=42,
                                  **noise_params):
    """
    Generate noise-attacked images using SAM for precise segmentation
    """
    set_global_seed(seed_value)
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
    print(f"Noise type: {noise_type}, Alpha: {alpha}")
    print(f"Noise parameters: {noise_params}")
    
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
        
        print(f"  Found {len(boxes)} object(s) to attack")
        
        # Apply noise attack to each object
        result_image = image.copy()
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        for box_idx, box in enumerate(boxes):
            points = denormalize_coordinates(box['coords'], w, h)
            
            # Get SAM segmentation mask
            try:
                sam_mask = get_sam_mask(sam_predictor, image_rgb, points)
                combined_mask = cv2.bitwise_or(combined_mask, sam_mask)
                
                # Apply noise attack to this object
                result_image = apply_noise_attack(
                    result_image, sam_mask, noise_type, alpha, **noise_params
                )
                print(f"  Object {box_idx+1}/{len(boxes)}: Applied {noise_type} noise")
                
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
    print(f"Noise attack completed! Images saved to {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(
    #     description="Generate noise-attacked images using SAM segmentation"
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
    #     help="Directory to save noise-attacked images"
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
    #     "--noise_type", type=str, default="gaussian",
    #     choices=["gaussian", "speckle", "salt_pepper"],
    #     help="Type of noise to apply"
    # )
    # parser.add_argument(
    #     "--alpha", type=float, default=0.5,
    #     help="Noise intensity (0.0 to 1.0, higher = more noise)"
    # )
    # parser.add_argument(
    #     "--save_masks", action="store_true",
    #     help="Save SAM segmentation masks"
    # )
    
    # # Gaussian noise parameters
    # parser.add_argument(
    #     "--gaussian_mean", type=float, default=0,
    #     help="Mean for Gaussian noise"
    # )
    # parser.add_argument(
    #     "--gaussian_std", type=float, default=25,
    #     help="Standard deviation for Gaussian noise"
    # )
    
    # # Speckle noise parameters
    # parser.add_argument(
    #     "--speckle_variance", type=float, default=0.1,
    #     help="Variance for speckle noise"
    # )
    
    # # Salt and pepper noise parameters
    # parser.add_argument(
    #     "--salt_prob", type=float, default=0.05,
    #     help="Probability of salt noise"
    # )
    # parser.add_argument(
    #     "--pepper_prob", type=float, default=0.05,
    #     help="Probability of pepper noise"
    # )
    
    # args = parser.parse_args()
    
    # # Prepare noise parameters based on noise type
    # noise_params = {}
    # if args.noise_type == "gaussian":
    #     noise_params = {"mean": args.gaussian_mean, "std": args.gaussian_std}
    # elif args.noise_type == "speckle":
    #     noise_params = {"variance": args.speckle_variance}
    # elif args.noise_type == "salt_pepper":
    #     noise_params = {"salt_prob": args.salt_prob, "pepper_prob": args.pepper_prob}

    image_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_ai_test_dataset/images"
    label_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_ai_test_dataset/non_xai_labels"
    output_dir = "/scratch/jparekh4/drone_detection_synthetic_org_1/noise_images_test"
    alpha = 0.8
    noise_type = "saltpepper"
    save_masks = False
    noise_params = {
        "salt_prob": 0.1,
        "pepper_prob": 0.1,
    }
    sam_checkpoint = "/scratch/jparekh4/drone_detection_synthetic_org_1/drone_attacks/sam_vit_h_4b8939.pth"
    sam_model_type = "vit_h"
    # Load SAM model
    print("Loading SAM model...")
    sam_predictor = load_sam_model(sam_model_type, sam_checkpoint)
    
    # Generate noise-attacked images
    generate_noise_attack_images(
        image_dir,
        label_dir,
        output_dir,
        sam_predictor,
        noise_type,
        alpha,
        save_masks,
        **noise_params
    )