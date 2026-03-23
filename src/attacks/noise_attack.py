#!/usr/bin/env python
import os
import cv2
import numpy as np
import argparse
from skimage import util, restoration, filters, morphology
import multiprocessing as mp
import logging
import random
import json
from pathlib import Path

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a file handler and set the logging level to INFO
file_handler = logging.FileHandler('logger.log')
file_handler.setLevel(logging.INFO)

# Create a console handler and set the logging level to ERROR
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.ERROR)

# Create a formatter and add it to the handlers
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Add the handlers to the logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Function that sets a global random seed
def set_global_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)

def apply_gaussian_noise(image, noise_level=0.5):
    """
    Apply Gaussian noise to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        noise_level (float): Noise level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with Gaussian noise
    """
    # Scale noise_level to appropriate variance
    # 0.0 -> 0, 1.0 -> 0.1 (variance of noise)
    var = noise_level * 0.1
    
    # Add random Gaussian noise
    noise_img = util.random_noise(image, mode='gaussian', var=var, clip=True)
    # Convert back to uint8
    noise_img = np.clip(noise_img * 255, 0, 255).astype(np.uint8)
    
    return noise_img, f"Gaussian noise with var={var:.3f}"

def apply_salt_pepper_noise(image, noise_level=0.5):
    """
    Apply Salt and Pepper noise to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        noise_level (float): Noise level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with Salt and Pepper noise
    """
    # Scale noise_level for salt and pepper noise
    # 0.0 -> 0, 1.0 -> 0.2 (proportion of image pixels replaced)
    amount = noise_level * 0.2
    
    # Add salt and pepper noise
    noise_img = util.random_noise(image, mode='s&p', amount=amount, salt_vs_pepper=0.5, clip=True)
    # Convert back to uint8
    noise_img = np.clip(noise_img * 255, 0, 255).astype(np.uint8)
    
    return noise_img, f"Salt and Pepper noise with amount={amount:.3f}"

def apply_poisson_noise(image, noise_level=0.5):
    """
    Apply Poisson noise to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        noise_level (float): Noise level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with Poisson noise
    """
    # Scale the image intensity to control noise level
    # Lower scaling means more relative noise
    scale_factor = 1.0 - (noise_level * 0.9)  # 0.0 -> 1.0, 1.0 -> 0.1
    
    # For poisson noise, we work with normalized images
    normalized_img = image.astype(float) / 255.0
    # Scale down to increase relative noise
    scaled_img = normalized_img * scale_factor
    # Apply poisson noise
    noise_img = util.random_noise(scaled_img, mode='poisson', clip=True)
    # Scale back up and convert to uint8
    noise_img = np.clip(noise_img * 255, 0, 255).astype(np.uint8)
    
    return noise_img, f"Poisson noise with scale={scale_factor:.3f}"

def apply_speckle_noise(image, noise_level=0.5):
    """
    Apply Speckle noise (multiplicative noise) to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        noise_level (float): Noise level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with Speckle noise
    """
    # Scale noise_level for speckle noise
    # 0.0 -> 0, 1.0 -> 1.0 (standard deviation)
    var = noise_level * 1.0
    
    # Add speckle noise (multiplicative)
    noise_img = util.random_noise(image, mode='speckle', var=var, clip=True)
    # Convert back to uint8
    noise_img = np.clip(noise_img * 255, 0, 255).astype(np.uint8)
    
    return noise_img, f"Speckle noise with var={var:.3f}"

def apply_localvar_noise(image, noise_level=0.5):
    """
    Apply local variance Gaussian noise to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        noise_level (float): Noise level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with local variance noise
    """
    # Convert to float
    image_float = image.astype(float) / 255.0
    
    # Create a variance image that increases with intensity
    # This will make darker areas have less noise than brighter areas
    var_img = image_float.mean(axis=2) if image.ndim == 3 else image_float
    
    # Scale the variance image based on noise level
    var_scale = noise_level * 0.5
    var_img = var_img * var_scale
    
    # Add local variance noise (gaussian noise with variance depending on pixel intensity)
    noise_img = util.random_noise(image_float, mode='localvar', local_vars=var_img, clip=True)
    # Convert back to uint8
    noise_img = np.clip(noise_img * 255, 0, 255).astype(np.uint8)
    
    return noise_img, f"Local variance noise with scale={var_scale:.3f}"

def apply_blur(image, blur_level=0.5):
    """
    Apply Gaussian blur to an image using scikit-image
    
    Args:
        image (np.ndarray): Input image
        blur_level (float): Blur level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Blurred image
    """
    # Scale blur_level to sigma
    # 0.0 -> 0, 1.0 -> 5.0 (standard deviation of Gaussian kernel)
    sigma = blur_level * 5.0
    
    # Apply Gaussian blur
    if image.ndim == 3:
        # Apply to each channel separately
        blurred_img = np.zeros_like(image)
        for i in range(image.shape[2]):
            blurred_img[:, :, i] = filters.gaussian(image[:, :, i], sigma=sigma, preserve_range=True)
    else:
        blurred_img = filters.gaussian(image, sigma=sigma, preserve_range=True)
    
    # Convert to uint8
    blurred_img = np.clip(blurred_img, 0, 255).astype(np.uint8)
    
    return blurred_img, f"Gaussian blur with sigma={sigma:.1f}"

def apply_motion_blur(image, blur_level=0.5):
    """
    Apply motion blur to an image
    
    Args:
        image (np.ndarray): Input image
        blur_level (float): Blur level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Image with motion blur
    """
    # Scale blur_level to kernel size
    # 0.0 -> 3, 1.0 -> 20
    kernel_size = int(3 + blur_level * 17)
    # Make kernel size odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Create motion blur kernel
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0
    kernel = kernel / kernel_size
    
    # Apply motion blur
    blurred = cv2.filter2D(image, -1, kernel)
    
    return blurred, f"Motion blur with kernel={kernel_size}"

def apply_pixelate(image, pixelate_level=0.5):
    """
    Apply pixelation effect to an image
    
    Args:
        image (np.ndarray): Input image
        pixelate_level (float): Pixelation level between 0.0 and 1.0
    
    Returns:
        np.ndarray: Pixelated image
    """
    # Get image dimensions
    height, width = image.shape[:2]
    
    # Scale pixelate_level to block size
    # 0.0 -> 1 (no pixelation), 1.0 -> height/10 (max pixelation)
    block_size = int(1 + pixelate_level * (min(height, width) / 10))
    
    # Apply pixelation by downsampling and upsampling
    h_blocks = height // block_size
    w_blocks = width // block_size
    
    if h_blocks < 1 or w_blocks < 1:
        return image, "Pixelation failed - block size too large"
    
    # Resize down
    small = cv2.resize(image, (w_blocks, h_blocks), interpolation=cv2.INTER_LINEAR)
    # Resize back up using nearest neighbor to maintain pixelated look
    pixelated = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    
    return pixelated, f"Pixelation with block size={block_size}"

def process_single_image_noise(image_name, base_image_folder, images_dir, noise_type, noise_level):
    """Process a single image with noise."""
    try:
        if not image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')):
            return None
            
        image_path = os.path.join(base_image_folder, image_name)
        img = cv2.imread(image_path)
        
        if img is None:
            logger.warning(f"Could not read image: {image_path}")
            return None

        # Apply noise
        if noise_type == "gaussian":
            noisy_img, description = apply_gaussian_noise(img, noise_level)
        elif noise_type == "saltpepper":
            noisy_img, description = apply_salt_pepper_noise(img, noise_level)
        elif noise_type == "poisson":
            noisy_img, description = apply_poisson_noise(img, noise_level)
        elif noise_type == "speckle":
            noisy_img, description = apply_speckle_noise(img, noise_level)
        elif noise_type == "localvar":
            noisy_img, description = apply_localvar_noise(img, noise_level)
        else:
            logger.error(f"Unknown noise type: {noise_type}")
            return None

        # Save processed image
        output_path = os.path.join(images_dir, image_name)
        cv2.imwrite(output_path, noisy_img)
        logger.info(f"Saved processed image: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error processing image {image_name}: {str(e)}")
        return None

def process_images_with_noise(
    base_image_folder,
    images_dir,
    data_dir,
    noise_type,
    noise_level,
    num_threads=1,
    seed_value=42
):
    """
    Process images with noise.
    
    Args:
        base_image_folder: Path to input images
        images_dir: Path to save processed images
        data_dir: Path to save noise parameters
        noise_type: Type of noise to apply (gaussian, saltpepper, poisson, speckle, localvar)
        noise_level: Level of noise to apply (0.0-1.0)
        num_threads: Number of threads for parallel processing
        seed_value: Random seed for reproducibility
    """
    try:
        # Set random seed
        set_global_seed(seed_value)

        # Get directories from target_folder
        parameters_dir = data_dir
        images_dir = images_dir

        # Save noise parameters
        params = {
            "noise_type": noise_type,
            "noise_level": noise_level,
            "seed": seed_value
        }
        with open(os.path.join(parameters_dir, "noise_params.json"), "w") as f:
            json.dump(params, f, indent=4)

        # Get list of image files
        image_files = [f for f in os.listdir(base_image_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'))]
        
        logger.info(f"Processing {len(image_files)} images with {num_threads} processes")
        
        # Process images with multiprocessing
        if num_threads > 1 and len(image_files) > 1:
            # Prepare arguments for multiprocessing
            process_args = [
                (image_name, base_image_folder, images_dir, noise_type, noise_level)
                for image_name in image_files
            ]
            
            with mp.Pool(processes=num_threads) as pool:
                results = pool.starmap(process_single_image_noise, process_args)
                
            # Log results
            successful = sum(1 for r in results if r is not None)
            logger.info(f"Successfully processed {successful}/{len(image_files)} images")
        else:
            # Sequential processing for single process or single image
            for image_name in image_files:
                process_single_image_noise(image_name, base_image_folder, images_dir, noise_type, noise_level)

        return images_dir

    except Exception as e:
        logger.error(f"Error in process_images_with_noise: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Apply noise attack to images")
    parser.add_argument("--input", "-i", required=True, help="Path to input image folder")
    parser.add_argument("--output", "-o", required=True, help="Path to save output images")
    parser.add_argument("--type", "-t", default="gaussian", 
                        choices=["gaussian", "saltpepper", "poisson", "speckle", 
                                 "localvar", "blur", "motionblur", "pixelate"],
                        help="Type of noise to add")
    parser.add_argument("--level", "-l", type=float, default=0.5, 
                        help="Noise level (0.0-1.0) where 0.0 is no noise and 1.0 is maximum noise")
    parser.add_argument("--threads", "-n", type=int, default=4,
                        help="Number of threads to use for parallel processing")
    parser.add_argument("--seed", "-s", type=int, default=1201,
                        help="Random seed value")
    
    args = parser.parse_args()
    
    try:
        process_images_with_noise(args.input, args.output, args.input, args.type, args.level, 
                                args.threads, args.seed)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 