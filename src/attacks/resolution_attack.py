#!/usr/bin/env python
import os
import cv2
import numpy as np
import argparse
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

def process_single_image_resolution(image_name, base_image_folder, images_dir, scale_factor):
    """Process a single image with resolution scaling."""
    try:
        if not image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')):
            return None
            
        image_path = os.path.join(base_image_folder, image_name)
        img = cv2.imread(image_path)
        
        if img is None:
            logger.warning(f"Could not read image: {image_path}")
            return None

        # Scale image
        height, width = img.shape[:2]
        new_height = int(height * scale_factor)
        new_width = int(width * scale_factor)
        
        # Resize down then back up to original size to simulate resolution loss
        downscaled = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        final_img = cv2.resize(downscaled, (width, height), interpolation=cv2.INTER_LINEAR)

        # Save processed image
        output_path = os.path.join(images_dir, image_name)
        cv2.imwrite(output_path, final_img)
        logger.info(f"Saved processed image: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error processing image {image_name}: {str(e)}")
        return None

def process_images_with_resolution(
    base_image_folder,
    images_dir,
    data_dir,
    scale_factor,
    num_threads=1,
    seed_value=42
):
    """
    Process images with resolution scaling.
    
    Args:
        base_image_folder: Path to input images
        images_dir: Path to save output images and data
        scale_factor: Scale factor to apply (0.0-1.0)
        num_threads: Number of threads for parallel processing
        seed_value: Random seed for reproducibility
    """
    try:
        # Set random seed
        set_global_seed(seed_value)

        # Save scaling parameters
        params = {
            "scale_factor": scale_factor,
            "seed": seed_value
        }
        with open(os.path.join(data_dir, "scaling_params.json"), "w") as f:
            json.dump(params, f, indent=4)

        # Get list of image files
        image_files = [f for f in os.listdir(base_image_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'))]
        
        logger.info(f"Processing {len(image_files)} images with {num_threads} processes")
        
        # Process images with multiprocessing
        if num_threads > 1 and len(image_files) > 1:
            # Prepare arguments for multiprocessing
            process_args = [
                (image_name, base_image_folder, images_dir, scale_factor)
                for image_name in image_files
            ]
            
            with mp.Pool(processes=num_threads) as pool:
                results = pool.starmap(process_single_image_resolution, process_args)
                
            # Log results
            successful = sum(1 for r in results if r is not None)
            logger.info(f"Successfully processed {successful}/{len(image_files)} images")
        else:
            # Sequential processing for single process or single image
            for image_name in image_files:
                process_single_image_resolution(image_name, base_image_folder, images_dir, scale_factor)

        return images_dir

    except Exception as e:
        logger.error(f"Error in process_images_with_resolution: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Apply resolution reduction attack to images")
    parser.add_argument("--input", "-i", required=True, help="Path to input image folder")
    parser.add_argument("--output", "-o", required=True, help="Path to save output images and data")
    parser.add_argument("--scale", "-s", type=float, default=0.5, 
                        help="Scale factor (0.1-1.0) where 0.1 is lowest resolution")
    parser.add_argument("--threads", "-n", type=int, default=4,
                        help="Number of threads to use for parallel processing")
    parser.add_argument("--seed", "-s", type=int, default=1201,
                        help="Random seed value")
    
    args = parser.parse_args()
    
    try:
        process_images_with_resolution(args.input, args.output, args.scale, 
                                     args.threads, args.seed)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 