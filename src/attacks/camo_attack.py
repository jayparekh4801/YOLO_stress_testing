import os
import cv2
import numpy as np
from src.attacks.camo_utils.sam_utils import initialize_sam
from src.attacks.camo_utils.attack_utils import process_images_with_attacks
import logging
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

# Re-export the functions from the utils modules for backward compatibility
from src.attacks.camo_utils.sam_utils import parse_line, generate_mask_for_annotation
from src.attacks.camo_utils.new_attacks import (
    apply_camo_patch_attack, apply_color_attack, apply_gamma_attack, 
    clip_mask_to_obb, get_random_patch, overlay_patch_on_segment, adjust_gamma
)

def main(config):
    """
    Main function to run camouflage attacks.
    
    Args:
        config: Configuration dictionary
    """
    # Initialize SAM
    sam_predictor = initialize_sam(
        config["camo_attacks"]["sam_checkpoint"],
        config["camo_attacks"]["sam_model_type"],
        config["camo_attacks"]["device"]
    )

    process_images_with_attacks(
        base_image_folder=config["camo_attacks"]["input_dir"],
        annotation_folder=config["camo_attacks"]["xai_annotation_dir"],
        target_folder=config["camo_attacks"]["output_dir"],
        config=config,
        sam_predictor=sam_predictor
    )

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Process a configuration file.')
    parser.add_argument('-c', '--config_file', type=str, required=True, help='The path to the configuration file')
    args = parser.parse_args()

    with open(args.config_file, "r") as f:
        config = json.load(f)

    main(config) 