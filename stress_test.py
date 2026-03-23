import os
import math
import shutil
import argparse
import itertools
import tomli
import sys

from src.attacks.patch_attack import process_images_with_object_patches, process_images_with_part_patches
from src.attacks.camo_utils.attack_utils import process_images_with_attacks
from src.attacks.camo_utils.sam_utils import initialize_sam
from src.attacks.generate_camo_attack_images import generate_camouflage_images
from src.attacks.noise_attack import process_images_with_noise
from src.attacks.targeted_noise_attack import generate_noise_attack_images
from src.attacks.resolution_attack import process_images_with_resolution
from src.predict import YOLOPredictor
from src.generate_metrics import generate_individual_metrics, generate_combined_metrics
from src.xai_post_processing import XaiPostProcessing
from src.xai_post_processing_add_patch import patch_dir
from src.directory_manager import DirectoryManager
import logging 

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

def process_patch_object_attack(config, predictor, dir_manager, model_idx, current_scale):
    if not config["attacks"]["patch_attack_object"]["enabled"]:
        return None
    
    patch_config = config["attacks"]["patch_attack_object"]
    
    # Use DirectoryManager to create attack directory
    attack_paths = dir_manager.create_attack_dir("patch_object", "XAI", model_idx, current_scale)
    
    process_images_with_object_patches(
        base_image_folder=predictor["image_dir"],
        annotation_folder=predictor["label_file"],
        images_dir=str(attack_paths.images_dir),
        data_dir=str(attack_paths.data_dir),
        class_configurations=patch_config["config_by_class"],
        extensions=config["general"]["img_extension"],
        num_threads=patch_config.get("multithread", 1),
        scalings=[current_scale],
        seed_value=config["general"]["random_seed"],
        bbox_format=config["general"]["bbox_format"]
    )
    
    return str(attack_paths.images_dir)

def process_patch_part_attack(config, predictor, dir_manager, model_idx, current_scale):
    if not config["attacks"]["patch_attack_part"]["enabled"]:
        return None
    
    patch_config = config["attacks"]["patch_attack_part"]
    
    # Use DirectoryManager to create attack directory
    attack_paths = dir_manager.create_attack_dir("patch_part", "XAI", model_idx, current_scale)
    
    process_images_with_part_patches(
        base_image_folder=predictor["image_dir"],
        annotation_folder=predictor["label_file"],
        images_dir=str(attack_paths.images_dir),
        data_dir=str(attack_paths.data_dir),
        class_configurations=patch_config["config_by_class"],
        extensions=config["general"]["img_extension"],
        num_threads=patch_config.get("multithread", 1),
        scalings=[current_scale],
        overlap_threshold=patch_config["overlap_threshold"],
        ignore_classes=patch_config.get("ignore_classes", []),
        seed_value=config["general"]["random_seed"],
        bbox_format=config["general"]["bbox_format"]
    )
    
    return str(attack_paths.images_dir)

def process_camo_attack(config, image_folder, annotation_folder, dir_manager, model_idx, current_scale, sam_predictor):
    """
    Process camouflage attack on images.
    """
    if not config['attacks']['camo_attack']['enabled']:
        return None
        
    # Use DirectoryManager to create attack directory
    attack_paths = dir_manager.create_attack_dir("camo", "XAI", model_idx, current_scale)

    generate_camouflage_images(
        image_dir=image_folder,
        label_dir=annotation_folder,
        output_dir=str(attack_paths.images_dir),
        sam_predictor=sam_predictor,
        alpha=current_scale,
        patch_size=8,
        num_patches=100,
        min_distance=10,
        max_distance=20,
        save_masks=True
    )
    
    return str(attack_paths.images_dir)

def process_noise_attack(config, image_folder, annotation_folder, dir_manager, model_idx, current_scale, sam_predictor):
    if not config["attacks"]["noise_attack"]["enabled"]:
        return None
    
    noise_config = config["attacks"]["noise_attack"]
    
    # Get the noise type from the global config
    noise_type = noise_config["noise_type"]
    
    # Use DirectoryManager to create attack directory
    attack_paths = dir_manager.create_attack_dir(
        "noise", 
        "XAI", 
        model_idx, 
        current_scale,
        {"type": noise_type}
    )

    if noise_config["targeted_attack"]:
        # Prepare noise parameters based on noise type
        noise_params = {}
        if noise_type == "gaussian":
            noise_params = {"mean": 0, "std": 25}
        elif noise_type == "speckle":
            noise_params = {"variance": 0.2}
        elif noise_type == "saltpepper":
            noise_params = {"salt_prob": 0.3, "pepper_prob": 0.3}
        
        generate_noise_attack_images(
            image_dir=image_folder,
            label_dir=annotation_folder,
            output_dir=str(attack_paths.images_dir),
            sam_predictor=sam_predictor,
            noise_type=noise_type,
            alpha=current_scale,
            save_masks=False,
            seed_value=42,
            **noise_params
        )
    else:
        process_images_with_noise(
            base_image_folder=image_folder,
            images_dir=str(attack_paths.images_dir),
            data_dir=str(attack_paths.data_dir),
            noise_type=noise_type,
            noise_level=current_scale,
            num_threads=noise_config.get("multithread", 1),
            seed_value=config["general"]["random_seed"]
        )
    
    return str(attack_paths.images_dir)

def process_resolution_attack(config, predictor, dir_manager, model_idx, current_scale):
    if not config["attacks"]["resolution_attack"]["enabled"]:
        return None
    
    resolution_config = config["attacks"]["resolution_attack"]
    
    # Use DirectoryManager to create attack directory
    attack_paths = dir_manager.create_attack_dir(
        "resolution", 
        "XAI", 
        model_idx, 
        current_scale
    )
    
    process_images_with_resolution(
        base_image_folder=predictor["image_dir"],
        images_dir=str(attack_paths.images_dir),
        data_dir=str(attack_paths.data_dir),
        scale_factor=current_scale,
        num_threads=resolution_config.get("multithread", 1),
        seed_value=config["general"]["random_seed"],

    )
    
    # Return the path to the scaled images directory
    return str(attack_paths.images_dir)

def main(config_path):

    try:
        with open(config_path, "rb") as f:
            config = tomli.load(f)
        logger.info(f'Successfully loaded TOML configuration from {config_path}')
    except tomli.TOMLDecodeError as e:
        logger.error(f'Error loading TOML configuration: {e}')
        return
    except FileNotFoundError:
        logger.error(f'Configuration file not found: {config_path}')
        return
    
    # --- CLEANUP SECTION ---
    # Clean up YOLO runs directory
    runs_dir = config['general']['runs_folder_loc']  
    if os.path.exists(runs_dir):
        print(f"Removing previous YOLO runs directory: {runs_dir}")
        shutil.rmtree(runs_dir)

    # Clean up experiment output directory
    experiment_name = None
    try:
        with open(config_path, "rb") as f:
            config = tomli.load(f)
        experiment_name = config['general']['experiment_name']
    except Exception:
        pass

    if experiment_name and os.path.exists(experiment_name):
        print(f"Removing previous experiment directory: {experiment_name}")
        shutil.rmtree(experiment_name)
    # --- END CLEANUP SECTION ---
    
    # Extract configuration from the restructured format
    experiment_name = config['general']['experiment_name']
    xai_models = config['models']['xai_models']
    non_xai_models = config['models']['nonxai_models']
    
    if len(xai_models) != len(non_xai_models):
        logging.error("Number of XAI and NONXAI models should be the same.")
        raise ValueError(f"Number of XAI and NONXAI models should be the same.")
    elif len(xai_models) == 0 or len(non_xai_models) == 0:
        logging.error("Number of XAI or NONXAI models cannot both be 0.")
        raise ValueError("Number of XAI or NONXAI models cannot both be 0.")
    
    # Initialize directory manager
    dir_manager = DirectoryManager(os.getcwd())
    dir_manager.setup_experiment(experiment_name, config_path)

    logging.info('Imported config file')

    # Initialize SAM if camouflage attack is enabled
    sam_predictor = None
    if config['attacks']['camo_attack']['enabled'] or config["attacks"]["noise_attack"]["targeted_attack"]:
        sam_predictor = initialize_sam(
            config['attacks']['camo_attack']['sam_checkpoint'],
            config['attacks']['camo_attack']['sam_model_type'],
            config['attacks']['camo_attack']['device']
        )

    # Process each attack type separately
    attack_types = {
        'patch_object': {
            'enabled': config['attacks']['patch_attack_object']['enabled'],
            'values': config['attacks']['patch_attack_object']['scaling_factors'],
            'process_func': process_patch_object_attack
        },
        'patch_part': {
            'enabled': config['attacks']['patch_attack_part']['enabled'],
            'values': config['attacks']['patch_attack_part']['scaling_factors'],
            'process_func': process_patch_part_attack
        },
        'camo': {
            'enabled': config['attacks']['camo_attack']['enabled'],
            'values': config['attacks']['camo_attack']['opacity_levels']['levels'],
            'process_func': process_camo_attack
        },
        'noise': {
            'enabled': config['attacks']['noise_attack']['enabled'],
            'values': config['attacks']['noise_attack']['noise_levels'],
            'process_func': process_noise_attack
        },
        'resolution': {
            'enabled': config['attacks']['resolution_attack']['enabled'],
            'values': config['attacks']['resolution_attack']['scale_factors'],
            'process_func': process_resolution_attack
        }
    }

    # Collect all enabled attacks and their values
    enabled_attacks = []
    for attack_type, attack_config in attack_types.items():
        if attack_config['enabled']:
            enabled_attacks.append((attack_type, attack_config))
        else:
            logger.info(f"Skipping {attack_type} attack as it is disabled")
    
    if not enabled_attacks:
        logger.warning("No attacks are enabled in the configuration")
        return
    
    # Find the maximum number of values across all enabled attacks to determine iteration count
    max_values = max(len(attack_config['values']) for _, attack_config in enabled_attacks)
    
    logger.info(f"Will run {max_values} iterations with {len(enabled_attacks)} enabled attack types")
    
    # Process each iteration with all enabled attacks
    for iter_num in range(1, max_values + 1):
        logger.info(f"=== Starting Iteration {iter_num} ===")
        
        # Create iteration directory
        iter_dir = dir_manager.create_iteration_dir(iter_num)
        
        all_attack_folders = []
        iteration_attack_paths = {}  # Store all attack paths for this iteration
        
        # Process each enabled attack type for this iteration
        for attack_type, attack_config in enabled_attacks:
            # Get the value for this iteration (cycle through values if fewer than max_values)
            value_index = (iter_num - 1) % len(attack_config['values'])
            current_value = attack_config['values'][value_index]
            
            logger.info(f"Processing {attack_type} attack with value {current_value}")
            
            # Create attack directories for all models
            attack_paths_map = {}
            for i in range(len(xai_models)):
                xai_attack_paths = dir_manager.create_attack_dir(attack_type, "XAI", i, current_value)
                nonxai_attack_paths = dir_manager.create_attack_dir(attack_type, "NONXAI", i, current_value)
                
                attack_paths_map[f"XAI_{i}"] = xai_attack_paths
                attack_paths_map[f"NONXAI_{i}"] = nonxai_attack_paths

            logger.info("after directory creation")
            
            # Store paths for later use in prediction and metrics
            iteration_attack_paths[attack_type] = {
                'value': current_value,
                'paths_map': attack_paths_map
            }
            logger.info("after  storing paths.")
            
            # Generate attack images (using the first model as reference)
            if len(xai_models) > 0:
                first_model = xai_models[0]
                
                if attack_type == 'camo' or attack_type == 'noise':
                    attack_folder = attack_config['process_func'](
                        config=config,
                        image_folder=first_model["image_dir"],
                        annotation_folder=first_model["label_file"],
                        dir_manager=dir_manager,
                        model_idx=0,  # Use first model as reference
                        current_scale=current_value,
                        sam_predictor=sam_predictor
                    )
                else: 
                    attack_folder = attack_config['process_func'](
                        config=config,
                        predictor=first_model,
                        dir_manager=dir_manager,
                        model_idx=0,  # Use first model as reference
                        current_scale=current_value
                    )

                if attack_folder:
                    if isinstance(attack_folder, list):
                        all_attack_folders.extend(attack_folder)
                    else:
                        all_attack_folders.append(attack_folder)

        logger.info(f"running prediction")

        # Run YOLO prediction on all attack folders for this iteration
        for attack_type, attack_info in iteration_attack_paths.items():
            current_value = attack_info['value']
            attack_paths_map = attack_info['paths_map']
            
            # Find the corresponding attack folder(s) for this attack type
            attack_folders_for_type = [f for f in all_attack_folders if f"attack_{attack_type}_scale{current_value}" in f]
            
            for model_type, models in [('XAI', xai_models), ('NONXAI', non_xai_models)]:
                for idx, model in enumerate(models):
                    model_path = model['model_path']
                    
                    for attack_folder in attack_folders_for_type:
                        conf_thresh = config['models']['prediction']['xai_conf_thresh'] if model_type == 'XAI' else config['models']['prediction']['nonxai_conf_thresh']
                        image_size = config['models']['prediction']['image_size']
                        batch_size = config['models']['prediction']['batch_size']
                        save_folder = f"{model_type}_{attack_type}_{current_value}_{idx}"

                        logger.info(f"Processing {model_type} model {idx} on {attack_type} attack")

                        # Get the attack directory paths from our pre-created mapping
                        attack_paths = attack_paths_map[f"{model_type}_{idx}"]
                        target_labels_dir = str(attack_paths.labels_dir)

                        predictor = YOLOPredictor(
                            model_path, str(attack_folder), conf_thresh, image_size, batch_size, save_folder, target_labels_dir)
                        labels_dir = predictor.predict()
                        if not labels_dir or not os.path.exists(labels_dir):
                            logger.error(f"Labels directory not found: {labels_dir}")
                            continue
                            
                        # Store prediction results in model for metrics generation
                        model[f"pred_file_{attack_type}"] = str(labels_dir)

                        # Post-processing for XAI models
                        if model_type == 'XAI':
                            post_processor = XaiPostProcessing(
                                id_name=config['classes']['nonxai_classes'],
                                association_dict=config['postprocessing']['hierarchical_classes']
                            )
                            input_folder = str(labels_dir)
                            output_folder = str(dir_manager.create_postprocessing_dir(attack_type, idx, current_value))
                            model[f"pred_file_{attack_type}"] = output_folder
                            
                            # Verify input folder exists before post-processing
                            if not os.path.exists(input_folder):
                                logger.error(f"Input folder for post-processing not found: {input_folder}")
                                continue
                                
                            post_processor.process_folder(input_folder, output_folder)
                            patch_dir(output_folder, output_folder)

        # Generate metrics for each attack type in this iteration
        xai_class_map = config['classes']['xai_classes']
        nonxai_class_map = config['classes']['nonxai_classes']
        classes_to_display = config['classes']['classes_to_display']['classes']
        color_config = config['metrics']['visualization']['color_config']
        stop_threshold = config['metrics']['termination']['stop_threshold']
        stop_metric = config['metrics']['termination']['target_metric']

        logging.info(f'Generating metrics for iteration {iter_num}')

        iteration_metrics = {}
        
        for attack_type, attack_info in iteration_attack_paths.items():
            current_value = attack_info['value']
            
            # Find the attack folder for this attack type
            attack_folders_for_type = [f for f in all_attack_folders if f"attack_{attack_type}_scale{current_value}" in f]
            
            if attack_folders_for_type:
                attack_folder = attack_folders_for_type[0]
                
                # Create temporary model_details with the correct pred_file for this attack
                temp_model_details = {
                    'XAI': [],
                    'NONXAI': []
                }
                
                for model_type, models in [('XAI', xai_models), ('NONXAI', non_xai_models)]:
                    for model in models:
                        temp_model = model.copy()
                        if f"pred_file_{attack_type}" in model:
                            temp_model["pred_file"] = model[f"pred_file_{attack_type}"]
                        temp_model_details[model_type].append(temp_model)
                
                # Generate metrics for this specific attack
                current_experiment_name = f"{experiment_name}_{attack_type}_{current_value}"
                
                xai_output_dir, nonxai_output_dir = generate_individual_metrics(
                    str(attack_folder),
                    temp_model_details, 
                    current_experiment_name, 
                    xai_class_map,
                    nonxai_class_map, 
                    classes_to_display,
                    bbox_format=config['general']['bbox_format']
                )
                
                average_metric = generate_combined_metrics(
                    str(attack_folder),
                    xai_output_dir, 
                    nonxai_output_dir, 
                    current_experiment_name, 
                    nonxai_class_map, 
                    classes_to_display, 
                    color_config,
                    stop_metric
                )
                
                iteration_metrics[attack_type] = average_metric
                logger.info(f"Average {stop_metric} for {attack_type} attack at value {current_value}: {average_metric}")
            else:
                logger.warning(f"No attack folders found for {attack_type} at value {current_value}")
                iteration_metrics[attack_type] = 0.0
        
        # Log summary for this iteration
        logger.info(f"=== Iteration {iter_num} Summary ===")
        for attack_type, metric in iteration_metrics.items():
            logger.info(f"{attack_type}: {metric}")
        
        logger.info(f"=== Completed Iteration {iter_num} ===\n")

    # Clean up temporary files after all processing is complete
    dir_manager.cleanup_temp_files()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process a TOML configuration file for stress testing.')
    parser.add_argument('-c', '--config_file', type=str, required=True, help='Path to the TOML configuration file')
    args = parser.parse_args()
    
    main(args.config_file) 