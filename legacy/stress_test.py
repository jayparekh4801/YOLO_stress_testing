import json
import os
import math
import shutil
import argparse

from patch_attack import process_images_with_dynamic_overlays
from predict import YOLOPredictor
from generate_metrics import generate_individual_metrics, generate_combined_metrics
from ship_detection_post_processing import ShipDetectionPostProcessing
from plane_detection_post_processing import PlaneDetectionPostProcessing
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

def main(config_path):
    with open(config_path, "r") as f:
        config = json.load(f)
    # Directories and paths
    experiment_name = config['experiment_name']
    base_output_dir = config['adv_patch']['patch_save_root']
    non_xai_models = config['model_details']['NONXAI']
    xai_models = config['model_details']['XAI']
    if len(xai_models) != len(non_xai_models):
        logging.error("Number of XAI and NONXAI models should be the same.")
        raise ValueError(f"Number of XAI and NONXAI models should be the same.")
    elif len(xai_models) == 0 or len(non_xai_models) == 0:
        logging.error("Number of XAI or NONXAI models cannot both be 0.")
        raise ValueError("Number of XAI or NONXAI models cannot both be 0.")
    current_increment = 0.0
    patch_increment = config['adv_patch']['patch_increment']
    first_attack_average = 0

    main_folder_name = f"{experiment_name}"
    if not os.path.exists(main_folder_name):
        os.mkdir(main_folder_name)

    logging.info('Imported config file')
    iter = 1

    while  True:
        iter_folder_name = f"{main_folder_name}/iter_{iter}"
        if not os.path.exists(iter_folder_name):
            os.mkdir(iter_folder_name)
            
        patches_folders = []
        for i,xai_model in enumerate(xai_models): 
            annotation_folder = xai_model["label_file"]  
            image_folder = xai_model["image_dir"]  

            target_folder = os.path.join(iter_folder_name,os.path.join(base_output_dir, f'patches_{current_increment}_xai_{i}'))
            patches_folders.append(target_folder)
            class_configurations = config['adv_patch']['patch_config']

            process_images_with_dynamic_overlays(
                base_image_folder=image_folder,
                annotation_folder=annotation_folder,
                target_folder=target_folder,
                class_configurations=class_configurations,
                num_threads=config['adv_patch']['multithread'],
                extensions=config['img_extension'],
                ignore_classes=config['adv_patch']['ignore_classes'],
                overlap_threshold=config['adv_patch']['overlap_threshold'],
                seed_value=config["random_seed"]
            )
        logging.info('Incrementally generating patches')

        # Incrementally generate adversarial patches 
        for key, val in config['adv_patch']['patch_config'].items():
            for i in range(len(config["adv_patch"]["patch_config"][key]["scalings"])):
                config["adv_patch"]["patch_config"][key]["scalings"][i] += patch_increment 
        print(f"running inference on patches{patch_increment}")


        for model_type, models in [('XAI', xai_models), ('NONXAI', non_xai_models)]:
            for idx, model in enumerate(models):
                model_path = model['model_path']
                image_dir = patches_folders[models.index(model)]
                conf_thresh = config['model_details']['xai_conf_thresh'] if model_type == 'XAI' else config['model_details']['non-xai_conf_thresh']
                image_size = config['model_details']['image_sz']
                batch_size = config['model_details']['batch_size']
                save_folder = f"{model_type}_{current_increment}_{idx}"

                print(save_folder)

                predictor = YOLOPredictor(
                    model_path, image_dir, conf_thresh, image_size, batch_size,save_folder)
                predictor.predict()
                
                src = os.path.join("runs/obb",save_folder)

                if not os.path.exists(src):
                    logging.error(f"Source directory does not exist.")
                    return
                
                dst = os.path.join(iter_folder_name,save_folder)
                model["pred_file"] =  os.path.join(dst,"labels")
                
                if not os.path.exists(dst):
                    os.makedirs(dst)
                
                try:
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                    logging.info(f"Successfully copied {src} to {dst}")

                    shutil.rmtree(src)
                except shutil.Error as e:
                    logging.error(f"Error occurred while copying directory: {e}")


                # Post-processing for XAI models
                if model_type == 'XAI':
                    post_processor = ShipDetectionPostProcessing(
                        config['nonxai_class_map'],
                        config['postprocessing']['association_dict'],
                        config['postprocessing']['main_class_parts_dict'] if 'main_class_parts_dict' in config['postprocessing'] else None
                    )
                    input_folder = os.path.join(dst,"labels")
                    postprocessed_folder = os.path.join(iter_folder_name,"xai_postprocessing")
                    if not os.path.exists(postprocessed_folder):
                        os.mkdir(postprocessed_folder)
                    if not os.path.exists(f"{postprocessed_folder}/xai_model_{idx}"):
                        os.mkdir(f"{postprocessed_folder}/xai_model_{idx}")
                    output_folder = os.path.join(postprocessed_folder, f'xai_model_{idx}')
                    model["pred_file"] = output_folder
                    post_processor.process_folder(input_folder, output_folder)

        # with open("modified_demo.json","w") as f:
        #     json.dump(config,f)

        # Generate metrics

        # with open("modified_demo.json", "r") as f:
        #     config = json.load(f)

        xai_class_map = config['xai_class_map']
        nonxai_class_map = config['nonxai_class_map']
        classes_to_display = config['metrics_evaluation']['classes_to_display']
        color_config = config['metrics_evaluation']['color_config']
        stop_threshold = config['metrics_evaluation']['stop_logic']['stop_threshold']
        stop_metric = config['metrics_evaluation']['stop_logic']['metric']

        logging.info('Metrics generation')

        xai_output_dir, nonxai_output_dir = generate_individual_metrics(iter_folder_name,
            config['model_details'], experiment_name, xai_class_map,nonxai_class_map, classes_to_display
        )
        average_metric = generate_combined_metrics(iter_folder_name,
            xai_output_dir, nonxai_output_dir, experiment_name, nonxai_class_map, classes_to_display, color_config, stop_metric
        )


        print(f"Average {stop_metric} at {current_increment}: {average_metric}")

        if first_attack_average:
            per_change = (average_metric-first_attack_average)/first_attack_average
            if per_change < 0 and abs(per_change) > stop_threshold:
                logging.info(f"Stopping further patch attacks : Metric dropped by {abs(per_change)*100} %")
                break
        else:
            first_attack_average = average_metric

        current_increment = current_increment + patch_increment
        iter += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process a configuration file.')
    parser.add_argument('-c', '--config_file', type=str, required=True, help='The path to the configuration file')
    args = parser.parse_args()
    
    main(args.config_file)