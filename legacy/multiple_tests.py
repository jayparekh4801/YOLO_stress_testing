import json
import argparse
from stress_test import main as run_main_script
import os
import shutil

def modify_config(config_path, experiment_name, xai_conf_thresh, nonxai_conf_thresh):
    with open(config_path, "r") as f:
        config = json.load(f)

    config['experiment_name'] = experiment_name
    config['model_details']['xai_conf_thresh'] = xai_conf_thresh
    config['model_details']['non-xai_conf_thresh'] = nonxai_conf_thresh

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

def validate_conf_thresholds(thresholds):
    for thresh in thresholds:
        if not (0 <= thresh <= 1):
            raise ValueError(f"Threshold {thresh} is not between 0 and 1")

def main():
    parser = argparse.ArgumentParser(description="Run stress tests with configurable confidence thresholds.")
    parser.add_argument(
        'conf_thresholds',
        type=float,
        nargs='+',
        help='List of confidence thresholds between 0 and 1.'
    )
    
    args = parser.parse_args()
    conf_thresholds = args.conf_thresholds

    # Validate thresholds
    validate_conf_thresholds(conf_thresholds)

    config_path = "90-10.json"
    
    with open(config_path, "r") as f:
        config = json.load(f)
        base_experiment_name = "9010kfold"

    for conf_thresh in conf_thresholds:
        experiment_name = f"{base_experiment_name}_{conf_thresh}"
        modify_config(config_path, experiment_name, conf_thresh, conf_thresh)
        
        print(f"Running experiment: {experiment_name}")
        run_main_script(config_path)
        # shutil.move('runs', f"runs_{config['experiment_name']}")

if __name__ == "__main__":
    main()
