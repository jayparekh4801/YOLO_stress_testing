import argparse
from stress_test import main as run_main_script
import os
import shutil
import tomli
import tomli_w

def modify_config(config_path, experiment_name, xai_conf_thresh, nonxai_conf_thresh):
    with open(config_path, "rb") as f:
        config = tomli.load(f)

    config['general']['experiment_name'] = experiment_name
    config['models']['prediction']['xai_conf_thresh'] = xai_conf_thresh
    config['models']['prediction']['nonxai_conf_thresh'] = nonxai_conf_thresh

    with open(config_path, "wb") as f:
        tomli_w.dump(config, f)
    print(f"Updated configuration in {config_path}")

def validate_conf_thresholds(thresholds):
    for thresh in thresholds:
        if not (0 <= thresh <= 1):
            raise ValueError(f"Threshold {thresh} is not between 0 and 1")

def main():
    parser = argparse.ArgumentParser(description="Run stress tests with configurable confidence thresholds using TOML configuration.")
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
    config_path = "config/config.toml"
    try:
        with open(config_path, "rb") as f:
            config = tomli.load(f)
            base_experiment_name = config['general']['experiment_name']
    except FileNotFoundError:
        print(f"Error: Configuration file {config_path} not found.")
        return
    except tomli.TOMLDecodeError as e:
        print(f"Error parsing TOML configuration file: {e}")
        return
    for conf_thresh in conf_thresholds:
        experiment_name = f"{base_experiment_name}_{conf_thresh}"
        modify_config(config_path, experiment_name, conf_thresh, conf_thresh)
        print(f"Running experiment: {experiment_name}")
        run_main_script(config_path)

if __name__ == "__main__":
    main() 