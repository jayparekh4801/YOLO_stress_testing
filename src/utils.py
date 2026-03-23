import os
import logging
from typing import List, Dict, Any
from config_loader import ConfigLoader

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('pipeline.log')
        ]
    )

def create_output_dirs(config_loader: ConfigLoader) -> None:
    """Create output directories for attacks."""
    logger = logging.getLogger(__name__)
    
    # Create base output directory
    base_dir = "output"
    os.makedirs(base_dir, exist_ok=True)
    
    # Create attack-specific directories
    for attack_type in ["patch_attack_object", "patch_attack_part", "camo_attack"]:
        if config_loader.get_attack_enabled(attack_type):
            output_dir = config_loader.get_attack_output_dir(attack_type)
            os.makedirs(output_dir, exist_ok=True)
            logger.info(f"Created output directory for {attack_type}: {output_dir}")

def get_supported_image_extensions(config_loader: ConfigLoader) -> List[str]:
    """Get list of supported image extensions from configuration."""
    return config_loader.get_img_extensions()

def get_experiment_name(config_loader: ConfigLoader) -> str:
    """Get experiment name from configuration."""
    return config_loader.get_experiment_name()

def get_random_seed(config_loader: ConfigLoader) -> int:
    """Get random seed from configuration."""
    return config_loader.get_random_seed()

def get_attack_config(config_loader: ConfigLoader, attack_type: str) -> Dict[str, Any]:
    """Get configuration for a specific attack type."""
    return config_loader.get_attack_config(attack_type)

def get_model_config(config_loader: ConfigLoader) -> Dict[str, Any]:
    """Get model configuration."""
    return config_loader.get_model_config()

def get_classes_config(config_loader: ConfigLoader) -> Dict[str, Any]:
    """Get classes configuration."""
    return config_loader.get_classes_config()

def get_postprocessing_config(config_loader: ConfigLoader) -> Dict[str, Any]:
    """Get postprocessing configuration."""
    return config_loader.get_postprocessing_config()

def get_metrics_config(config_loader: ConfigLoader) -> Dict[str, Any]:
    """Get metrics configuration."""
    return config_loader.get_metrics_config() 