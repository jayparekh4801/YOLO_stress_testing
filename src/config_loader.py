import os
import tomli
import tomli_w
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

class ConfigLoader:
    def __init__(self, config_path: str = "config/config.toml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from TOML file."""
        try:
            with open(self.config_path, "rb") as f:
                return tomli.load(f)
        except Exception as e:
            logger.error(f"Error loading config from {self.config_path}: {str(e)}")
            raise

    def save_config(self, config: Dict[str, Any], path: Optional[str] = None) -> None:
        """Save configuration to TOML file."""
        try:
            save_path = path or self.config_path
            with open(save_path, "wb") as f:
                tomli_w.dump(config, f)
        except Exception as e:
            logger.error(f"Error saving config to {save_path}: {str(e)}")
            raise

    def get_attack_config(self, attack_type: str) -> Dict[str, Any]:
        """Get configuration for a specific attack type."""
        return self.config.get("attacks", {}).get(attack_type, {})

    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.config.get("models", {})

    def get_classes_config(self) -> Dict[str, Any]:
        """Get classes configuration."""
        return self.config.get("classes", {})

    def get_postprocessing_config(self) -> Dict[str, Any]:
        """Get postprocessing configuration."""
        return self.config.get("postprocessing", {})

    def get_metrics_config(self) -> Dict[str, Any]:
        """Get metrics configuration."""
        return self.config.get("metrics", {})

    def get_general_config(self) -> Dict[str, Any]:
        """Get general configuration."""
        return self.config.get("general", {})

    def get_all_config(self) -> Dict[str, Any]:
        """Get the entire configuration."""
        return self.config

    def update_config(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        def deep_update(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
            for k, v in u.items():
                if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                    d[k] = deep_update(d[k], v)
                else:
                    d[k] = v
            return d

        self.config = deep_update(self.config, updates)
        self.save_config(self.config)

    def get_xai_models(self) -> List[Dict[str, str]]:
        """Get list of XAI model configurations."""
        return self.config.get("models", {}).get("xai_models", [])

    def get_nonxai_models(self) -> List[Dict[str, str]]:
        """Get list of non-XAI model configurations."""
        return self.config.get("models", {}).get("nonxai_models", [])

    def get_prediction_config(self) -> Dict[str, Any]:
        """Get prediction configuration."""
        return self.config.get("models", {}).get("prediction", {})

    def get_attack_enabled(self, attack_type: str) -> bool:
        """Check if a specific attack type is enabled."""
        return self.config.get("attacks", {}).get(attack_type, {}).get("enabled", False)

    def get_attack_output_dir(self, attack_type: str) -> str:
        """Get output directory for a specific attack type."""
        return self.config.get("attacks", {}).get(attack_type, {}).get("output_dir", "adv_images")

    def get_attack_multithread(self, attack_type: str) -> int:
        """Get multithreading configuration for a specific attack type."""
        return self.config.get("attacks", {}).get(attack_type, {}).get("multithread", 1)

    def get_experiment_name(self) -> str:
        """Get experiment name from configuration."""
        return self.config.get("general", {}).get("experiment_name", "default_experiment")

    def get_random_seed(self) -> int:
        """Get random seed from configuration."""
        return self.config.get("general", {}).get("random_seed", 42)

    def get_img_extensions(self) -> List[str]:
        """Get supported image extensions from configuration."""
        return self.config.get("general", {}).get("img_extension", [".jpg", ".jpeg", ".png"]) 