import os
import shutil
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional, NamedTuple
from datetime import datetime

class AttackDirPaths(NamedTuple):
    """Container for attack directory paths"""
    attack_dir: Path
    data_dir: Path
    images_dir: Path
    labels_dir: Path  # XAI_labels or NONXAI_labels based on model type
    xai_labels_dir: Path
    nonxai_labels_dir: Path
    postprocessing_dir: Path

logger = logging.getLogger(__name__)

class DirectoryManager:
    """Centralized directory manager for the YOLO stress testing framework."""
    
    def __init__(self, base_workspace: str):
        """
        Initialize the DirectoryManager.
        
        Args:
            base_workspace: Base directory for all operations
        """
        self.base_workspace = Path(base_workspace)
        self.temp_dirs: List[Path] = []
        self.experiment_dir: Optional[Path] = None
        self.current_iter_dir: Optional[Path] = None
        
        # Ensure base workspace exists
        os.makedirs(self.base_workspace, exist_ok=True)
        
    def setup_experiment(self, experiment_name: str, config_path: str = None) -> Path:
        """
        Set up experiment directory structure.
        
        Args:
            experiment_name: Name of the experiment
            config_path: Path to the config file to copy
            
        Returns:
            Path to the experiment directory
        """
        self.experiment_dir = self.base_workspace / experiment_name
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # Copy config file if provided
        if config_path:
            config_dst = self.experiment_dir / "config.toml"
            shutil.copy2(config_path, config_dst)
            logger.info(f"Copied config file to: {config_dst}")
        
        logger.info(f"Created experiment directory: {self.experiment_dir}")
        return self.experiment_dir
    
    def create_iteration_dir(self, iter_num: int) -> Path:
        """
        Create directory for current iteration.
        
        Args:
            iter_num: Iteration number
            
        Returns:
            Path to the iteration directory
        """
        if not self.experiment_dir:
            raise ValueError("Experiment directory not set up. Call setup_experiment first.")
            
        self.current_iter_dir = self.experiment_dir / f"iter_{iter_num}"
        os.makedirs(self.current_iter_dir, exist_ok=True)
        logger.info(f"Created iteration directory: {self.current_iter_dir}")
        return self.current_iter_dir
    
    def create_attack_dir(self, attack_type: str, model_type: str, model_idx: int, scale: float, attack_params: dict = None) -> AttackDirPaths:
        """
        Create directory for attack outputs with attack-specific handling.
        
        Args:
            attack_type: Type of attack ('patch', 'camo', 'noise', or 'resolution')
            model_type: Type of model ('XAI' or 'NONXAI')
            model_idx: Index of the model
            scale: Current scale value
            attack_params: Optional dictionary of additional parameters to include in directory name
            
        Returns:
            AttackDirPaths: Named tuple containing all directory paths
        """
        if not self.current_iter_dir:
            raise ValueError("Iteration directory not set up. Call create_iteration_dir first.")
        
        # Create a timestamp for traceability
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create attack-specific directory structure (shared by all models)
        attack_dir = self.current_iter_dir / f"attack_{attack_type}_scale{scale}"
        data_dir = attack_dir / "data"
        images_dir = attack_dir / "images"
        xai_labels_dir = attack_dir / f"XAI_model{model_idx}_labels"
        nonxai_labels_dir = attack_dir / f"NONXAI_model{model_idx}_labels"
        params_dir = attack_dir / "parameters"
        postprocessing_dir = attack_dir / "postprocessing"
        
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(xai_labels_dir, exist_ok=True)
        os.makedirs(nonxai_labels_dir, exist_ok=True)
        os.makedirs(params_dir, exist_ok=True)
        os.makedirs(postprocessing_dir, exist_ok=True)
        
        # Save attack metadata with paths
        metadata = {
            "attack_type": attack_type,
            "model_type": model_type,
            "model_idx": model_idx,
            "scale": scale,
            "timestamp": timestamp,
            "attack_params": attack_params,
            "paths": {
                "attack_dir": str(attack_dir),
                "data_dir": str(data_dir),
                "images_dir": str(images_dir),
                "xai_labels_dir": str(xai_labels_dir),
                "nonxai_labels_dir": str(nonxai_labels_dir),
                "postprocessing_dir": str(postprocessing_dir)
            }
        }
        
        # Save consolidated metadata
        with open(attack_dir / "attack_metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)
        
        logger.info(f"Created attack directory structure for {attack_type}: {attack_dir}")
        
        # Determine the appropriate labels directory based on model type
        labels_dir = xai_labels_dir if model_type == "XAI" else nonxai_labels_dir
        
        # Return structured paths
        return AttackDirPaths(
            attack_dir=attack_dir,
            data_dir=data_dir,
            images_dir=images_dir,
            labels_dir=labels_dir,
            xai_labels_dir=xai_labels_dir,
            nonxai_labels_dir=nonxai_labels_dir,
            postprocessing_dir=postprocessing_dir
        )
    

    
    def create_postprocessing_dir(self, attack_type: str, model_idx: int, scale: float) -> Path:
        """
        Create directory for XAI post-processing outputs within the attack directory.
        
        Args:
            attack_type: Type of attack ('patch', 'camo', 'noise', or 'resolution')
            model_idx: Index of the XAI model
            scale: Current scale value
            
        Returns:
            Path to the post-processing directory
        """
        if not self.current_iter_dir:
            raise ValueError("Iteration directory not set up. Call create_iteration_dir first.")
            
        # Find the corresponding attack directory (new simplified structure)
        attack_dir = self.current_iter_dir / f"attack_{attack_type}_scale{scale}"
        postproc_dir = f"{attack_dir}/XAI_model{model_idx}_labels/postprocessing"
        
        # Ensure the directory exists (it should already be created by create_attack_dir)
        os.makedirs(postproc_dir, exist_ok=True)
        logger.info(f"Using post-processing directory: {postproc_dir}")
        return postproc_dir
    
    def register_temp_dir(self, temp_dir: Path):
        """
        Register a temporary directory for later cleanup.
        
        Args:
            temp_dir: Path to temporary directory
        """
        self.temp_dirs.append(Path(temp_dir))
        logger.debug(f"Registered temporary directory: {temp_dir}")
    
    def cleanup_temp_files(self):
        """Rename temporary directories to indicate they are completed."""
        for temp_dir in self.temp_dirs:
            if temp_dir.exists():
                try:
                    # Create a new name with _completed suffix
                    new_name = str(temp_dir) + "_completed"
                    os.rename(temp_dir, new_name)
                    logger.info(f"Renamed directory to indicate completion: {new_name}")
                except Exception as e:
                    logger.error(f"Failed to rename {temp_dir}: {e}")
        
        # Clear the list after cleanup
        self.temp_dirs = []
    
    def move_yolo_outputs(self, runs_folder_loc, save_folder):
        """
        Move YOLO outputs from runs folder to experiment directory.
        Returns the destination directory path.
        """
        try:
            if not self.current_iter_dir:
                logger.error("Iteration directory not set up")
                return None
            
            # Create the source and destination paths
            src = os.path.join(runs_folder_loc, save_folder)
            dst = self.current_iter_dir / save_folder
            
            # Ensure source exists
            if not os.path.exists(src):
                logger.error(f"Source directory not found: {src}")
                return None
            
            # Create destination directory if it doesn't exist
            os.makedirs(dst, exist_ok=True)
            
            # Move the files
            if os.path.exists(src):
                # Move labels directory if it exists
                labels_src = os.path.join(src, 'labels')
                if os.path.exists(labels_src):
                    labels_dst = dst / 'labels'
                    os.makedirs(labels_dst, exist_ok=True)
                    for file in os.listdir(labels_src):
                        src_file = os.path.join(labels_src, file)
                        dst_file = labels_dst / file
                        shutil.copy2(src_file, dst_file)
                
                # Clean up the source directory
                shutil.rmtree(src)
            
            return dst
        
        except Exception as e:
            logger.error(f"Error moving YOLO outputs: {str(e)}")
            return None

    def get_labels_dir(self, dst):
        """
        Get the path to the labels directory.
        """
        try:
            if not dst:
                logger.error("Destination directory is None")
                return None
            
            labels_dir = dst / 'labels'
            if not os.path.exists(labels_dir):
                logger.error(f"Labels directory not found: {labels_dir}")
                return None
            
            return labels_dir
        
        except Exception as e:
            logger.error(f"Error getting labels directory: {str(e)}")
            return None 