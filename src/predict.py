import os
from pathlib import Path
from ultralytics import YOLO

class YOLOPredictor:
    def __init__(self, model_path, image_dir, conf_thresh, image_size, batch_size, save_dir, labels_dir=None, agnostic_nms=False,
                  save_txt=True, save_conf=True):
        """
        Initialize the YOLOPredictor class.

        Args:
            model_path (str): The path to the trained YOLO model file.
            image_dir (str): The directory containing the images to make predictions on.
            conf_thresh (float): The confidence threshold for object detection.
            image_size (int): The size to which the input images should be resized.
            batch_size (int): The batch size for processing images.
            save_dir (str): The directory name for YOLO's internal save structure.
            labels_dir (str, optional): Direct path to save labels. If provided, labels will be moved here after prediction.
            save_txt (bool): Whether to save the predicted labels and coordinates in a text file.
            save_conf (bool): Whether to save the confidence scores along with the predicted labels.
            agnostic_nms (bool): Whether to use class-agnostic non-maximum suppression.
        """
        self.model = YOLO(model_path)
        self.image_dir = image_dir
        self.conf_thresh = conf_thresh
        self.image_size = image_size
        self.batch_size = batch_size
        self.save_txt = save_txt
        self.save_conf = save_conf
        self.agnostic_nms = agnostic_nms
        self.save_dir = save_dir
        self.labels_dir = labels_dir

    def predict(self):
        """
        Perform object detection on the images in the specified directory using the YOLO model.

        This method runs the YOLO model on the images in the specified directory using the
        provided configuration. The predicted bounding boxes, labels, and confidence scores
        are saved according to the specified options.
        
        Returns:
            str: Path to the directory containing the saved labels
        """
        results = self.model.predict(
            source=self.image_dir,
            save_txt=self.save_txt,
            save_conf=self.save_conf,
            imgsz=self.image_size,
            agnostic_nms=self.agnostic_nms,
            conf=self.conf_thresh,
            batch=self.batch_size,
            name=self.save_dir,
            verbose=True  # Enable verbose output to show detection results
        )
        
        # If labels_dir is specified, move labels there and return that path
        if self.labels_dir:
            import shutil
            
            # Get the default YOLO output path (usually runs/detect/name/labels)
            runs_path = Path("runs") / "detect" / self.save_dir / "labels"
            if not runs_path.exists():
                # Try OBB format
                runs_path = Path("runs") / "obb" / self.save_dir / "labels"
            
            if runs_path.exists():
                # Ensure target directory exists
                os.makedirs(self.labels_dir, exist_ok=True)
                
                # Move all label files
                for label_file in runs_path.glob("*.txt"):
                    dest_file = Path(self.labels_dir) / label_file.name
                    shutil.move(str(label_file), str(dest_file))
                
                # Clean up the runs directory
                shutil.rmtree(runs_path.parent, ignore_errors=True)
                
                return self.labels_dir
            else:
                print(f"Warning: Could not find YOLO output at {runs_path}")
                return None
        
        # If no labels_dir specified, return the default YOLO output path
        runs_path = Path("runs") / "detect" / self.save_dir / "labels"
        if not runs_path.exists():
            runs_path = Path("runs") / "obb" / self.save_dir / "labels"
        
        return str(runs_path) if runs_path.exists() else None