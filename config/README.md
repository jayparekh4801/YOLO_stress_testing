# TOML Configuration Guide

This document provides a comprehensive explanation of all configuration options available in the YOLO stress testing framework.

## 📋 Configuration Overview

The configuration file (`config.toml`) is organized into six main sections:
1. **[general](#1-general-settings)** - Basic framework settings
2. **[attacks](#2-attack-settings)** - Adversarial attack configurations
3. **[classes](#3-class-definitions)** - Class mappings and display settings
4. **[postprocessing](#4-postprocessing-settings)** - XAI model post-processing
5. **[models](#5-model-settings)** - YOLO model paths and prediction settings
6. **[metrics](#6-metrics-settings)** - Evaluation and visualization settings

---

## 1. General Settings

### Basic Configuration
```toml
[general]
experiment_name = "my_experiment_v1"     # Name for output directory
random_seed = 1201                       # Seed for reproducible results
runs_folder_loc = "/path/to/yolo/runs"   # YOLO temporary output directory
img_extension = [".jpg", ".png", ".bmp"] # Supported image formats
```

### Parameters Explained
- **`experiment_name`** *(string)*: Name of the experiment, used as the main output directory name
- **`random_seed`** *(integer)*: Random seed for reproducibility across runs (affects patch generation, noise, etc.)
- **`runs_folder_loc`** *(string)*: Path where YOLO stores temporary run files (automatically cleaned up)
- **`img_extension`** *(array of strings)*: Supported image file extensions
  - Supported: `".bmp"`, `".jpg"`, `".jpeg"`, `".png"`, `".tif"`, `".tiff"`, `".webp"`

---

## 2. Attack Settings

### 2.1 Legacy Patch Attack (DEPRECATED)

⚠️ **DEPRECATED**: The legacy `attacks.patch_attack` configuration is no longer supported.

**Migration Required**: Use the new dual patch attack system instead:
- `attacks.patch_attack_object` for direct object targeting
- `attacks.patch_attack_part` for hierarchical part-based attacks

See sections 2.2 and 2.3 below for the new patch attack configurations.

#### Parameters Explained
- **`enabled`** *(boolean)*: Enable or disable patch attacks
- **`scaling_factors`** *(array of floats)*: Patch size multipliers relative to object size (0.0-1.0)
- **`output_dir`** *(string)*: Output directory name (legacy, now handled by directory manager)
- **`multithread`** *(integer)*: Number of parallel threads for processing (1-32 recommended)
- **`ignore_classes`** *(array of integers)*: Class IDs to skip during patch attacks
- **`class_id`** *(integer)*: Target class ID for specific configuration
- **`configs`** *(array of strings)*: Patch placement strategies:
  - `"center"`: Place patch at object center
  - `"corners"`: Place patches at object corners
  - `"midpoints"`: Place patches at edge midpoints
- **`selection_rate`** *(float)*: Probability of attacking objects of this class (0.0-1.0)

### 2.2 Camouflage Attack Configuration

#### Basic Settings
```toml
[attacks.camo_attack]
enabled = true                          # Enable/disable camouflage attacks
sam_checkpoint = "path/to/sam_model.pth" # Path to SAM model file
sam_model_type = "vit_h"                # SAM model architecture
device = "cuda"                         # Device for SAM inference
output_dir = "camo_outputs"             # Output directory name
multithread = 4                         # Number of parallel threads
ignore_classes = [3, 4, 5]             # Class IDs to skip
```

#### SAM Model Options
- **`sam_model_type`** *(string)*: SAM architecture variant:
  - `"vit_h"`: ViT-Huge (most accurate, slowest)
  - `"vit_l"`: ViT-Large (balanced)
  - `"vit_b"`: ViT-Base (fastest, least accurate)

#### Device Options
- **`device`** *(string)*: Inference device:
  - `"cuda"`: GPU acceleration (recommended)
  - `"cpu"`: CPU inference (slower)

#### Opacity Levels
```toml
[attacks.camo_attack.opacity_levels]
levels = [0.25, 0.5, 0.75, 1.0]        # Camouflage opacity values
```

#### Overlap Thresholds (Optional)
```toml
[attacks.camo_attack.overlap_thresholds]
thresholds = [0.6, 0.7, 0.8]           # Object overlap thresholds
```

#### Per-Class Attack Configuration
```toml
[[attacks.camo_attack.config_by_class]]
class_id = 0                            # Target class ID
attack_type = "patch"                   # Attack method
patch_size = 16                         # Patch size in pixels
color = [128, 128, 128]                 # RGB color for color attacks
gamma_value = 0.5                       # Gamma correction value
selection_rate = 1.0                    # Attack probability (0.0-1.0)
```

#### Attack Types
- **`attack_type`** *(string)*: Camouflage method:
  - `"patch"`: Random patch overlay
  - `"color"`: Color modification
  - `"gamma"`: Gamma correction adjustment

### 2.3 Noise Attack Configuration

```toml
[attacks.noise_attack]
enabled = true                          # Enable/disable noise attacks
noise_type = "gaussian"                 # Type of noise to apply
noise_levels = [0.1, 0.3, 0.5, 0.7]   # Noise intensity levels
output_dir = "noise_outputs"           # Output directory name
multithread = 16                       # Number of parallel threads
```

#### Noise Types
- **`noise_type`** *(string)*: Noise algorithm:
  - `"gaussian"`: Gaussian (normal) noise
  - `"saltpepper"`: Salt and pepper noise
  - `"poisson"`: Poisson noise
  - `"speckle"`: Speckle noise
  - `"localvar"`: Local variance noise

#### Parameters
- **`noise_levels`** *(array of floats)*: Noise intensity values (0.0-1.0)
  - 0.0 = no noise, 1.0 = maximum noise

### 2.4 Resolution Attack Configuration

```toml
[attacks.resolution_attack]
enabled = true                          # Enable/disable resolution attacks
scale_factors = [0.3, 0.5, 0.7, 0.9]  # Resolution scaling factors
output_dir = "resolution_outputs"      # Output directory name
multithread = 16                       # Number of parallel threads
```

#### Parameters
- **`scale_factors`** *(array of floats)*: Resolution multipliers (0.1-1.0)
  - 0.1 = 10% of original resolution, 1.0 = full resolution

---

## 3. Class Definitions

### 3.1 XAI Classes
```toml
[classes.xai_classes]
0 = "Warship"
1 = "Merchant"
2 = "Warship_destroyer"
# ... continue for all XAI classes
```

### 3.2 Non-XAI Classes
```toml
[classes.nonxai_classes]
0 = "Warship"
1 = "Merchant"
2 = "Warship_destroyer"
# ... continue for all non-XAI classes
```

### 3.3 Display Classes
```toml
[classes.classes_to_display]
classes = [
    "Warship",
    "Merchant",
    "Warship_destroyer",
    # ... classes to include in metrics
]
```

#### Parameters Explained
- **XAI/Non-XAI Classes**: Map class IDs (integers) to class names (strings)
- **Classes to Display**: List of class names to include in generated metrics and visualizations

---

## 4. Postprocessing Settings

### Parts Associations
```toml
[postprocessing.parts_associations.7]
classes = [22]                          # Parent class 7 has child class 22

[postprocessing.parts_associations.12]
classes = [31, 32]                      # Parent class 12 has children 31, 32

[postprocessing.parts_associations.14]
classes = [33, 34]                      # Parent class 14 has children 33, 34
```

#### Parameters Explained
- **Parts Associations**: Define hierarchical relationships between parent and child classes
- **Format**: `[postprocessing.parts_associations.{parent_class_id}]`
- **`classes`**: Array of child class IDs that belong to the parent

---

## 5. Model Settings

### 5.1 Prediction Settings
```toml
[models.prediction]
xai_conf_thresh = 0.25                  # XAI model confidence threshold
nonxai_conf_thresh = 0.25               # Non-XAI model confidence threshold
image_size = 1280                       # Input image size for YOLO
batch_size = 4                          # Batch size for predictions
```

#### Parameters Explained
- **`xai_conf_thresh`** *(float)*: Confidence threshold for XAI model predictions (0.0-1.0)
- **`nonxai_conf_thresh`** *(float)*: Confidence threshold for Non-XAI model predictions (0.0-1.0)
- **`image_size`** *(integer)*: Input image size for YOLO models (common: 640, 1280)
- **`batch_size`** *(integer)*: Number of images processed simultaneously

### 5.2 XAI Models
```toml
[[models.xai_models]]
model_path = "/path/to/xai_model_1.pt"  # Path to YOLO model file
label_file = "/path/to/labels_1"        # Ground truth labels directory
image_dir = "/path/to/images_1"         # Input images directory

[[models.xai_models]]
model_path = "/path/to/xai_model_2.pt"
label_file = "/path/to/labels_2"
image_dir = "/path/to/images_2"
```

### 5.3 Non-XAI Models
```toml
[[models.nonxai_models]]
model_path = "/path/to/nonxai_model_1.pt"
label_file = "/path/to/labels_1"
image_dir = "/path/to/images_1"

[[models.nonxai_models]]
model_path = "/path/to/nonxai_model_2.pt"
label_file = "/path/to/labels_2"
image_dir = "/path/to/images_2"
```

#### Parameters Explained
- **`model_path`** *(string)*: Path to the YOLO model weights file (.pt format)
- **`label_file`** *(string)*: Directory containing ground truth label files (.txt format)
- **`image_dir`** *(string)*: Directory containing input images

#### Requirements
- Equal number of XAI and Non-XAI models required
- Each model must have corresponding label and image directories
- Label files must use YOLO OBB format

---

## 6. Metrics Settings

### 6.1 Visualization Color Configuration
```toml
[metrics.visualization.color_config.low]
lt = 0                                  # Values less than 0% are "low"

[metrics.visualization.color_config.medium]
lt = 10                                 # Values less than 10% are "medium"
gt = 0                                  # Values greater than 0% are "medium"

[metrics.visualization.color_config.high]
gt = 10                                 # Values greater than 10% are "high"
```

#### Color Coding
- **Low**: Red highlighting (poor performance)
- **Medium**: Yellow highlighting (moderate performance)
- **High**: Green highlighting (good performance)

### 6.2 Termination Settings
```toml
[metrics.termination]
stop_threshold = 0.5                    # Threshold for early stopping
target_metric = "mAP50"                 # Primary evaluation metric
```

#### Available Metrics
- **`target_metric`** *(string)*: Primary metric for evaluation:
  - `"mAP50"`: Mean Average Precision at IoU 0.5
  - `"mAP50-95"`: Mean Average Precision across IoU 0.5-0.95
  - `"Precision"`: Precision score
  - `"Recall"`: Recall score
  - `"F1-score"`: F1 score

---

## 🔧 Configuration Validation

### Validation Rules

#### Required Sections
All six main sections must be present:
- `[general]`
- `[attacks.*]`
- `[classes.*]`
- `[postprocessing.*]`
- `[models.*]`
- `[metrics.*]`

#### Attack Validation
- At least one attack must be enabled
- Scaling factors must be between 0.0 and 1.0
- Thread counts must be positive integers
- SAM checkpoint must exist if camouflage attack is enabled

#### Model Validation
- Equal number of XAI and Non-XAI models required
- All model paths must exist and be accessible
- Label and image directories must exist
- Confidence thresholds must be between 0.0 and 1.0

#### Class Validation
- Class IDs must be consistent across XAI and Non-XAI definitions
- Classes to display must exist in class definitions
- Post-processing associations must reference valid class IDs

### Running Validation
```bash
python validate_config.py config.toml
```

---

## 📝 Example Configurations

### Minimal Configuration
```toml
[general]
experiment_name = "test_run"
random_seed = 42
runs_folder_loc = "./runs"
img_extension = [".jpg", ".png"]

# [attacks.patch_attack] - DEPRECATED: Use patch_attack_object or patch_attack_part instead

[attacks.patch_attack_object]
enabled = true
scaling_factors = [0.5]
multithread = 1

[[attacks.patch_attack_object.config_by_class]]
class_id = 0
configs = ["center"]
selection_rate = 1.0

[attacks.noise_attack]
enabled = false

[attacks.resolution_attack]
enabled = false

[attacks.camo_attack]
enabled = false

[classes.xai_classes]
0 = "object"

[classes.nonxai_classes]
0 = "object"

[classes.classes_to_display]
classes = ["object"]

[models.prediction]
xai_conf_thresh = 0.25
nonxai_conf_thresh = 0.25
image_size = 640
batch_size = 1

[[models.xai_models]]
model_path = "./models/xai.pt"
label_file = "./labels"
image_dir = "./images"

[[models.nonxai_models]]
model_path = "./models/nonxai.pt"
label_file = "./labels"
image_dir = "./images"

[metrics.termination]
stop_threshold = 0.5
target_metric = "mAP50"

[metrics.visualization.color_config.low]
lt = 30

[metrics.visualization.color_config.medium]
gt = 30
lt = 70

[metrics.visualization.color_config.high]
gt = 70
```

### High-Performance Configuration
```toml
[general]
experiment_name = "full_evaluation_v2"
random_seed = 1337
runs_folder_loc = "/tmp/yolo_runs"
img_extension = [".jpg", ".png", ".bmp", ".tiff"]

# [attacks.patch_attack] - DEPRECATED: Use patch_attack_object or patch_attack_part instead

[attacks.patch_attack_object]
enabled = true
scaling_factors = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
multithread = 32

[[attacks.patch_attack_object.config_by_class]]
class_id = 0
configs = ["center", "corners", "midpoints"]
selection_rate = 1.0

[attacks.noise_attack]
enabled = true
noise_type = "gaussian"
noise_levels = [0.05, 0.1, 0.2, 0.3, 0.5]
multithread = 32

[attacks.resolution_attack]
enabled = true
scale_factors = [0.2, 0.4, 0.6, 0.8]
multithread = 32

[attacks.camo_attack]
enabled = true
sam_checkpoint = "./models/sam_vit_h_4b8939.pth"
sam_model_type = "vit_h"
device = "cuda"
multithread = 8

[attacks.camo_attack.opacity_levels]
levels = [0.1, 0.25, 0.5, 0.75, 1.0]

[[attacks.camo_attack.config_by_class]]
class_id = 0
attack_type = "patch"
patch_size = 32
selection_rate = 1.0

[models.prediction]
xai_conf_thresh = 0.25
nonxai_conf_thresh = 0.25
image_size = 1280
batch_size = 8

# Multiple model configurations...
```

---

## 🚨 Common Issues and Solutions

### 1. Path Issues
**Problem**: Model or directory paths not found
**Solution**: 
- Use absolute paths or paths relative to the project root
- Ensure all referenced files and directories exist
- Use forward slashes (/) for cross-platform compatibility

### 2. Memory Issues
**Problem**: CUDA out of memory errors
**Solution**:
- Reduce `batch_size` in model prediction settings
- Use smaller `image_size` 
- Reduce `multithread` counts for attacks
- Consider using CPU (`device = "cpu"`) for SAM

### 3. Performance Issues
**Problem**: Slow processing
**Solution**:
- Increase `multithread` values (up to CPU core count)
- Use GPU for SAM (`device = "cuda"`)
- Optimize `batch_size` for your hardware
- Consider using smaller SAM model (`"vit_b"` instead of `"vit_h"`)

### 4. Configuration Errors
**Problem**: Validation failures
**Solution**:
- Run `python validate_config.py config.toml` to identify issues
- Ensure all required sections are present
- Check data types match expected formats
- Verify class ID consistency across sections

---

## 🔗 Related Documentation

- **[Main README](../README.md)**: Framework overview and usage
- **[Directory Management](../docs/DIRECTORY_MANAGEMENT.md)**: Output structure details
- **[Migration Guide](../docs/migration_guide.md)**: Upgrading configurations