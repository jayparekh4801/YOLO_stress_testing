# YOLO Stress Testing Framework

A comprehensive framework for stress testing YOLO object detection models using multiple adversarial attack methods with automated metrics evaluation and comparison.

## 🚀 Quick Start

### Prerequisites
1. **SAM Model Download** (required for camouflage attacks):
2. **Python 3.8+** with pip
3. **GPU recommended** for faster processing

### SAM Setup for Camouflage Attacks
1. Download one of the SAM models:
   - **ViT-H (recommended)**: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth`
   - ViT-L: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth`
   - ViT-B: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`
2. Place the downloaded model in `src/attacks/camo_utils/` directory
3. Update configuration:
```toml
[attacks.camo_attack]
enabled = true
sam_checkpoint = "src/attacks/camo_utils/sam_vit_h_4b8939.pth"
sam_model_type = "vit_h"  # or "vit_l", "vit_b"
device = "cuda"  # or "cpu"
```

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd YOLO_stress_testing

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage
```bash
# Run stress testing with default configuration
python stress_test.py -c config/config.toml

# Run with custom configuration
python stress_test.py -c config/my_config.toml
```

## 📁 Repository Structure

```
YOLO_stress_testing/
├── src/                           # Source code
│   ├── attacks/                   # Attack implementations
│   │   ├── patch_attack.py        # Dynamic patch overlay attacks
│   │   ├── noise_attack.py        # Gaussian, salt-pepper, poisson noise
│   │   ├── resolution_attack.py   # Image resolution reduction
│   │   ├── camo_attack.py         # SAM-based camouflage attacks
│   │   └── camo_utils/            # Camouflage utilities and SAM integration
│   ├── bbox_utils.py              # Bounding box format conversion utilities
│   ├── generate_metrics.py        # Metrics calculation and evaluation
│   ├── predict.py                 # YOLO model prediction wrapper
│   ├── directory_manager.py       # Centralized directory management
│   ├── xai_post_processing.py     # XAI model output post-processing
│   ├── config_loader.py           # Configuration file handling
│   └── utils.py                   # Utility functions
├── config/                        # Configuration files
│   ├── config.toml               # Main configuration (template)
│   ├── config-kedar.toml         # User-specific configurations
│   ├── config-jay.toml
│   └── Config.md                 # Configuration documentation
├── docs/                         # Documentation
│   ├── DIRECTORY_MANAGEMENT.md   # Directory structure details
│   └── migration_guide.md        # Migration guides
├── stress_test.py                # Main execution script
└── README.md                     # This file
```

## ✨ Key Features

### 🔧 **Multi-Format Bounding Box Support**
- Supports **xyxyxyxy**, **xywh**, and **xyxy** formats
- Automatic format conversion and validation
- Unified processing pipeline with consistent IoU calculations

### ⚡ **High-Performance Processing**
- **True multiprocessing** using `multiprocessing.Pool`
- CPU-optimized parallel image processing
- Fault-tolerant process management with automatic fallback

### 📊 **Comprehensive Evaluation**
- Dual model comparison (XAI vs Non-XAI)
- Multiple evaluation metrics (Precision, Recall, F1, mAP50/95)
- Automated Excel report generation

### 🎯 **Flexible Attack Framework**
- **Six distinct attack types** with configurable parameters
- **Dual patch attack modes** (object and part targeting)
- Per-class attack configuration with intelligent selection rates
- Dynamic scaling and iteration support

## 🎯 Attack Types

The framework supports **six types of adversarial attacks**:

### 1. **Legacy Patch Attack** ⚠️ **DEPRECATED**
- **Purpose**: Original patch overlay system (no longer supported)
- **Configuration**: `attacks.patch_attack` (removed)
- **Migration**: Use `patch_attack_object` or `patch_attack_part` instead

### 2. **Object Patch Attack** 🎯
- **Purpose**: Direct patches on main objects (ships, merchants, etc.)
- **Configuration**: `attacks.patch_attack_object`
- **Selection Logic**: Randomly selects percentage of objects per class
- **Use Case**: Test model robustness against object-level adversarial patches

```toml
[attacks.patch_attack_object]
enabled = true
scaling_factors = [0.1, 0.2, 0.5, 0.9]
multithread = 16

[[attacks.patch_attack_object.config_by_class]]
class_id = 0  # Warship
configs = ["center"]
selection_rate = 0.8  # 80% of warships get patches

[[attacks.patch_attack_object.config_by_class]]
class_id = 1  # Merchant
configs = ["center", "corners"]
selection_rate = 0.6  # 60% of merchants get patches
```

### 3. **Part Patch Attack** 🔧
- **Purpose**: Hierarchical patches on object parts/components
- **Configuration**: `attacks.patch_attack_part`
- **Selection Logic**: Finds parent-child relationships, patches parts based on parent class
- **Use Case**: Test model robustness against part-level adversarial patches

```toml
[attacks.patch_attack_part]
enabled = true
scaling_factors = [0.1, 0.2, 0.5, 0.9]
multithread = 16
overlap_threshold = 0.75  # Parent-child overlap detection
ignore_classes = [3, 4, 5, 12, 13, 14]  # Neither parents nor parts

[[attacks.patch_attack_part.config_by_class]]
class_id = 0  # When parent is Warship
configs = ["center", "corners"]
selection_rate = 0.3  # 30% of warship parts get patches

[[attacks.patch_attack_part.config_by_class]]
class_id = 1  # When parent is Merchant
configs = ["center"]
selection_rate = 0.5  # 50% of merchant parts get patches
```

#### **Patch Attack Comparison Table**

| Feature | Object Attack | Part Attack |
|---------|---------------|-------------|
| **Target** | Main objects directly | Object parts/components |
| **Selection** | % of objects per class | % of parts globally per parent class |
| **Logic** | Direct application | Hierarchical parent-child detection |
| **Use Case** | Object-level robustness | Part-level robustness |
| **Configuration** | `selection_rate` only | `selection_rate` + `overlap_threshold` + `ignore_classes` |
| **Examples** | 80% of warships | 30% of all warship parts (guns, towers, etc.) |

### 4. **Noise Attack** 🌊
- **Purpose**: Adds various types of noise to images
- **Configuration**: `attacks.noise_attack`
- **Noise Types**: gaussian, saltpepper, poisson, speckle, localvar
- **Parameters**:
  - `noise_levels`: Intensity levels (e.g., [0.1, 0.3, 0.5, 0.7])
  - `noise_type`: Type of noise to apply

```toml
[attacks.noise_attack]
enabled = true
noise_type = "gaussian"
noise_levels = [0.1, 0.3, 0.5, 0.7]
multithread = 16
```

### 5. **Resolution Attack** 📐
- **Purpose**: Reduces image resolution to test model robustness
- **Configuration**: `attacks.resolution_attack`
- **Parameters**:
  - `scale_factors`: Resolution scaling factors (e.g., [0.3, 0.5, 0.7, 0.9])

```toml
[attacks.resolution_attack]
enabled = true
scale_factors = [0.3, 0.5, 0.7, 0.9]
multithread = 16
```

### 6. **Camouflage Attack** 🎭
- **Purpose**: SAM-based intelligent object camouflage
- **Configuration**: `attacks.camo_attack`
- **Requirements**: SAM model checkpoint
- **Attack Types**: patch, color, gamma adjustment
- **Parameters**:
  - `opacity_levels`: Camouflage opacity levels
  - `sam_checkpoint`: Path to SAM model file
  - `config_by_class`: Per-class camouflage settings

```toml
[attacks.camo_attack]
enabled = false
sam_checkpoint = "camo_utils/sam_vit_h_4b8939.pth"
sam_model_type = "vit_h"
device = "cuda"

[attacks.camo_attack.opacity_levels]
levels = [0.25, 0.5, 0.75, 1.0]
```

## ⚙️ Configuration Structure

The framework uses TOML configuration files with the following sections:

> 📖 **For complete configuration details, see [Configuration Guide](config/README.md)**

### 🔧 General Settings
```toml
[general]
random_seed = 1201                    # Reproducibility seed
experiment_name = "my_experiment"     # Output directory name
runs_folder_loc = "/path/to/runs"     # YOLO temporary directory
bbox_format = "xyxyxyxy"              # Bounding box format (see below)
img_extension = [".jpg", ".png"]      # Supported image formats
```

### 📦 Bounding Box Format Support
The framework supports **three bounding box formats**:

- **`xyxyxyxy`** (Default): Oriented bounding boxes with 8 coordinates `[x1,y1,x2,y2,x3,y3,x4,y4]`
- **`xywh`**: Center point format with 4 coordinates `[x_center,y_center,width,height]`  
- **`xyxy`**: Axis-aligned format with 4 coordinates `[x1,y1,x2,y2]` (top-left, bottom-right)

All formats are automatically converted to `xyxyxyxy` internally for consistent processing.

### 🤖 Model Configuration
```toml
[models.prediction]
xai_conf_thresh = 0.25        # XAI model confidence threshold
nonxai_conf_thresh = 0.25     # Non-XAI model confidence threshold
image_size = 1280             # Input image size
batch_size = 4                # Prediction batch size

[[models.xai_models]]
model_path = "/path/to/xai_model.pt"
label_file = "/path/to/labels"
image_dir = "/path/to/images"

[[models.nonxai_models]]
model_path = "/path/to/nonxai_model.pt"
label_file = "/path/to/labels"
image_dir = "/path/to/images"
```

### 🏷️ Class Definitions
```toml
[classes.xai_classes]
0 = "Warship"
1 = "Merchant"
# ... more classes

[classes.nonxai_classes]
0 = "Warship"
1 = "Merchant"
# ... more classes

[classes.classes_to_display]
classes = ["Warship", "Merchant"]  # Classes to include in metrics
```

### 📊 Metrics Configuration
```toml
[metrics.visualization.color_config.low]
lt = 0

[metrics.visualization.color_config.medium]
lt = 10
gt = 0

[metrics.termination]
stop_threshold = 0.5     # Threshold for early stopping
target_metric = "mAP50"  # Primary evaluation metric
```

## 🔄 Multi-Attack Iteration Framework

The framework runs **all enabled attacks together** in each iteration:

- **Iteration 1**: patch(0.1), noise(0.1), resolution(0.3), camo(0.25)
- **Iteration 2**: patch(0.2), noise(0.3), resolution(0.5), camo(0.5)
- **Iteration N**: Uses cycling if attack has fewer values than others

### Execution Flow
1. **Setup**: Initialize directory structure and models
2. **Attack Generation**: Create adversarial images for each attack type
3. **Model Prediction**: Run both XAI and Non-XAI models on attacked images
4. **Post-processing**: Apply XAI-specific transformations
5. **Metrics Calculation**: Generate comprehensive evaluation metrics
6. **Comparison**: Create side-by-side performance comparisons

## 📈 Metrics and Evaluation

### Generated Metrics
- **Precision, Recall, F1-Score**: Per-class performance metrics
- **mAP50**: Mean Average Precision at IoU 0.5
- **mAP50-95**: Mean Average Precision across IoU thresholds 0.5-0.95
- **Comparative Analysis**: XAI vs Non-XAI performance differences

### Output Files
```
experiment_name/
├── attack_patch_scale0.1/
│   ├── images/                    # Attack images (original filenames)
│   ├── data/                      # Attack parameters and metadata
│   ├── XAI_model0_labels/         # XAI model predictions
│   ├── NONXAI_model0_labels/      # Non-XAI model predictions
│   └── postprocessing/            # XAI post-processed results
├── XAI_patch_0.1_1.xlsx          # Individual XAI metrics
├── NONXAI_patch_0.1_1.xlsx       # Individual Non-XAI metrics
└── Comparison_experiment_patch_0.1.xlsx  # Comparative analysis
```

## 🛠️ Advanced Usage

### Custom Configuration
1. Copy `config/config.toml` to create your configuration
2. Modify model paths, attack parameters, and class definitions
3. Run with your custom config: `python stress_test.py -c my_config.toml`

> 📖 **For detailed parameter explanations, see [Configuration Guide](config/Config.md)**

### Enabling/Disabling Attacks
```toml
# Legacy patch attack (DEPRECATED - do not use)
# [attacks.patch_attack] - No longer supported

# New dual patch attacks (can be used together or separately)
[attacks.patch_attack_object]
enabled = true      # Enable object-level patch attacks

[attacks.patch_attack_part]
enabled = false     # Disable part-level patch attacks

[attacks.camo_attack]
enabled = false     # Disable camouflage attacks
```

### 🎯 **Dual Patch Attack Usage Examples**

#### **Object Attack Only** (80% of ships get patches)
```toml
[attacks.patch_attack_object]
enabled = true
[[attacks.patch_attack_object.config_by_class]]
class_id = 0
configs = ["center"]
selection_rate = 0.8  # 80% of warships attacked
```

#### **Part Attack Only** (30% of ship parts get patches)
```toml  
[attacks.patch_attack_part]
enabled = true
overlap_threshold = 0.75
ignore_classes = [3, 4, 5]  # Objects that aren't parts
[[attacks.patch_attack_part.config_by_class]]
class_id = 0  # When parent is warship
configs = ["center", "corners"] 
selection_rate = 0.3  # 30% of warship parts attacked
```

#### **Both Attacks Together** (comprehensive testing)
```toml
[attacks.patch_attack_object]
enabled = true
# Object config...

[attacks.patch_attack_part]
enabled = true
# Part config...
```

### 🚀 High-Performance Multiprocessing
Each attack supports **true multiprocessing** for maximum performance:

```toml
[attacks.patch_attack_object]
multithread = 16    # Use 16 processes for object patch processing

[attacks.patch_attack_part] 
multithread = 16    # Use 16 processes for part patch processing

[attacks.noise_attack]
multithread = 8     # Use 8 processes for noise application

[attacks.resolution_attack]
multithread = 4     # Use 4 processes for resolution scaling
```

**Benefits:**
- ✅ **True Parallelism**: Bypasses Python's GIL using `multiprocessing.Pool`
- ✅ **CPU-Optimized**: Utilizes multiple CPU cores for image processing tasks
- ✅ **Process Safety**: Each process has isolated memory space
- ✅ **Fault Tolerant**: Individual process failures don't crash the entire pipeline
- ✅ **Auto-Scaling**: Automatically falls back to sequential processing when appropriate

**Performance Note**: Set `multithread` to match your CPU core count for optimal performance. For systems with many cores, consider setting it slightly lower than total cores to maintain system responsiveness.

### SAM Setup for Camouflage Attacks
1. Download one of the SAM models:
   - **ViT-H (recommended)**: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth`
   - ViT-L: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth`
   - ViT-B: `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`
2. Place the downloaded model in `src/attacks/camo_utils/` directory
3. Update configuration:
```toml
[attacks.camo_attack]
enabled = true
sam_checkpoint = "src/attacks/camo_utils/sam_vit_h_4b8939.pth"
sam_model_type = "vit_h"  # or "vit_l", "vit_b"
device = "cuda"  # or "cpu"
```

## 📦 Dependencies

### Core Requirements
```txt
ultralytics>=8.0.0          # YOLO models
torch>=1.9.0                # PyTorch
torchvision>=0.10.0         # Computer vision
opencv-python>=4.5.0        # Image processing
numpy>=1.21.0               # Numerical computing
pandas>=1.3.0               # Data manipulation
scikit-image>=0.18.0        # Image processing
shapely>=1.7.0              # Geometric operations
openpyxl>=3.0.0             # Excel file handling
tomli>=1.2.0                # TOML configuration
segment-anything            # SAM model (for camo attacks)
```

### Installation
```bash
pip install -r requirements.txt

# For GPU support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 🔍 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce `batch_size` in model configuration
- Use smaller `image_size`
- Reduce `multithread` count

**2. SAM Model Not Found**
- Download SAM model from the provided link
- Ensure correct path in `sam_checkpoint` configuration
- Check file permissions

**3. No Metrics Generated**
- Verify image and label file naming consistency
- Check class ID mappings in configuration
- Ensure sufficient images for evaluation

**4. Directory Permissions**
- Ensure write permissions for experiment output directory
- Check temporary directory permissions (`runs_folder_loc`)

### Logging
The framework generates detailed logs in `logger.log`:
- Attack processing status
- Model prediction results
- Metrics calculation progress
- Error messages and debugging information

## 📝 Additional Documentation

- **[Configuration Guide](config/README.md)**: Complete configuration options and examples
- **[Directory Management](docs/DIRECTORY_MANAGEMENT.md)**: Directory structure details
- **[Migration Guide](docs/migration_guide.md)**: Upgrading from previous versions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Ultralytics** for YOLO implementation
- **Meta AI** for Segment Anything Model
- **OpenCV** for image processing capabilities
- **PyTorch** ecosystem for deep learning support
