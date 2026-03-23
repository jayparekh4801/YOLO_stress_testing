# Directory Management System

The YOLO stress testing framework uses a centralized directory management system to handle all file operations, directory creation, and cleanup tasks. This document provides detailed information about the system's functionality and usage.

## Overview

The directory management system is implemented in `directory_manager.py` and provides:
- Consistent directory structure across experiments
- Automatic temporary file cleanup
- Error handling and logging
- Path management for all framework components
- **TOML-based configuration** (see `config.toml`)

## Directory Structure

```
experiment_name/
├── iter_1/
│   ├── patch_attack_0.5_XAI_0/      # Patch attack outputs
│   ├── camo_attack_XAI_0/           # Camouflage attack outputs
│   │   └── ca_0.5/                  # Opacity-specific outputs
│   ├── XAI_0.5_0/                   # XAI model predictions
│   │   └── labels/                  # YOLO format labels
│   ├── NONXAI_0.5_0/               # Non-XAI model predictions
│   │   └── labels/                  # YOLO format labels
│   └── xai_postprocessing/          # Post-processing results
│       └── xai_model_0/             # Model-specific results
├── iter_2/
└── ...
```

Temporary directories (e.g., `runs/obb/`) are automatically cleaned up after use.

## Configuration

- The framework uses a TOML configuration file: `config.toml`.
- See the main README and `config.toml` for structure and examples.
- **Validate your config before running:**
  ```bash
  python validate_config.py config.toml
  ```

## Usage

### Basic Usage

```python
from directory_manager import DirectoryManager

# Initialize with base workspace
dir_manager = DirectoryManager(os.getcwd())

# Set up experiment
dir_manager.setup_experiment("my_experiment")

# Create iteration directory
iter_dir = dir_manager.create_iteration_dir(1)

# Create attack directory
attack_dir = dir_manager.create_attack_dir("patch", "XAI", 0, 0.5)

# Create prediction directory
pred_dir = dir_manager.create_prediction_dir("XAI", 0, 0.5)

# Create post-processing directory
postproc_dir = dir_manager.create_postprocessing_dir(0)

# Clean up temporary files
dir_manager.cleanup_temp_files()
```

### Directory Types

1. **Experiment Directory**
   - Root directory for each experiment
   - Created using `setup_experiment()`
   - Named after the experiment

2. **Iteration Directory**
   - Subdirectory for each iteration
   - Created using `create_iteration_dir()`
   - Named as `iter_N` where N is the iteration number

3. **Attack Directory**
   - Stores attack outputs (patch or camouflage)
   - Created using `create_attack_dir()`
   - Named based on attack type, model type, and parameters

4. **Prediction Directory**
   - Stores model predictions
   - Created using `create_prediction_dir()`
   - Named based on model type and parameters

5. **Post-processing Directory**
   - Stores post-processed results
   - Created using `create_postprocessing_dir()`
   - Named based on model index

### YOLO Output Management

The system handles YOLO prediction outputs:
```python
# Move YOLO outputs to iteration directory
dst = dir_manager.move_yolo_outputs("XAI_0.5_0")

# Get path to labels directory
labels_dir = dir_manager.get_labels_dir(dst)
```

### Temporary File Management

```python
# Register a temporary directory
dir_manager.register_temp_dir(temp_dir_path)

# Clean up all registered temporary directories
dir_manager.cleanup_temp_files()
```

## Error Handling

The system includes comprehensive error handling:
- Directory existence checks
- Permission checks
- Proper error messages and logging
- Graceful cleanup on errors

## Logging

All directory operations are logged:
- Directory creation
- File movements
- Cleanup operations
- Errors and warnings

Log levels:
- INFO: Normal operations
- DEBUG: Detailed operations
- ERROR: Operation failures
- WARNING: Non-critical issues

## Best Practices

1. **Always Use the Directory Manager**
   - Don't create directories manually
   - Let the system handle all path operations

2. **Register Temporary Directories**
   - Register any temporary directories you create
   - Use `register_temp_dir()` for tracking

3. **Clean Up After Operations**
   - Call `cleanup_temp_files()` after processing
   - Don't leave temporary files hanging

4. **Use Path Objects**
   - Work with Path objects instead of strings
   - Convert to strings only when needed

5. **Check Return Values**
   - All methods return Path objects
   - Use returned paths for subsequent operations

## Integration with Other Components

The directory manager integrates with:
- Patch attack module
- Camouflage attack module
- YOLO prediction
- Post-processing
- Metrics generation

Each component uses the directory manager for its file operations, ensuring consistency across the framework. 