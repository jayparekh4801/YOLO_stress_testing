import sys
import tomli

REQUIRED_TOP_LEVEL = [
    'general', 'attacks', 'classes', 'postprocessing', 'models', 'metrics'
]
REQUIRED_GENERAL = ['random_seed', 'img_extension', 'experiment_name', 'bbox_format']
REQUIRED_PATCH_ATTACK_OBJECT = ['config_by_class', 'output_dir', 'scaling_factors', 'multithread']
REQUIRED_PATCH_ATTACK_PART = ['config_by_class', 'output_dir', 'scaling_factors', 'multithread', 'overlap_threshold', 'ignore_classes']
REQUIRED_NOISE_ATTACK = ['noise_levels', 'output_dir', 'multithread', 'noise_type']
REQUIRED_RESOLUTION_ATTACK = ['scale_factors', 'output_dir', 'multithread']
REQUIRED_CLASSES = ['xai_classes', 'nonxai_classes', 'classes_to_display']
REQUIRED_MODELS = ['prediction', 'xai_models', 'nonxai_models']
REQUIRED_METRICS_TERMINATION = ['stop_threshold', 'target_metric']


def error(msg):
    print(f"[ERROR] {msg}")

def validate_config(config):
    # Top-level sections
    for section in REQUIRED_TOP_LEVEL:
        if section not in config:
            error(f"Missing top-level section: '{section}'")
            return False

    # General
    general = config['general']
    for key in REQUIRED_GENERAL:
        if key not in general:
            error(f"Missing general key: '{key}'")
            return False
    
    # Validate bbox_format
    if general.get('bbox_format') not in ['xyxyxyxy', 'xywh', 'xyxy']:
        error(f"Invalid bbox_format: {general.get('bbox_format')}. Must be 'xyxyxyxy' or 'xywh' or 'xyxy'")
        return False

    # Patch attacks - at least one must be enabled
    patch_object_enabled = config['attacks'].get('patch_attack_object', {}).get('enabled', False)
    patch_part_enabled = config['attacks'].get('patch_attack_part', {}).get('enabled', False)
    
    if not patch_object_enabled and not patch_part_enabled:
        error("At least one patch attack type must be enabled: 'patch_attack_object' or 'patch_attack_part'")
        return False

    # Patch attack object
    patch_attack_object = config['attacks'].get('patch_attack_object', {})
    if patch_attack_object.get('enabled', False):
        for key in REQUIRED_PATCH_ATTACK_OBJECT:
            if key not in patch_attack_object:
                error(f"Missing patch_attack_object key: '{key}'")
                return False
        if not isinstance(patch_attack_object['config_by_class'], list) or len(patch_attack_object['config_by_class']) == 0:
            error("patch_attack_object.config_by_class must be a non-empty array of tables")
            return False
        for entry in patch_attack_object['config_by_class']:
            if 'class_id' not in entry or 'configs' not in entry or 'selection_rate' not in entry:
                error("Each patch_attack_object.config_by_class entry must have 'class_id', 'configs', and 'selection_rate'")
                return False
            # Validate selection_rate range
            if not (0.0 <= entry['selection_rate'] <= 1.0):
                error(f"patch_attack_object.config_by_class selection_rate must be between 0.0 and 1.0, got: {entry['selection_rate']}")
                return False

    # Patch attack part
    patch_attack_part = config['attacks'].get('patch_attack_part', {})
    if patch_attack_part.get('enabled', False):
        for key in REQUIRED_PATCH_ATTACK_PART:
            if key not in patch_attack_part:
                error(f"Missing patch_attack_part key: '{key}'")
                return False
        if not isinstance(patch_attack_part['config_by_class'], list) or len(patch_attack_part['config_by_class']) == 0:
            error("patch_attack_part.config_by_class must be a non-empty array of tables")
            return False
        for entry in patch_attack_part['config_by_class']:
            if 'class_id' not in entry or 'configs' not in entry or 'selection_rate' not in entry:
                error("Each patch_attack_part.config_by_class entry must have 'class_id', 'configs', and 'selection_rate'")
                return False
            # Validate selection_rate range
            if not (0.0 <= entry['selection_rate'] <= 1.0):
                error(f"patch_attack_part.config_by_class selection_rate must be between 0.0 and 1.0, got: {entry['selection_rate']}")
                return False
        # Validate overlap_threshold range
        if not (0.0 <= patch_attack_part['overlap_threshold'] <= 1.0):
            error(f"patch_attack_part.overlap_threshold must be between 0.0 and 1.0, got: {patch_attack_part['overlap_threshold']}")
            return False

    # Noise attack
    noise_attack = config['attacks'].get('noise_attack', {})
    if noise_attack.get('enabled', False):
        for key in REQUIRED_NOISE_ATTACK:
            if key not in noise_attack:
                error(f"Missing noise_attack key: '{key}'")
                return False
        if not isinstance(noise_attack['noise_levels'], list) or len(noise_attack['noise_levels']) == 0:
            error("noise_attack.noise_levels must be a non-empty array")
            return False
        if 'noise_type' not in noise_attack:
            error("noise_attack.noise_type must be specified")
            return False
        if noise_attack['noise_type'] not in ['gaussian', 'saltpepper', 'poisson', 'speckle', 'localvar']:
            error(f"Invalid noise type: {noise_attack['noise_type']}. Must be one of: gaussian, saltpepper, poisson, speckle, localvar")
            return False

    # Resolution attack
    resolution_attack = config['attacks'].get('resolution_attack', {})
    if resolution_attack.get('enabled', False):
        for key in REQUIRED_RESOLUTION_ATTACK:
            if key not in resolution_attack:
                error(f"Missing resolution_attack key: '{key}'")
                return False
        if not isinstance(resolution_attack['scale_factors'], list) or len(resolution_attack['scale_factors']) == 0:
            error("resolution_attack.scale_factors must be a non-empty array")
            return False

    # Classes
    classes = config['classes']
    for key in REQUIRED_CLASSES:
        if key not in classes:
            error(f"Missing classes key: '{key}'")
            return False

    # Models
    models = config['models']
    for key in REQUIRED_MODELS:
        if key not in models:
            error(f"Missing models key: '{key}'")
            return False
    if not isinstance(models['xai_models'], list) or len(models['xai_models']) == 0:
        error("models.xai_models must be a non-empty list")
        return False
    if not isinstance(models['nonxai_models'], list) or len(models['nonxai_models']) == 0:
        error("models.nonxai_models must be a non-empty list")
        return False
    for model in models['xai_models'] + models['nonxai_models']:
        for k in ['model_path', 'label_file', 'image_dir']:
            if k not in model:
                error(f"Each model must have '{k}'")
                return False

    # Metrics
    metrics = config['metrics']
    if 'termination' not in metrics:
        error("Missing metrics.termination section")
        return False
    for key in REQUIRED_METRICS_TERMINATION:
        if key not in metrics['termination']:
            error(f"Missing metrics.termination key: '{key}'")
            return False

    print("[SUCCESS] Config structure and required keys validated.")
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate_config.py <config/config.toml>")
        sys.exit(1)
    config_path = sys.argv[1]
    try:
        with open(config_path, "rb") as f:
            config = tomli.load(f)
    except Exception as e:
        error(f"Failed to load TOML: {e}")
        sys.exit(1)
    if not validate_config(config):
        sys.exit(1) 