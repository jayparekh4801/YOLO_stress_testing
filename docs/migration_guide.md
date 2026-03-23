# Migration Guide: JSON/YAML to TOML Configuration

This guide explains how to migrate from the original JSON or YAML configuration structure to the new TOML configuration system.

## Quick Migration Steps

1. **Install TOML Libraries**: 
   ```bash
   pip install tomli tomli-w
   ```

2. **Convert Your JSON or YAML Configuration to TOML**:
   - If you have a custom JSON or YAML configuration file, you can convert it using:
   ```python
   import json
   import tomli_w
   import yaml

   # Load JSON or YAML file
   with open('your_config.json', 'r') as f:
       config = json.load(f)
   # or for YAML:
   # with open('your_config.yaml', 'r') as f:
   #     config = yaml.safe_load(f)

   # Save as TOML
   with open('your_config.toml', 'wb') as f:
       tomli_w.dump(config, f)
   ```

3. **Update Your Scripts**:
   - Replace `import yaml` or `import json` with `import tomli` and `import tomli_w`
   - Replace `yaml.safe_load(f)` or `json.load(f)` with `tomli.load(f)` (open file in binary mode)
   - Replace `yaml.dump(obj, f)` or `json.dump(obj, f)` with `tomli_w.dump(obj, f)` (open file in binary mode)

4. **Validate Your Configuration**:
   ```bash
   python src/validate_config.py config/config.toml
   ```

## Script Usage

### Running Stress Tests
Instead of:
```bash
python stress_test.py -c your_config.json
# or
python stress_test.py -c your_config.yaml
```
Use:
```bash
python stress_test.py -c config/config.toml
```

### Running Multiple Tests
```bash
python multiple_tests.py 0.25 0.5 0.75
```

## Common Issues

1. **TOML Syntax**: TOML is strict about types and structure. Use arrays of tables (`[[table]]`) for lists of objects.
2. **String Quoting**: Strings with special characters or spaces should be quoted.
3. **Key Format**: TOML keys are case-sensitive and should not contain spaces (unless quoted).
4. **Numeric Values**: TOML distinguishes between numbers and strings. `42` is a number, `'42'` is a string.
5. **Arrays of Tables**: Use `[[section.subsection]]` for lists of configs (see `config.toml` for examples).

## Benefits of the Migration

1. **Readability**: TOML is concise, explicit, and easy to read.
2. **Type Safety**: TOML enforces types, reducing ambiguity.
3. **Validation**: Easier to validate and parse with `tomli`.
4. **Modern Tooling**: TOML is widely used in modern Python and ML projects.

## Backward Compatibility

- The new framework expects TOML configs. If you have legacy YAML or JSON, convert them to TOML as shown above.
- The `validate_config.py` script in `src/` will check your TOML config for required structure and keys.

## ⚠️ Legacy Patch Attack Deprecation

**IMPORTANT**: The legacy `[attacks.patch_attack]` configuration is **deprecated** and no longer supported.

### Migration Required
If your configuration uses the old patch attack system:

```toml
[attacks.patch_attack]  # ❌ DEPRECATED - Remove this section
```

**Replace it with** the new dual patch attack system:

```toml
[attacks.patch_attack_object]  # ✅ For object-level attacks
enabled = true

[attacks.patch_attack_part]    # ✅ For part-level attacks  
enabled = false
```

### Key Changes
- **Object Attack**: Direct patches on main objects (ships, merchants, etc.)
- **Part Attack**: Hierarchical patches on object parts/components using parent-child relationships
- **Selection Logic**: More flexible per-class selection rates
- **Configuration**: Separate configurations for each attack mode

## Example TOML Snippet
```toml
[general]
experiment_name = "my_experiment"
random_seed = 1201
img_extension = [".jpg", ".png"]

# Legacy patch attack is deprecated - use dual patch system instead
# [attacks.patch_attack] - DEPRECATED

[attacks.patch_attack_object]
enabled = true
output_dir = "patch_outputs"
scaling_factors = [0.5, 0.6, 0.7]
multithread = 4

[[attacks.patch_attack_object.config_by_class]]
class_id = 0
selection_rate = 0.5
configs = ["center", "corners"]

[attacks.patch_attack_part]
enabled = false
output_dir = "patch_outputs"
scaling_factors = [0.5, 0.6, 0.7]
multithread = 4
overlap_threshold = 0.75
ignore_classes = [3, 4, 5]

[[attacks.patch_attack_part.config_by_class]]
class_id = 0
selection_rate = 0.3
configs = ["center"]
```

---

For more details, see the [TOML Configuration Guide](config/TOML_Config.md) and [README.md]. 