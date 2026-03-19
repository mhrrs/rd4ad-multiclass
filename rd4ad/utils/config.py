import yaml
import sys
from pathlib import Path
from copy import deepcopy


def _deep_merge(base, override):
    """Recursively merge override into base dict."""
    result = deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = deepcopy(val)
    return result


def _apply_cli_overrides(config, args):
    """Apply --key.subkey=value CLI overrides to config dict."""
    for arg in args:
        if not arg.startswith("--"):
            continue
        if "=" not in arg:
            continue
        key_path, value = arg[2:].split("=", 1)
        keys = key_path.split(".")

        # Parse value
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False

        d = config
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value


def load_config(config_path=None, cli_args=None):
    """
    Load config from YAML file with optional base config inheritance and CLI overrides.

    Config files can specify `_base_: "path/to/base.yaml"` to inherit defaults.
    CLI args like `--training.lr=5e-4` override specific values.
    """
    if cli_args is None:
        cli_args = sys.argv[1:]

    # Find --config arg if config_path not specified
    if config_path is None:
        for i, arg in enumerate(cli_args):
            if arg == "--config" and i + 1 < len(cli_args):
                config_path = cli_args[i + 1]
                break

    if config_path is None:
        raise ValueError("No config file specified. Use --config path/to/config.yaml")

    config_path = Path(config_path)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Handle base config inheritance
    if "_base_" in config:
        base_path = config_path.parent / config.pop("_base_")
        with open(base_path) as f:
            base_config = yaml.safe_load(f)
        config = _deep_merge(base_config, config)

    # Derive num_classes from data roots
    if "data" in config and "mvtec_roots" in config["data"]:
        config.setdefault("loss", {})
        config["loss"]["num_classes"] = len(config["data"]["mvtec_roots"])

    # Apply CLI overrides
    _apply_cli_overrides(config, cli_args)

    return config
