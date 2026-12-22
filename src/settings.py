"""Read one configuration shared by the scripts and independent notebooks."""
from pathlib import Path
import yaml
import json
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def validate(cfg):
    sig=cfg["signal"]; d=cfg["dataset"]
    if sig["sample_rate"]!=20000000 or sig["duration_ms"]!=2:
        raise ValueError("This simulator and plot axes are designed for 20 MS/s, 2 ms.")
    if sig["image_size"]<32 or sig["db_min"]>=sig["db_max"]:
        raise ValueError("Invalid image configuration.")
    for name in ("train","validation","test"):
        if d[name] < 4 or d[name]%4:
            raise ValueError(f"{name} must be a positive multiple of four.")
    if d["grid_per_class"]<1 or cfg["training"]["epochs"]<1 or cfg["training"]["bootstrap_repeats"]<1:
        raise ValueError("Grid count, epochs, bootstrap repeats must be positive.")
    if not set(d["train_snr_db"]).issubset(d["test_snr_db"]) or not set(d["train_sir_db"]).issubset(d["test_sir_db"]):
        raise ValueError("Test grid must include training power levels.")
    if d["single_snr_db"] not in d["test_snr_db"]:
        raise ValueError("Fixed SNR must be in the test grid.")
    if not cfg["train_seeds"] or len(set(cfg["train_seeds"]))!=len(cfg["train_seeds"]):
        raise ValueError("Supply unique training seeds.")


def load_config(profile=None, config_path=None, project_root=None):
    """Resolve paths from the project folder instead of the current notebook cwd."""
    base = Path(project_root).resolve() if project_root else PROJECT_ROOT
    config_path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["profile"] = profile or cfg.get("profile", "quick")
    if cfg["profile"] not in ("quick", "full"):
        raise ValueError("profile must be quick or full.")
    if cfg["profile"] == "quick":
        cfg["dataset"].update(train=160, validation=40, test=80, grid_per_class=2)
        cfg["training"].update(epochs=2, patience=2, batch_size=32, bootstrap_repeats=100)
        cfg["train_seeds"] = cfg["train_seeds"][:1]
    validate(cfg)
    # Dataset generation is keyed separately from training options.
    data_spec = {k: cfg[k] for k in ("seed", "signal", "dataset")}
    data_id = hashlib.sha256(json.dumps(data_spec, sort_keys=True).encode()).hexdigest()[:10]
    run_spec = {k: v for k,v in cfg.items() if k != "store_raw_iq"}
    run_id = hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()[:10]
    data_name = f"{cfg['profile']}_{data_id}"
    run_name = f"{cfg['profile']}_{run_id}"
    cfg.update(data_id=data_id, run_id=run_id,
               raw_dir=str(base / "data" / "raw" / data_name),
               processed_dir=str(base / "data" / "processed" / data_name),
               model_dir=str(base / "models" / run_name),
               output_dir=str(base / "outputs" / run_name))
    for key in ("raw_dir","processed_dir","model_dir","output_dir"):
        Path(cfg[key]).mkdir(exist_ok=True,parents=True)
    (Path(cfg["output_dir"])/"resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Profile: {cfg['profile']} | Run: {run_name}")
    return cfg


def split_names(cfg):
    names = ["train","validation","test","grid"]
    if cfg["training"]["single_snr_experiment"]:
        names += ["train_single","validation_single"]
    return names


def neural_specs(cfg, group=None):
    """(name, architecture, train split, validation split, augmentation)"""
    cnns = [("CNN_mixed", "cnn", "train", "validation", True)]
    if cfg["training"]["single_snr_experiment"]:
        cnns.append(("CNN_single_SNR", "cnn", "train_single", "validation_single", True))
    if cfg["training"]["augmentation_ablation"]:
        cnns.append(("CNN_no_augmentation", "cnn", "train", "validation", False))
    transfer = [("ResNet18_transfer" if cfg["training"]["pretrained"] else "ResNet18_from_scratch",
                 "resnet","train","validation",True)]
    return cnns if group=="cnn" else transfer if group=="transfer" else cnns+transfer


def baseline_specs(cfg):
    return ["random_forest"] + ["svm"] * bool(cfg["training"]["svm"])
