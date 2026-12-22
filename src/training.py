"""Stages 3 and 4: train models from training/validation data only."""
from pathlib import Path
import json
import numpy as np
from .settings import neural_specs, baseline_specs
from .dataset import load_processed
from .metrics import history_figures, fit_baseline


def get_device():
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device)
    if device.type=="cuda":
        print("GPU:",torch.cuda.get_device_name(0))
    return device


def directories(cfg,seed,name):
    model_dir=Path(cfg["model_dir"])/f"seed_{seed}"/name
    result_dir=Path(cfg["output_dir"])/f"seed_{seed}"/name
    model_dir.mkdir(exist_ok=True,parents=True)
    result_dir.mkdir(exist_ok=True,parents=True)
    return model_dir,result_dir


def save_metadata(path,cfg,seed,name,kind,elapsed,params):
    meta=dict(run_id=cfg["run_id"], model=name, seed=seed, kind=kind,
              training_seconds=float(elapsed),parameters=params)
    (path/"training_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return meta


def train_neural_models(cfg,group):
    """group='cnn' (custom variants) or 'transfer' (ResNet-18)."""
    import torch
    from .models import fit
    device=get_device()
    specs=neural_specs(cfg,group)
    # No test or grid data is loaded while training.
    required={s for spec in specs for s in spec[2:4]}
    data={name:load_processed(cfg,name) for name in required}
    results=[]
    for seed in cfg["train_seeds"]:
        for name,kind,train_name,val_name,augmentation in specs:
            print(f"\nTraining {name}, seed {seed}")
            model_dir,result_dir=directories(cfg,seed,name)
            model,history,elapsed,params=fit(kind,data[train_name],data[val_name],
                                            cfg,device,seed,model_dir,augmentation)
            history_figures(history,result_dir)
            results.append(save_metadata(model_dir,cfg,seed,name,kind,elapsed,int(params)))
            del model
            if device.type=="cuda": torch.cuda.empty_cache()
    return results


def train_classical_models(cfg):
    """Random Forest and RBF-SVM tune hyperparameters on validation macro-F1."""
    import shutil
    train=load_processed(cfg,"train")
    val=load_processed(cfg,"validation")
    results=[]
    for seed in cfg["train_seeds"]:
        for kind in baseline_specs(cfg):
            model_dir,result_dir=directories(cfg,seed,kind)
            model,elapsed=fit_baseline(kind,train,val,seed,model_dir)
            shutil.copyfile(model_dir/"validation_tuning.csv",result_dir/"validation_tuning.csv")
            results.append(save_metadata(model_dir,cfg,seed,kind,kind,elapsed,None))
            del model
            print(f"Saved {kind} checkpoint.")
    return results
