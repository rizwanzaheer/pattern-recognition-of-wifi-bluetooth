"""Stage 5: reload trained checkpoints, evaluate on unseen captures, and save figures."""
from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
import joblib
from .settings import neural_specs, baseline_specs
from .dataset import load_processed
from .training import directories, get_device
from .metrics import evaluate_test, evaluate_grid, predict_baseline, paired_bootstrap
from .visualization import explain_cam, comparison_figures


def load_metadata(cfg,model_dir,seed,name):
    p=model_dir/"training_metadata.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing checkpoint metadata for {name}, seed {seed}. Run training notebooks 03 and 04.")
    meta=json.loads(p.read_text(encoding="utf-8"))
    if (meta["run_id"],meta["model"],meta["seed"])!=(cfg["run_id"],name,seed):
        raise ValueError(f"Checkpoint configuration mismatch: {p}")
    return meta


def evaluate_models(cfg):
    """Use exactly the same main-test and power-grid captures for all models."""
    import torch
    from .models import build_model, predict
    device=get_device()
    test=load_processed(cfg,"test")
    grid=load_processed(cfg,"grid")
    rows=[]; comparisons=[]
    for seed in cfg["train_seeds"]:
        predictions={}
        for name,kind,*_ in neural_specs(cfg):
            model_dir,result_dir=directories(cfg,seed,name)
            meta=load_metadata(cfg,model_dir,seed,name)
            # Restore weights with a matching architecture but without
            # downloading pretrained ImageNet weights a second time.
            architecture_cfg=copy.deepcopy(cfg)
            architecture_cfg["training"]["pretrained"]=False
            model=build_model(kind,architecture_cfg).to(device)
            checkpoint=torch.load(model_dir/"model.pt",map_location=device,weights_only=True)
            model.load_state_dict(checkpoint["state_dict"])
            transfer=kind!="cnn"
            p,ms=predict(model,test,cfg,device,transfer)
            pg,_=predict(model,grid,cfg,device,transfer)
            predictions[name]=p
            metrics=evaluate_test(test,p,result_dir,cfg)
            metrics.update(evaluate_grid(grid,pg,result_dir,cfg))
            explain_cam(model,test,p,cfg,device,result_dir,transfer)
            rows.append(dict(model=name,seed=seed,training_seconds=meta["training_seconds"],
                             parameters=meta["parameters"],inference_ms=ms,**metrics))
            print(name,metrics)
            del model,checkpoint
            if device.type=="cuda": torch.cuda.empty_cache()
        for kind in baseline_specs(cfg):
            model_dir,result_dir=directories(cfg,seed,kind)
            meta=load_metadata(cfg,model_dir,seed,kind)
            # Only load trusted model files produced by your own training step.
            model=joblib.load(model_dir/"model.joblib")
            p,ms=predict_baseline(model,test)
            pg,_=predict_baseline(model,grid)
            metrics=evaluate_test(test,p,result_dir,cfg)
            metrics.update(evaluate_grid(grid,pg,result_dir,cfg))
            rows.append(dict(model=kind,seed=seed,training_seconds=meta["training_seconds"],
                             parameters=np.nan,inference_ms=ms,**metrics))
            comparisons.append(dict(seed=seed,baseline=kind,**paired_bootstrap(
                test["classes"],predictions["CNN_mixed"],p,result_dir,
                cfg["training"]["bootstrap_repeats"])))
        print(f"Finished evaluation for seed {seed}")
    root=Path(cfg["output_dir"])
    df=pd.DataFrame(rows)
    df.to_csv(root/"model_comparison_all_runs.csv",index=False)
    pd.DataFrame(comparisons).to_csv(root/"paired_bootstrap_differences.csv",index=False)
    return df


def compare_models(cfg):
    """Stage 6: load saved evaluation metrics and produce comparison tables."""
    root=Path(cfg["output_dir"])
    path=root/"model_comparison_all_runs.csv"
    if not path.exists():
        raise FileNotFoundError("Run notebook 05 before comparing models.")
    rows=pd.read_csv(path)
    comparison_figures(rows.to_dict("records"),root)
    return rows
