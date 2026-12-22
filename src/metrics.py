"""Metrics, baseline models, plots, power sweeps and statistical comparison."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             roc_auc_score, precision_recall_fscore_support)
import joblib
from .signal_simulation import CLASSES, FLAGS


def labels_from_prob(p):
    bits = (p >= .5).astype(int)
    return bits[:,0]+2*bits[:,1]


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def dataset_figures(splits, output):
    out = Path(output)
    counts = pd.DataFrame({name:np.bincount(d["classes"], minlength=4)
                           for name,d in splits.items()}, index=CLASSES).T
    counts.to_csv(out/"class_distribution.csv")
    fig,ax=plt.subplots(figsize=(10,4))
    counts.plot(kind="bar",ax=ax); ax.set_ylabel("Captures"); ax.set_xlabel("Split")
    save_figure(fig,out/"class_distribution.png")
    d=splits["train"]
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for c,ax in enumerate(axes.flat):
        i=np.flatnonzero(d["classes"]==c)[0]
        ax.imshow(d["images"][i]/255,origin="lower",aspect="auto",cmap="magma",
                  extent=[0,2,-10,10],vmin=0,vmax=1)
        ax.set_title(f"{CLASSES[c]} | SNR {d['snr_db'][i]:g} dB" if c else CLASSES[c])
        ax.set_xlabel("Time (ms)"); ax.set_ylabel("Frequency offset (MHz)")
    save_figure(fig,out/"dataset_examples.png")


def history_figures(history, output):
    df=pd.DataFrame(history); out=Path(output)
    df.to_csv(out/"training_history.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric,title in zip(axes,["loss","accuracy"],["Binary cross-entropy loss","Four-state accuracy"]):
        for split in ["train","val"]:
            ax.plot(df.epoch,df[f"{split}_{metric}"],label=split)
        ax.set(xlabel="Epoch",title=title); ax.legend(); ax.grid(alpha=.3)
    save_figure(fig,out/"accuracy_loss_curves.png")


def baseline_prob(model, X):
    # Both binary output classifiers have classes 0 and 1 (balanced dataset).
    return np.column_stack([p[:,1] for p in model.predict_proba(X)])


def fit_baseline(kind, train, val, seed, output):
    start=time.perf_counter()
    if kind=="random_forest":
        candidates=[(f"depth_{depth}", MultiOutputClassifier(RandomForestClassifier(
            n_estimators=150,max_depth=depth,random_state=seed,n_jobs=-1))) for depth in [12,None]]
    else:
        candidates=[(f"C_{c}",MultiOutputClassifier(make_pipeline(StandardScaler(),
            SVC(C=c,kernel="rbf",probability=True,random_state=seed)))) for c in [1,10]]
    best,best_score,options=None,-1,[]
    for name,model in candidates:
        model.fit(train["features"],train["labels"].astype(int))
        pred=labels_from_prob(baseline_prob(model,val["features"]))
        score=f1_score(val["classes"],pred,average="macro",zero_division=0)
        options.append({"option":name,"validation_macro_f1":score})
        if score>best_score: best,best_score=model,score
    pd.DataFrame(options).to_csv(Path(output)/"validation_tuning.csv",index=False)
    joblib.dump(best,Path(output)/"model.joblib")
    return best,time.perf_counter()-start


def predict_baseline(model,d):
    t=time.perf_counter()
    p=baseline_prob(model,d["features"])
    return p,(time.perf_counter()-t)*1000/len(p)


def bootstrap_ci(correct, repeats, seed=555):
    rng=np.random.default_rng(seed)
    estimates=[np.mean(rng.choice(correct,len(correct),replace=True)) for _ in range(repeats)]
    return np.percentile(estimates,[2.5,97.5]).tolist()


def evaluate_test(d, p, output, cfg):
    out=Path(output); y=d["classes"]; pred=labels_from_prob(p)
    report=classification_report(y,pred,labels=list(range(4)),target_names=CLASSES,
                                 zero_division=0,output_dict=True)
    pd.DataFrame(report).T.to_csv(out/"classification_report.csv")
    (out/"classification_report.txt").write_text(classification_report(
        y,pred,labels=list(range(4)),target_names=CLASSES,zero_division=0))
    fig,ax=plt.subplots(figsize=(7,6))
    ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=range(4)),display_labels=CLASSES).plot(
        ax=ax,cmap="Blues",colorbar=False,xticks_rotation=25)
    save_figure(fig,out/"confusion_matrix.png")
    flags=(p>=.5).astype(int)
    fig,ax=plt.subplots(figsize=(6,5)); details=[]
    for j,name in enumerate(["Wi-Fi","Bluetooth"]):
        prec,rec,f1,_=precision_recall_fscore_support(d["labels"][:,j],flags[:,j],
                                                      average="binary",zero_division=0)
        auc=roc_auc_score(d["labels"][:,j],p[:,j])
        fpr,tpr,_=roc_curve(d["labels"][:,j],p[:,j])
        ax.plot(fpr,tpr,label=f"{name} (AUC={auc:.3f})")
        details.append(dict(technology=name,precision=prec,recall=rec,f1=f1,roc_auc=auc))
    ax.plot([0,1],[0,1],"k--",alpha=.4); ax.legend(); ax.set(xlabel="False positive rate",ylabel="True positive rate")
    save_figure(fig,out/"roc_curves.png")
    pd.DataFrame(details).to_csv(out/"technology_metrics.csv",index=False)
    info=pd.DataFrame(dict(sample_id=d["sample_id"],true_class=y,predicted_class=pred,
                           snr_db=d["snr_db"],sir_db=np.where(y==3,d["sir_db"],np.nan),
                           wifi_probability=p[:,0],bluetooth_probability=p[:,1],correct=(y==pred)))
    info.to_csv(out/"test_predictions.csv",index=False)
    info.loc[~info.correct].to_csv(out/"error_analysis.csv",index=False)
    low,high=bootstrap_ci(y==pred,cfg["training"]["bootstrap_repeats"])
    metrics=dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro",zero_division=0),
                 overlap_recall=report[CLASSES[3]]["recall"],overlap_f1=report[CLASSES[3]]["f1-score"],
                 accuracy_ci_low=low,accuracy_ci_high=high,wifi_auc=details[0]["roc_auc"],
                 bluetooth_auc=details[1]["roc_auc"])
    return metrics


def evaluate_grid(d, p, output, cfg):
    out=Path(output); y=d["classes"]; pred=labels_from_prob(p)
    df=pd.DataFrame(dict(snr=d["snr_db"],sir=d["sir_db"],true=y,pred=pred,correct=(y==pred)))
    df.to_csv(out/"grid_predictions.csv",index=False)
    # SIR only physically meaningful for the overlap class.
    overlap=df[df.true==3]
    heat=overlap.pivot_table(index="snr",columns="sir",values="correct",aggfunc="mean")
    heat.to_csv(out/"snr_sir_overlap_heatmap.csv")
    fig,ax=plt.subplots(figsize=(9,6))
    im=ax.imshow(heat.values,origin="lower",aspect="auto",vmin=0,vmax=1,cmap="viridis")
    ax.set_xticks(range(len(heat.columns)),heat.columns.astype(int)); ax.set_yticks(range(len(heat.index)),heat.index.astype(int))
    ax.set(xlabel="Wi-Fi / Bluetooth SIR (dB)",ylabel="SNR (dB)",title="Overlap recall by SNR and SIR")
    fig.colorbar(im,ax=ax,label="Overlap recall")
    save_figure(fig,out/"snr_sir_heatmap.png")
    snr=df.groupby("snr").correct.mean()
    # Report SIR curve at the pre-specified fixed SNR, not selecting best cells.
    fixed=cfg["dataset"]["single_snr_db"]
    sir=overlap[overlap.snr==fixed].groupby("sir").correct.mean()
    snr.to_csv(out/"accuracy_vs_snr.csv"); sir.to_csv(out/"overlap_recall_vs_sir.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(snr.index,snr.values,marker="o")
    axes[0].axhline(.9,ls="--",color="gray"); axes[0].set(xlabel="SNR (dB)",ylabel="Four-state accuracy")
    axes[1].plot(sir.index,sir.values,marker="o")
    axes[1].set(xlabel="SIR (dB)",ylabel=f"Overlap recall at SNR {fixed} dB")
    for ax in axes: ax.set_ylim(0,1.05); ax.grid(alpha=.25)
    save_figure(fig,out/"power_sweep_curves.png")
    seen_snr=df.snr.isin(cfg["dataset"]["train_snr_db"])
    seen_sir=(df.true!=3)|df.sir.isin(cfg["dataset"]["train_sir_db"])
    held=~(seen_snr&seen_sir)
    above=snr[snr>=.9]
    return dict(snr90_db=float(above.index.min()) if len(above) else np.nan,
                held_out_power_accuracy=float(df.loc[held,"correct"].mean()),
                seen_power_accuracy=float(df.loc[~held,"correct"].mean()))


def paired_bootstrap(y,p1,p2,output,repeats):
    delta=(labels_from_prob(p1)==y).astype(float)-(labels_from_prob(p2)==y).astype(float)
    ci=bootstrap_ci(delta,repeats,123)
    return dict(accuracy_difference=float(delta.mean()),ci95_low=ci[0],ci95_high=ci[1])
