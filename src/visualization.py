"""Grad-CAM illustrations and cross-model comparison plots."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .signal_simulation import CLASSES, FLAGS
from .metrics import labels_from_prob, save_figure

def explain_cam(model,data,probs,cfg,device,out,transfer):
    from .models import grad_cam
    pred=labels_from_prob(probs)
    y=data["classes"]
    selected=[]
    correct=np.flatnonzero((pred==y)&(y==3))
    wrong=np.flatnonzero(pred!=y)
    if len(correct): selected.append(("Correct overlap",correct[0],0))
    if len(wrong):
        i=wrong[0]
        j=int(np.flatnonzero(FLAGS[y[i]]!=FLAGS[pred[i]])[0])
        selected.append(("Misclassification",i,j))
    if not selected:
        nonnoise=np.flatnonzero((pred==y)&(y!=0))
        if len(nonnoise):
            i=nonnoise[0]; selected.append(("Correct detection",i,int(np.argmax(FLAGS[y[i]]))))
    if not selected: return
    fig,axes=plt.subplots(len(selected),2,figsize=(10,4*len(selected)),squeeze=False)
    for row,(label,i,j) in enumerate(selected):
        cam=grad_cam(model,data,i,cfg,device,j,transfer)
        for ax in axes[row]:
            ax.imshow(data["images"][i],cmap="gray",origin="lower",aspect="auto",extent=[0,2,-10,10])
            ax.set(xlabel="Time (ms)",ylabel="Frequency offset (MHz)")
        axes[row,0].set_title(f"{label}\nTrue: {CLASSES[y[i]]}")
        axes[row,1].imshow(cam,cmap="jet",alpha=.45,origin="lower",aspect="auto",
                           extent=[0,2,-10,10],vmin=0,vmax=1)
        axes[row,1].set_title(f"Grad-CAM: {['Wi-Fi','Bluetooth'][j]} logit\nPredicted: {CLASSES[pred[i]]}")
    save_figure(fig,out/"grad_cam.png")


def comparison_figures(rows,root):
    df=pd.DataFrame(rows)
    df.to_csv(root/"model_comparison_all_runs.csv",index=False)
    metrics=["accuracy","macro_f1","overlap_recall","held_out_power_accuracy","training_seconds","inference_ms"]
    agg=df.groupby("model")[metrics].agg(["mean","std"])
    agg.to_csv(root/"model_comparison_mean_std.csv")
    means=df.groupby("model")[["accuracy","macro_f1","overlap_recall"]].mean()
    fig,ax=plt.subplots(figsize=(11,5))
    means.plot(kind="bar",ax=ax); ax.set_ylim(0,1.05); ax.set_ylabel("Score")
    ax.set_xlabel(""); ax.tick_params(axis="x",rotation=25)
    save_figure(fig,root/"model_comparison.png")
    # Compare mean model performance across training seeds.
    snr_series={}; sir_series={}
    for name,group in df.groupby("model"):
        run_snr=[]; run_sir=[]
        for seed in group.seed:
            d=root/f"seed_{seed}"/name
            run_snr.append(pd.read_csv(d/"accuracy_vs_snr.csv",index_col=0).iloc[:,0])
            run_sir.append(pd.read_csv(d/"overlap_recall_vs_sir.csv",index_col=0).iloc[:,0])
        snr_series[name]=pd.concat(run_snr,axis=1).mean(axis=1)
        sir_series[name]=pd.concat(run_sir,axis=1).mean(axis=1)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for name in snr_series:
        axes[0].plot(snr_series[name].index,snr_series[name].values,marker="o",label=name)
        axes[1].plot(sir_series[name].index,sir_series[name].values,marker="o",label=name)
    axes[0].set(xlabel="SNR (dB)",ylabel="Four-state accuracy")
    axes[1].set(xlabel="SIR (dB)",ylabel="Overlap recall at fixed SNR")
    for ax in axes: ax.grid(alpha=.3); ax.set_ylim(0,1.05); ax.legend(fontsize=8)
    save_figure(fig,root/"power_sweep_comparison.png")


