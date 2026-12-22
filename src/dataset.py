"""Stage 1: build reproducible raw-signal manifests.
Stage 2: convert those captures to spectrograms/features and load saved arrays.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from .signal_simulation import CLASSES, FLAGS, simulate
from .preprocessing import spectrogram_and_features
from .settings import split_names

def make_plan(cfg, split):
    """Balanced labels, independent seed namespaces, held-out power values."""
    d = cfg["dataset"]
    ids = {"train": 1, "validation": 2, "test": 3, "grid": 4,
           "train_single": 5, "validation_single": 6}
    sid = ids[split]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], sid, 99999999]))
    if split == "grid":
        plan = [(c, s, r) for s in d["test_snr_db"] for r in d["test_sir_db"]
                for c in range(4) for _ in range(d["grid_per_class"])]
    else:
        single = split.endswith("_single")
        base = split.replace("_single", "")
        trainlike = base in ("train", "validation")
        snrs = [d["single_snr_db"]] if single else d["train_snr_db" if trainlike else "test_snr_db"]
        sirs = d["train_sir_db" if trainlike else "test_sir_db"]
        plan = [(i%4, rng.choice(snrs), rng.choice(sirs)) for i in range(d[base])]
    plan = np.asarray(plan, dtype=np.float32)
    return sid, plan[rng.permutation(len(plan))]


def create_manifest(cfg, split):
    """Record every capture's label, SNR, SIR and unique seed namespace."""
    raw = Path(cfg["raw_dir"])
    path = raw / f"{split}_manifest.npz"
    sid, plan = make_plan(cfg, split)
    classes = plan[:,0].astype(np.int64)
    manifest = dict(classes=classes, labels=FLAGS[classes], snr_db=plan[:,1],
                    sir_db=plan[:,2], sample_id=np.arange(len(plan)),
                    seed=np.int64(cfg["seed"]), split_id=np.int64(sid))
    np.savez_compressed(path, **manifest)
    # CSV is easy to inspect in PyCharm/Excel. Noise-only SNR and non-overlap SIR
    # are sweep coordinates only, not physically defined quantities.
    df = pd.DataFrame(dict(sample_id=manifest["sample_id"], seed=cfg["seed"], split_id=sid,
                           class_id=classes, class_name=[CLASSES[c] for c in classes],
                           wifi=manifest["labels"][:,0].astype(int),
                           bluetooth=manifest["labels"][:,1].astype(int),
                           snr_db=manifest["snr_db"], sir_db=manifest["sir_db"]))
    df.to_csv(raw/f"{split}_manifest.csv",index=False)
    return manifest


def load_manifest(cfg, split):
    path = Path(cfg["raw_dir"])/f"{split}_manifest.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run notebook 01 (dataset generation) first.")
    with np.load(path,allow_pickle=False) as z:
        return {key:z[key] for key in z.files}


def reconstruct_capture(cfg, manifest, i):
    return simulate(int(manifest["seed"]), int(manifest["split_id"]), int(manifest["sample_id"][i]),
                    int(manifest["classes"][i]), float(manifest["snr_db"][i]),
                    float(manifest["sir_db"][i]),cfg["signal"])


def materialize_raw(cfg, split, manifest):
    """Optional: save complex64 I/Q captures without loading all into RAM."""
    raw=Path(cfg["raw_dir"])
    final=raw/f"{split}_iq.npy"
    if final.exists():
        return final
    temp=raw/f"{split}_iq.tmp.npy"
    samples=int(cfg["signal"]["sample_rate"]*cfg["signal"]["duration_ms"]/1000)
    arr=open_memmap(temp,mode="w+",dtype=np.complex64,shape=(len(manifest["classes"]),samples))
    for i in range(len(arr)):
        arr[i]=reconstruct_capture(cfg,manifest,i)
        if (i+1)%500==0: print(f"{split} raw: {i+1}/{len(arr)}",flush=True)
    arr.flush()
    del arr
    temp.replace(final)
    return final


def generate_dataset(cfg):
    manifests={}
    for name in split_names(cfg):
        manifest=create_manifest(cfg,name)
        manifests[name]=manifest
        if cfg["store_raw_iq"]:
            materialize_raw(cfg,name,manifest)
        print(f"{name}: {len(manifest['classes'])} captures planned")
    # Always save a real generated example from each class.
    train=manifests["train"]
    idx=[int(np.flatnonzero(train["classes"]==c)[0]) for c in range(4)]
    signals=np.stack([reconstruct_capture(cfg,train,i) for i in idx])
    np.savez_compressed(Path(cfg["raw_dir"])/"raw_iq_examples.npz",
                        signals=signals, classes=np.arange(4), sample_id=idx)
    counts=pd.DataFrame({name:np.bincount(m["classes"],minlength=4)
                         for name,m in manifests.items()},index=CLASSES).T
    counts.to_csv(Path(cfg["raw_dir"])/"class_counts.csv")
    return counts


def processed_path(cfg,split):
    return Path(cfg["processed_dir"])/f"{split}.npz"


def prepare_split(cfg,split):
    """Load raw signal recipe/array and cache 128 × 128 spectrograms."""
    m=load_manifest(cfg,split)
    path=processed_path(cfg,split)
    if path.exists():
        print(f"Using cached {path.name}")
        return path
    raw_path=Path(cfg["raw_dir"])/f"{split}_iq.npy"
    raw=np.load(raw_path,mmap_mode="r") if raw_path.exists() else None
    size=cfg["signal"]["image_size"]
    images=np.empty((len(m["classes"]),size,size),dtype=np.uint8)
    features=[]
    for i in range(len(images)):
        x=raw[i] if raw is not None else reconstruct_capture(cfg,m,i)
        im,feat=spectrogram_and_features(x,cfg["signal"])
        images[i]=im; features.append(feat)
        if (i+1)%500==0: print(f"{split} preprocessing {i+1}/{len(images)}",flush=True)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,images=images,features=np.asarray(features),**m)
    temp.replace(path)
    print(f"Saved {path.name}: {images.shape}")
    return path


def load_processed(cfg,split):
    path=processed_path(cfg,split)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run notebooks 01 and 02 first.")
    with np.load(path,allow_pickle=False) as z:
        return {key:z[key] for key in z.files}


def preprocess_dataset(cfg):
    for name in split_names(cfg):
        prepare_split(cfg,name)
    from .metrics import dataset_figures
    # Only train images are used for visual exploration; other partitions
    # contribute class counts and are not used in model development.
    splits={name:load_processed(cfg,name) for name in split_names(cfg)}
    dataset_figures(splits,Path(cfg["output_dir"]))
    return {name: data["images"].shape for name,data in splits.items()}
