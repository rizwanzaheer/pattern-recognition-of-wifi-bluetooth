# app.py â€” place this file in the RF_Interference_PyCharm project root.
# Install: pip install streamlit
# Run:     python -m streamlit run app.py

from pathlib import Path
import copy
import io
import json
import zipfile

import numpy as np
import pandas as pd
import yaml
import joblib
from matplotlib.figure import Figure

from src.signal_simulation import CLASSES, simulate
from src.preprocessing import spectrogram_and_features

ROOT = Path(__file__).resolve().parent


def discover_models():
    """Find trained checkpoints produced by notebooks 03 and 04."""
    models = {}
    for meta_path in sorted((ROOT / "models").glob("*/seed_*/*/training_metadata.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            run = meta_path.parents[2].name
            config_path = ROOT / "outputs" / run / "resolved_config.yaml"
            if not config_path.exists():
                continue
            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if cfg["run_id"] != meta["run_id"]:
                continue
            kind = meta["kind"]
            if kind not in ("cnn", "resnet", "random_forest", "svm"):
                continue
            filename = "model.pt" if kind in ("cnn", "resnet") else "model.joblib"
            checkpoint = meta_path.parent / filename
            if checkpoint.is_file():
                label = f"{meta['model']} | {run} | seed {meta['seed']}"
                models[label] = (checkpoint, kind, cfg, run, meta)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            continue
    return dict(sorted(models.items(), key=lambda item: (
        item[1][2]["profile"] != "full",
        item[1][4]["model"] != "CNN_mixed", item[0]
    )))


def read_iq(file_bytes, filename, n):
    """Read one complex capture. Never load pickled NumPy objects."""
    if len(file_bytes) > 8 * 1024**2:
        raise ValueError("Maximum upload size is 8 MB.")
    if filename.lower().endswith(".npz"):
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
            if sum(f.file_size for f in archive.infolist()) > 16 * 1024**2:
                raise ValueError("The uncompressed NPZ is too large.")
        with np.load(io.BytesIO(file_bytes), allow_pickle=False) as data:
            key = next((k for k in ("signal", "iq", "samples", "arr_0") if k in data.files), None)
            if key is None:
                if len(data.files) != 1:
                    raise ValueError("NPZ must contain one array or a key named signal, iq or samples.")
                key = data.files[0]
            x = data[key]
    else:
        x = np.load(io.BytesIO(file_bytes), allow_pickle=False)

    if x.shape == (n, 2) and np.isrealobj(x):
        x = x[:, 0] + 1j * x[:, 1]
    if x.shape != (n,) or not np.iscomplexobj(x):
        raise ValueError(f"Expected {n:,} complex I/Q samples, or an ({n}, 2) real/imag array.")
    x = x.astype(np.complex64)
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e6:
        raise ValueError("The capture contains non-finite or excessively large values.")
    return x


def load_estimator(path, kind, cfg):
    """Load your own local checkpoint. No model is trained in the web app."""
    if kind in ("random_forest", "svm"):
        return joblib.load(path)

    import torch
    from src.models import build_model

    architecture_cfg = copy.deepcopy(cfg)
    # The learned weights are already in the saved checkpoint.
    architecture_cfg["training"]["pretrained"] = False
    model = build_model(kind, architecture_cfg)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def predict(model, kind, image, features):
    """Reuse the very same preprocessing used by the training project."""
    if kind in ("random_forest", "svm"):
        outputs = model.predict_proba(features.reshape(1, -1))
        probs = np.array([p[0, 1] for p in outputs])
    else:
        import torch
        from src.models import SpectrogramDataset

        data = {
            "images": image[None, :, :],
            "labels": np.zeros((1, 2), dtype=np.float32),
            "classes": np.zeros(1, dtype=np.int64),
        }
        dataset = SpectrogramDataset(data, transfer=(kind == "resnet"))
        x, _ = dataset[0]
        with torch.no_grad():
            probs = model(x.unsqueeze(0)).sigmoid().cpu().numpy()[0]

    wifi, bluetooth = probs >= 0.5
    predicted_class = int(wifi) + 2 * int(bluetooth)
    return predicted_class, probs


def plot_spectrogram(image, cfg):
    sig = cfg["signal"]
    db = sig["db_min"] + image.astype(float) / 255 * (sig["db_max"] - sig["db_min"])
    half_bw = sig["sample_rate"] / 2e6
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    graph = ax.imshow(
        db, origin="lower", aspect="auto", cmap="magma",
        extent=[0, sig["duration_ms"], -half_bw, half_bw],
        vmin=sig["db_min"], vmax=sig["db_max"],
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency offset (MHz)")
    fig.colorbar(graph, ax=ax, label="Relative spectral power (dB)")
    fig.tight_layout()
    return fig


def main():
    import streamlit as st

    st.set_page_config(
        page_title="RF Signal Lab",
        page_icon="ðŸ“¡",
        layout="wide",
    )

    @st.cache_resource
    def cached_model(path, kind, cfg, modified):
        # The file modification time invalidates the cache after retraining.
        return load_estimator(path, kind, cfg)

    st.title("ðŸ“¡ RF Signal Lab")
    st.caption("Wi-Fi and Bluetooth interference detection in the 2.4 GHz band")

    all_models = discover_models()
    st.sidebar.header("Model & signal settings")
    selected = st.sidebar.selectbox(
        "Trained model", list(all_models) + ["Simulation only"]
    )
    entry = all_models.get(selected)

    if entry:
        path, kind, cfg, run, meta = entry
        st.sidebar.caption(f"Experiment: {cfg['profile']}")
        if cfg["profile"] == "quick":
            st.sidebar.warning("Quick experiment â€” not final research results.")
    else:
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        st.sidebar.info("Train models in notebooks 03 and 04 to enable classification.")

    fs = cfg["signal"]["sample_rate"]
    duration = cfg["signal"]["duration_ms"]
    n = int(fs * duration / 1000)

    mode = st.sidebar.radio("Input source", ["Generate signal", "Upload I/Q signal"])
    uploaded = None
    true_class = None

    if mode == "Generate signal":
        true_class = st.sidebar.selectbox("Simulated signal", range(4), format_func=lambda i: CLASSES[i])
        snr = st.sidebar.slider("SNR (dB)", -10, 30, 15, 5, disabled=(true_class == 0))
        sir = st.sidebar.slider(
            "Wi-Fi / Bluetooth SIR (dB)", -20, 20, 0, 5,
            disabled=(true_class != 3),
        )
        seed = int(st.sidebar.number_input("Simulation seed", min_value=0, max_value=1_000_000, value=2026, step=1))
    else:
        uploaded = st.sidebar.file_uploader("Upload one I/Q capture", type=["npy", "npz"])
        st.sidebar.caption(f"Required: {n:,} complex samples at {fs/1e6:g} MS/s ({duration:g} ms).")

    analyze = st.sidebar.button("Analyze signal", type="primary", use_container_width=True)

    a, b = st.columns(2)
    a.metric("Sampling rate", f"{fs/1e6:g} MS/s")
    b.metric("Capture length", f"{duration:g} ms")

    analyzer_tab, results_tab = st.tabs(["Signal analyzer", "Model evaluation"])

    with analyzer_tab:
        if analyze:
            try:
                with st.spinner("Processing wireless signalâ€¦"):
                    if mode == "Generate signal":
                        # Independent seed namespace: not reused training/test data.
                        x = simulate(seed, 100, 0, true_class, snr, sir, cfg["signal"])
                    else:
                        if uploaded is None:
                            raise ValueError("Upload an I/Q capture first.")
                        x = read_iq(uploaded.getvalue(), uploaded.name, n)

                    image, features = spectrogram_and_features(x, cfg["signal"])
                    left, right = st.columns([3, 2])
                    with left:
                        st.subheader("Timeâ€“frequency spectrogram")
                        st.pyplot(plot_spectrogram(image, cfg))
                    with right:
                        st.subheader("Classification")
                        if true_class is not None:
                            st.caption(f"Simulated ground truth: {CLASSES[true_class]}")
                        if entry:
                            model = cached_model(str(path), kind, cfg, path.stat().st_mtime)
                            prediction, probabilities = predict(model, kind, image, features)
                            st.success(f"Detected class: {CLASSES[prediction]}")
                            if true_class is not None:
                                if prediction == true_class:
                                    st.caption("Prediction matches the simulated label.")
                                else:
                                    st.warning("Prediction differs from the simulated label.")
                            for technology, probability in zip(("Wi-Fi", "Bluetooth"), probabilities):
                                st.write(f"**{technology} presence:** {probability:.1%}")
                                st.progress(float(np.clip(probability, 0, 1)))
                            st.caption("Two independent model probabilities; detection threshold = 50%.")
                        else:
                            st.info("Spectrogram generated. Select a saved trained model for predictions.")
                    if mode == "Upload I/Q signal":
                        st.warning("Real signals may have different power scales and hardware characteristics. The models were trained on simplified simulations.")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
        else:
            st.subheader("Analyze a wireless capture")
            st.write("Choose a simulated signal or upload complex I/Q samples, then click **Analyze signal**.")
            preview = ROOT / "examples" / "generated_spectrogram_preview.png"
            if preview.is_file():
                st.image(str(preview), caption="Examples generated by the project's simulator")

    with results_tab:
        st.subheader("Saved experiment results")
        runs = sorted(p.parent for p in (ROOT / "outputs").glob("*/model_comparison_all_runs.csv"))
        if not runs:
            st.info("Run notebooks 05 and 06 to generate the model evaluation and comparison results.")
        else:
            selected_run = st.selectbox("Evaluation run", runs, format_func=lambda p: p.name)
            if selected_run.name.startswith("quick"):
                st.warning("These are quick-run results, not final experimental evidence.")
            df = pd.read_csv(selected_run / "model_comparison_all_runs.csv")
            columns = [c for c in ["model", "seed", "accuracy", "macro_f1", "overlap_recall", "inference_ms"] if c in df.columns]
            st.dataframe(df[columns], use_container_width=True, hide_index=True)
            for filename in ["model_comparison.png", "power_sweep_comparison.png"]:
                image_path = selected_run / filename
                if image_path.is_file():
                    st.image(str(image_path), use_container_width=True)

            details = sorted(p.parent for p in selected_run.glob("seed_*/*/classification_report.csv"))
            if details:
                detail = st.selectbox("Model evaluation details", details,
                                      format_func=lambda p: f"{p.parent.name} Â· {p.name}")
                st.dataframe(pd.read_csv(detail / "classification_report.csv"), use_container_width=True)
                for filename in ["confusion_matrix.png", "accuracy_loss_curves.png",
                                 "roc_curves.png", "snr_sir_heatmap.png", "grad_cam.png"]:
                    image_path = detail / filename
                    if image_path.is_file():
                        st.image(str(image_path), use_container_width=True)

    st.caption("Research prototype Â· simulated wireless signals; not validated for real-world hardware.")


if __name__ == "__main__":
    main()

