# Wi-Fi and Bluetooth Interference Recognition — PyCharm Project

A modular implementation of Group 17's proposed spectrogram CNN experiment. Every notebook represents a separate reproducible stage, and all code is shared in the `src/` Python package. Saved files connect the stages: you can close a notebook, restart PyCharm or switch kernels without losing earlier stages.

## 1. Open and install

1. Extract the ZIP and open **the entire RF_Interference_PyCharm folder** in PyCharm (not one notebook alone).
2. Select or create a Python **3.11** virtual environment in the project interpreter settings.
3. Open PyCharm's terminal in the project folder and install dependencies:

```bash
python --version
python -m pip install -r requirements.txt
pip install streamlit
python -m streamlit run app.py
```

PyCharm's notebook support or a local Jupyter server must be enabled. Select the same Python environment as your notebook kernel. Open the first .ipynb under notebooks/ and run each cell.

If you prefer Jupyter in your browser:

```bash
python -m jupyter notebook
```

### CPU/GPU

The code detects CUDA automatically. To check:
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

An NVIDIA GPU with a compatible driver and CUDA-enabled PyTorch build is recommended. If the printed value is False, the code still works on CPU but will be slower. To install a GPU-specific build, select compatible PyTorch 2.5.1 and torchvision 0.20.1 wheels from the official PyTorch installation instructions at https://pytorch.org/get-started/previous-versions/ . PyCharm itself does not need GPU acceleration. The first ResNet-18 run requires internet access to obtain pretrained model weights; there is no silent fallback to randomly initialized weights.

## 2. Run notebooks in order

| Notebook | What it does | Required previous stage |
|---|---|---|
| 00_environment_setup.ipynb | Dependencies, configuration and GPU detection | Install requirements |
| 01_dataset_generation.ipynb | Independent signal manifests, raw I/Q examples, balanced class labels | Setup |
| 02_data_preprocessing.ipynb | Reconstruct signals, STFT, fixed clipping, 128 × 128 resize, spectral features, images and normalization check | 01 |
| 03_cnn_training.ipynb | Custom CNN, augmentation, single-SNR experiment, early stopping | 02 |
| 04_transfer_learning_and_baselines.ipynb | Pretrained ResNet-18, Random Forest, SVM | 02 |
| 05_model_evaluation.ipynb | Reload trained models and calculate all metrics on held-out datasets | 03 & 04 |
| 06_model_comparison.ipynb | Model tables, comparison figures and experiment interpretation | 05 |

Each notebook reads the same config.yaml and uses shared modules. You can run them in different notebook kernels. The training stages only load training and validation datasets; evaluation is a separate stage.

## 3. Quick and full experiment

By default, the project uses `profile: quick` in config.yaml.

- Quick: 160 train / 40 validation / 80 test, 648 power-grid test captures, two training epochs.
- Full: 4,000 train / 800 validation / 1,200 test, 2,592 power-grid test captures, up to 30 epochs.
- Additional independent training/validation sets at fixed SNR are generated for CNN_single_SNR.
- Set `profile: full` after the quick implementation works, then rerun stages 01–06.
- Keep the same profile and configuration across all stages. Changes to dataset settings yield new cache folders; changes to training settings produce a new model/output run folder. Previous experiments are retained.
- For final research, adjust dataset counts and grid_per_class, and set train_seeds to [42, 43, 44, 45, 46] if compute resources allow. Quick results are not scientific evidence.

No external dataset download is required. The proposal describes simulated Wi-Fi-like and Bluetooth-like signals with controlled SNR and SIR. A public dataset such as MathWorks RF Frame Detection can be considered separately for external validation after checking labels.

### Data storage

Raw inputs are represented by deterministic signal manifests: split ID, seed, sample ID, class and power settings. The dataset-generation notebook also stores four actual complex I/Q captures for exploration. In the preprocessing stage, all planned raw signals are reconstructed from the manifests and converted to spectrograms. Set `store_raw_iq: true` in config.yaml to materialize every raw I/Q signal before preprocessing; the full run needs approximately 4 GB of additional disk space. This option is false by default to save disk space on a laptop.

## 4. Alternative: run from the terminal (without notebooks)

```bash
python run_pipeline.py --stage dataset
python run_pipeline.py --stage preprocess
python run_pipeline.py --stage cnn
python run_pipeline.py --stage transfer
python run_pipeline.py --stage baselines
python run_pipeline.py --stage evaluate
python run_pipeline.py --stage compare
```

Or run the entire pipeline using `python run_pipeline.py --stage all`. Add `--profile full` to override the configuration for a terminal run; use that same override on every stage. For notebooks, change config.yaml instead.

## 5. Folder structure

```text
RF_Interference_PyCharm/
├── config.yaml
├── requirements.txt
├── run_pipeline.py
├── README.md
├── VALIDATION.md
├── app.py # to to run the frontend side of the project
├── notebooks/
│   ├── 00_environment_setup.ipynb
│   ├── 01_dataset_generation.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_cnn_training.ipynb
│   ├── 04_transfer_learning_and_baselines.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_model_comparison.ipynb
├── src/
│   ├── settings.py
│   ├── signal_simulation.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── training.py
│   ├── metrics.py
│   ├── evaluation.py
│   └── visualization.py
├── data/
│   ├── raw/              # manifests, I/Q examples, optional full raw captures
│   └── processed/        # saved NPZ images, features, labels
├── models/              # trained PyTorch and sklearn weights
├── outputs/             # figures, CSVs, reports, experiment configuration
└── tests/
    └── test_pipeline.py
```

Directory placeholders are included; dataset and models are generated when you run the notebooks. Files are organized into profile/config-specific subdirectories to keep experiments separate.

## 6. Expected output

- Dataset plots and distribution CSV.
- CNN and ResNet weights and accuracy/loss/validation histories.
- Random Forest and SVM model files and validation tuning.
- Classification reports, confusion matrices, and ROC curves.
- Test prediction CSVs and error analysis.
- SNR/SIR overlap heatmaps and power sweep comparisons.
- Grad-CAM explanations on correct/incorrect examples where available.
- Per-seed metrics, model comparison mean/std, paired-bootstrap accuracy differences.

The model predicts two independent labels: Wi-Fi present and Bluetooth present. These combine into four states: noise only, Wi-Fi only, Bluetooth only, both. SNR uses active signal powers normalized against constant noise power; SIR describes Wi-Fi-to-Bluetooth active power and is meaningful only for overlap. The grid reports SIR results specifically for the overlap class. Use separate held-out test sets (not training accuracy) for final comparisons.

The signal simulator is simplified and does not implement full protocol packets or real hardware impairments. Do not claim real-world performance without external validation. See VALIDATION.md for the checks executed during preparation.




## chat link from claude
```
https://chatgpt.com/share/6b2ab342-ace8-83ee-92db-a3952810ea57
```