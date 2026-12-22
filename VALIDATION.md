# Verification performed

- All Python modules and code cells of all seven notebooks compiled successfully.
- Three automated pipeline tests passed: source-signal reproducibility and dimensions, stage-to-stage manifest/processed-array persistence and split independence, and optional memory-mapped raw I/Q storage.
- The independent command-line dataset and preprocessing stages ran in quick mode and produced all six partitions.
- The dataset generation and preprocessing notebooks were also executed from the notebooks/ folder using independent namespaces, demonstrating that their saved data and project discovery do not depend on prior notebook variables.
- The Random Forest and SVM training stage ran in a separate process, saved checkpoint files, and both checkpoints were reloaded for independent test and grid evaluation. Confusion matrix, classification report and SNR/SIR plots were generated.
- Quick-mode results are for integration checks only; they are not final research evidence.
- PyTorch and torchvision were not installed in the preparation environment. The CNN, ResNet-18 and Grad-CAM code is included and source-validated, but neural model training/checkpoint evaluation have not been execution-tested here. Run the quick experiment locally first.
- The project has no prefilled model results or pretrained checkpoints. All your experiment outputs will be generated when you run it.

To rerun the available lightweight tests, run `python -m unittest discover -s tests -v` in the project root.
