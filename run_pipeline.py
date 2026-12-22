"""Alternative to notebooks. Run from PyCharm's terminal or Run Configuration."""
import argparse
from src.settings import load_config
from src.dataset import generate_dataset, preprocess_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["dataset","preprocess","cnn","transfer","baselines","evaluate","compare","all"],default="all")
    parser.add_argument("--profile",choices=["quick","full"],default=None,
                        help="Override config.yaml profile. Use the same profile for all stages.")
    args=parser.parse_args()
    cfg=load_config(args.profile)
    stages=["dataset","preprocess","cnn","transfer","baselines","evaluate","compare"]
    for stage in stages if args.stage=="all" else [args.stage]:
        print(f"\n=== {stage.upper()} ===")
        if stage=="dataset":
            print(generate_dataset(cfg))
        elif stage=="preprocess":
            print(preprocess_dataset(cfg))
        elif stage in ("cnn","transfer"):
            from src.training import train_neural_models
            print(train_neural_models(cfg,stage))
        elif stage=="baselines":
            from src.training import train_classical_models
            print(train_classical_models(cfg))
        elif stage=="evaluate":
            from src.evaluation import evaluate_models
            print(evaluate_models(cfg))
        elif stage=="compare":
            from src.evaluation import compare_models
            print(compare_models(cfg))
    print("Data:",cfg["processed_dir"])
    print("Models:",cfg["model_dir"])
    print("Results:",cfg["output_dir"])


if __name__=="__main__":
    main()
