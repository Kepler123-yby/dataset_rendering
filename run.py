from tools.get_real import TransformReal
from tools.get_model_info import TransformModels
import yaml
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BOP train_pbr -> lm_full 格式转换")
    parser.add_argument("--cfg", default="configs/tools.yaml")
    parser.add_argument("--save-dir", default="datasets")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        configs = yaml.safe_load(f)

    transformer_real = TransformReal(configs["real"], save_dir=args.save_dir)
    transformer_real.transform_dataset()
    transformer_model = TransformModels(configs["models"])
    transformer_model.transform_models_format()

