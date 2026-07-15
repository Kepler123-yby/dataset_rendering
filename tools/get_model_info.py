import os
import shutil

import numpy as np
import trimesh


class TransformModels(object):
    """把 asserts/models 下的 PLY 模型整理为 lm_full 的 models 目录格式:

        <save_dir>/models/<obj>/<obj>.ply    模型 (单位 m, 与 EPro-PnP eval 一致)
        <save_dir>/models/models_info.txt    每行: <obj_id> diameter <d> min_x <..> ...
                                             数值单位 mm (loader 读取时会 /1000)

    obj_id 需与 BOP scene_gt.json 中的 obj_id 及 EPro-PnP ref.py 的 idx2obj 一致,
    可在 configs 中用 obj_ids: {name: id} 显式指定, 否则按名称排序从 1 开始编号。
    """

    def __init__(self, models_configs, save_dir="datasets"):
        self.configs = models_configs
        self.save_dir = os.path.join(save_dir, "models")
        os.makedirs(self.save_dir, exist_ok=True)

        # 源模型单位 -> m 的缩放 (默认已是 m; 若源是 mm 则设 unit: mm)
        unit = str(models_configs.get("unit", "m")).lower()
        if unit == "m":
            self.scale_to_m = 1.0
        elif unit == "mm":
            self.scale_to_m = 0.001
        else:
            raise ValueError(f"Unsupported model unit: {unit}")

        model_names = sorted(
            name for name in os.listdir(self.configs["dir"])
            if name.lower().endswith(".ply")
        )
        if not model_names:
            raise FileNotFoundError(f"No .ply models in {self.configs['dir']}")

        obj_ids_cfg = models_configs.get("obj_ids") or {}
        self.models = []  # (obj_id, name, source_path, save_path)
        for i, model_name in enumerate(model_names):
            stem = model_name[:-4]
            obj_id = int(obj_ids_cfg.get(stem, i + 1))
            model_save_dir = os.path.join(self.save_dir, stem)
            os.makedirs(model_save_dir, exist_ok=True)
            self.models.append((
                obj_id,
                stem,
                os.path.join(self.configs["dir"], model_name),
                os.path.join(model_save_dir, model_name),
            ))
        self.models.sort(key=lambda m: m[0])

        self.info_save_path = os.path.join(self.save_dir, "models_info.txt")

    def copy_models(self):
        for _, _, source_path, save_path in self.models:
            if self.scale_to_m == 1.0:
                shutil.copy(source_path, save_path)
            else:
                mesh = trimesh.load(source_path, force="mesh")
                mesh.apply_scale(self.scale_to_m)
                mesh.export(save_path)

    def get_total_save_path(self):
        source_paths = [m[2] for m in self.models]
        save_paths = [m[3] for m in self.models]
        return source_paths, save_paths, self.info_save_path

    @staticmethod
    def compute_diameter(mesh):
        """最大顶点间距 (用凸包顶点降低计算量), 与 LineMOD models_info 的 diameter 定义一致"""
        pts = np.asarray(mesh.convex_hull.vertices, dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        return float(np.sqrt((diff ** 2).sum(axis=2)).max())

    def write_models_info(self):
        lines = []
        for obj_id, _, source_path, _ in self.models:
            mesh = trimesh.load(source_path, force="mesh")
            mesh.apply_scale(self.scale_to_m * 1000.0)  # -> mm
            bounds = mesh.bounds
            size = bounds[1] - bounds[0]
            diameter = self.compute_diameter(mesh)

            lines.append(
                "{} diameter {:.8f} min_x {:.8f} min_y {:.8f} min_z {:.8f} "
                "size_x {:.8f} size_y {:.8f} size_z {:.8f}\n".format(
                    obj_id, diameter,
                    bounds[0][0], bounds[0][1], bounds[0][2],
                    size[0], size[1], size[2],
                )
            )

        with open(self.info_save_path, "w") as f:
            f.writelines(lines)

    def transform_models_format(self):
        self.copy_models()
        self.write_models_info()
        print(f"models格式转换完成, 路径为{self.save_dir}")


if __name__ == "__main__":
    import yaml

    with open("configs/tools.yaml", "r") as f:
        configs = yaml.safe_load(f)

    TransformModels(configs["models"]).transform_models_format()
