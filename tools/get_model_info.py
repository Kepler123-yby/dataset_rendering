import os
import trimesh
import shutil


class TransformModels(object):
    def __init__(self, models_configs, save_dir = "datasets"):
        self.configs = models_configs
        self.save_dir = os.path.join(save_dir, "models")

        os.makedirs(self.save_dir, exist_ok=True)

        # 获取必要参数
        self.source_model_paths = []
        self.model_save_paths = []
        # 获取模型名称
        model_names = os.listdir(self.configs["dir"])
        # 获取多个模型的保存路径
        for model_name in model_names:
            model_save_dir = os.path.join(self.save_dir, model_name[:-4])
            model_save_path = os.path.join(model_save_dir, model_name)
            
            os.makedirs(model_save_dir, exist_ok=True)

            self.model_save_paths.append(model_save_path)

            source_model_path = os.path.join(self.configs["dir"], model_name)
            self.source_model_paths.append(source_model_path)
        # 获取models_info.txt的保存路径
        self.info_save_path = os.path.join(self.save_dir, "models_info.txt")

        
    def copy_models(self):
        for source_path, save_path in zip(self.source_model_paths, self.model_save_paths):
            shutil.copy(source_path, save_path)

    def get_total_save_path(self):
        return self.source_model_paths, self.model_save_paths, self.info_save_path
        

    def write_models_info(self):
        for i in range(len(self.source_model_paths)):
            source_model_path = self.source_model_paths[i]

            mesh = trimesh.load(source_model_path, force="mesh")
            bounds = mesh.bounds
            size = bounds[1] - bounds[0]
            diameter = (size[0] ** 2 + size[1] ** 2 + size[2] ** 2) ** 0.5
            min_x, min_y, min_z = bounds[0]
            size_x, size_y, size_z = size

            line_list = [
                i,
                "diameter", diameter,
                "min_x", min_x,
                "min_y", min_y,
                "min_z", min_z,
                "size_x", size_x,
                "size_y", size_y,
                "size_z", size_z
            ]

            line = " ".join(map(str,line_list)) + "\n"

            with open(self.info_save_path, "w") as f:
                f.write(line)

        
    def transform_models_format(self):
        self.copy_models()
        self.write_models_info()

        print(f"models格式转换完成, 路径为{self.save_dir}")