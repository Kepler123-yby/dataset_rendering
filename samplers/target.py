import blenderproc as bproc
import numpy as np

class TargetOBJ(object):
    def __init__(self, target_obj_path, target_configs):
        # target物体的生成配置
        self.target_configs = target_configs

        # 加载物体
        self.target_objs = bproc.loader.load_obj(target_obj_path)
        # 设置
        for target_obj in self.target_objs:
            target_obj.set_shading_mode("auto", self.target_configs["shading_angle"])
            target_obj.set_cp("category_id", self.target_configs.get("category_id", 1))
            target_obj.hide(True)
        
    def set_location(self):
        for target_obj in self.target_objs:
            # 1. 设置随机位置
            target_obj.set_location([
                np.random.uniform(self.target_configs["location"]["x"][0], self.target_configs["location"]["x"][1]),
                np.random.uniform(self.target_configs["location"]["y"][0], self.target_configs["location"]["y"][1]),
                np.random.uniform(self.target_configs["location"]["z"][0], self.target_configs["location"]["z"][1])
            ])

            # 2. 设置材质
            material = target_obj.get_materials()[0]
            material.set_principled_shader_value("Roughness", np.random.uniform(self.target_configs["materials"]["Roughness"][0], self.target_configs["materials"]["Roughness"][1]))
            material.set_principled_shader_value("Specular IOR Level", np.random.uniform(self.target_configs["materials"]["Specular"][0], self.target_configs["materials"]["Specular"][1]))

            # 3. 显示物体
            target_obj.hide(False)
        
        base_location = self.target_objs[0].get_location()
        
        return base_location
    
    def get_objs(self):
        return self.target_objs
    
    def get_target_shape(self):
        target_shape = []
        for target_obj in self.target_objs:
            target_boxes = target_obj.get_bound_box()
            target_shape.append(max(target_boxes[:,0]) - min(target_boxes[:,0]))
            target_shape.append(max(target_boxes[:,1]) - min(target_boxes[:,1]))
            target_shape.append(max(target_boxes[:,2]) - min(target_boxes[:,2]))
        
        return target_shape