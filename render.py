import blenderproc as bproc
import numpy as np
import argparse
import yaml
import sys
import os
import shutil

from samplers.camera import Camera
from samplers.lighting import Lighting
from samplers.target import TargetOBJ
from samplers.obstacle import Obstacle

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, default="configs/default.yaml")
parser.add_argument("--asserts_path", type=str, default="asserts")
parser.add_argument("--output_path", type=str, default="output")
parser.add_argument("--num_scenes", type=int, default=1500)
parser.add_argument("--bop_path", type=str, default="bop_toolkit")
args = parser.parse_args()

bproc.init()

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(args.bop_path)

# 加载配置文件
with open(args.config_path, "r") as f:
    configs = yaml.load(f, Loader=yaml.FullLoader)

# 获取各组件配置
target_configs = configs["target"]
obstacle_configs = configs["obstacle"]
lighting_configs = configs["lighting"]
camera_configs = configs["camera"]

# 获取各组件目录
target_objs_path = os.path.join(args.asserts_path, "models", "cores.ply")

obstacles_dir = os.path.join(args.asserts_path, "bop", "models")

haven_dir = os.path.join(args.asserts_path, "haven")

# 初始化各组件
target_obj = TargetOBJ(target_objs_path, target_configs)
obstacles = Obstacle(obstacles_dir, obstacle_configs)
lighting = Lighting(lighting_configs)
camera = Camera(camera_configs)

# activate depth rendering without antialiasing and set amount of samples for color rendering
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(50)

# 清理已有的 BOP 输出目录，避免 append 模式因旧目录缺少 scene_gt.json 而失败
bop_output_dir = os.path.join(args.output_path, 'bop_data')
if os.path.exists(bop_output_dir):
    shutil.rmtree(bop_output_dir)

for i in range(args.num_scenes):
    # 设置随机种子
    np.random.seed(i)

    # 设置物体位置
    base_location = target_obj.set_location()
    target_objs = target_obj.get_objs()
    target_shape = target_obj.get_target_shape()

    # 采样参考相机位置，用于指导遮挡物摆放
    reference_camera_location = camera.sample_reference_location(base_location)

    # 遮挡物位置设置（传入参考相机位置，使遮挡物位于相机和目标之间）
    obstacles.set_location(base_location, target_shape, camera_location=reference_camera_location)

    visible_objs = obstacles.get_vision()

    bop_bvh_tree = bproc.object.create_bvh_tree_multi_objects(target_objs + visible_objs)

    for frame in range(20):
        # 相机位置设置
        camera.set_camera_location(
            base_location=base_location,
            target_objs=target_objs,  
            frame=frame              
        )

        # 灯光位置设置
        lighting.set_energy_and_cold()
        lighting.set_location(base_location=base_location)

    # HDRI 在种子设置后选择
    haven_hdri_path = bproc.loader.get_random_world_background_hdr_img_path_from_haven(haven_dir)
    bproc.world.set_world_background_hdr_img(haven_hdri_path)

    data = bproc.renderer.render()

    bproc.writer.write_bop(os.path.join(args.output_path, 'bop_data'),
                           target_objects=target_objs,
                           dataset='lm',
                           depth_scale=0.1,
                           depths=data["depth"],
                           colors=data["colors"], 
                           color_file_format="JPEG",
                           ignore_dist_thres=10)

    obstacles.set_hide()
