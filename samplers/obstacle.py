import blenderproc as bproc
import numpy as np
import math
import os

class Obstacle(object):
    def __init__(self, obstacle_dir, obstacle_configs):
        self.obstacle_configs = obstacle_configs

        # 加载遮挡物
        obstacle_names = os.listdir(obstacle_dir)
        self.obstacles = []
        for obstacle_name in obstacle_names:
            obstacle_path = os.path.join(obstacle_dir, obstacle_name)
            obstacle = bproc.loader.load_obj(obstacle_path)
            self.obstacles.extend(obstacle)
        
        # 设置自动平滑着色和隐藏
        for obstacle in self.obstacles:
            obstacle.set_shading_mode("auto", self.obstacle_configs["shading_angle"])
            obstacle.set_scale([self.obstacle_configs["scale"][0], self.obstacle_configs["scale"][1], self.obstacle_configs["scale"][2]])
            obstacle.hide(True)
    
    def choose_visible_obstacles(self, num_visible):
        self.visible_obstacles = np.random.choice(
            self.obstacles,
            p=[1/len(self.obstacles)] * len(self.obstacles),
            size=num_visible,
            replace=False
        )
        # np.random.choice 返回 ndarray，转成原生 list 才能调用对象方法
        self.visible_obstacles = list(self.visible_obstacles)
        for obstacle in self.visible_obstacles:
            obstacle.hide(False)
    
    def set_location(self, base_location, target_shape, camera_location=None):
        # 1. 根据 none_rate 决定是否不放置遮挡物
        none_rate = self.obstacle_configs.get("none_rate", 0.0)
        if np.random.rand() < none_rate:
            self.visible_obstacles = []
            return

        # 2. 选择可见遮挡物数量
        num_visible = self.obstacle_configs["num_visible"]
        if isinstance(num_visible, (list, tuple)) and len(num_visible) == 2:
            num_visible = np.random.randint(num_visible[0], num_visible[1] + 1)
        else:
            num_visible = int(num_visible)
        self.choose_visible_obstacles(num_visible)

        # 3. 采样目标遮挡率（屏幕遮挡率的近似，实际取决于渲染）
        obstruction_rate = np.random.choice(
            self.obstacle_configs["obstruction_level"]["radio"],
            p=self.obstacle_configs["obstruction_level"]["weights"],
            size=1
        )[0]

        # 4. 确定遮挡物主要摆放方向：以相机-目标连线为基准，使遮挡物位于相机和目标之间
        if camera_location is not None:
            direction = np.array(camera_location) - np.array(base_location)
            direction[2] = 0.0  # 投影到水平面
            norm = np.linalg.norm(direction)
            if norm < 1e-8:
                base_angle = np.random.uniform(0, 2 * math.pi)
            else:
                base_angle = math.atan2(direction[1], direction[0])
        else:
            base_angle = np.random.uniform(0, 2 * math.pi)

        # 遮挡物在相机方向周围 ±75° 范围内分散
        spread = math.radians(75)

        for i, visible_obstacle in enumerate(self.visible_obstacles):
            # 1. 设置遮挡物随机旋转
            obstacle_rotation = bproc.sampler.uniformSO3()
            visible_obstacle.set_rotation_euler(obstacle_rotation)
            
            # 2. 取得遮挡物 xyz 方向的尺寸
            obstacle_box = visible_obstacle.get_bound_box()
            length_x = max(obstacle_box[:,0]) - min(obstacle_box[:,0])
            length_y = max(obstacle_box[:,1]) - min(obstacle_box[:,1])
            obs_height = max(obstacle_box[:,2]) - min(obstacle_box[:,2])
            obs_diag_xy = math.sqrt(length_x ** 2 + length_y ** 2) * 0.5

            # 3. 计算遮挡物与目标在水平面上的距离
            target_radius = sum(target_shape[0:2]) / 4
            gap = np.random.uniform(0.01, 0.05)
            distance_xy = target_radius + obs_diag_xy + gap

            # 4. 确定该遮挡物的角度
            if num_visible == 1:
                angle = base_angle
            else:
                angle = base_angle - spread / 2 + i * spread / (num_visible - 1)

            x = base_location[0] + distance_xy * math.cos(angle)
            y = base_location[1] + distance_xy * math.sin(angle)

            # 5. 根据目标遮挡率计算遮挡物高度位置
            # 假设：目标顶部在 base_location[2] + target_shape[2]/2
            # 遮挡率 rate 表示目标从顶部向下被遮挡的比例
            rate = float(np.clip(obstruction_rate + np.random.uniform(-0.05, 0.05), 0.0, 1.0))
            target_top = base_location[2] + target_shape[2] / 2
            obstacle_top = target_top - rate * target_shape[2]
            z = obstacle_top - obs_height / 2

            visible_obstacle.set_location([x, y, z])

    def set_hide(self):
        for obstacle in self.obstacles:
            obstacle.hide(True)

    def get_vision(self):
        return self.visible_obstacles
