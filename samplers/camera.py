import blenderproc as bproc
import numpy as np
import math

class Camera(object):
    def __init__(self, camera_configs):
        self.camera_configs = camera_configs

        # 记录参考相机的方位角（度），用于把实际相机约束在同一扇区
        self.reference_azimuth = None

        bproc.camera.set_intrinsics_from_K_matrix(camera_configs["K"], camera_configs["size"][0], camera_configs["size"][1])

    def sample_reference_location(self, base_location):
        """Sample a reference camera position for obstacle placement."""
        location = bproc.sampler.shell(
            center=base_location,
            radius_min=self.camera_configs["location"]["radius_min"],
            radius_max=self.camera_configs["location"]["radius_max"],
            elevation_min=self.camera_configs["location"]["elevation_min"],
            elevation_max=self.camera_configs["location"]["elevation_max"]
        )

        # 用与 shell 相同的约定 (az = atan2(y, x)) 记录参考方位角，
        # 与 obstacle.set_location 里计算 base_angle 的方式保持一致
        direction = np.array(location) - np.array(base_location)
        self.reference_azimuth = math.degrees(math.atan2(direction[1], direction[0]))

        return location

    def set_camera_location(self, base_location, target_objs, frame):
        loc_cfg = self.camera_configs["location"]

        # 方案 A：把实际相机的方位角约束在参考方向 ± azimuth_spread 内，
        # 使单次遮挡物摆放对全部 20 帧都大致成立
        azimuth_spread = loc_cfg.get("azimuth_spread", 30)
        if self.reference_azimuth is None:
            azimuth = np.random.uniform(-180, 180)
        else:
            azimuth = self.reference_azimuth + np.random.uniform(-azimuth_spread, azimuth_spread)

        # 手动复刻 shell 的球面采样（避免直接给 shell 传越界/环绕的 azimuth_min/max 触发断言），
        # 约定与 Shell.py 完全一致：dir = [cos(el)cos(az), cos(el)sin(az), sin(el)]
        el = math.radians(np.random.uniform(loc_cfg["elevation_min"], loc_cfg["elevation_max"]))
        az = math.radians(azimuth)
        radius = np.random.uniform(loc_cfg["radius_min"], loc_cfg["radius_max"])
        direction_vector = np.array([
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el)
        ])
        camera_location = direction_vector * radius + np.array(base_location)

        poi = bproc.object.compute_poi(target_objs)

        base_angle = np.random.choice(
            self.camera_configs["rotation"]["angles"],
            p=self.camera_configs["rotation"]["weights"],
            size=1
        )

        roi_offset = np.clip(np.random.normal(0, 5), -10, 10)

        rot_ruler = math.radians(base_angle + roi_offset)

        cam_rotation = bproc.camera.rotation_from_forward_vec(poi-camera_location, inplane_rot=rot_ruler)
        cam2world_matrix = bproc.math.build_transformation_mat(camera_location, cam_rotation)
        
        bproc.camera.add_camera_pose(cam2world_matrix, frame=frame)
