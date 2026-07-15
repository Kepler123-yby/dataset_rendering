import argparse
import json
import os
import pickle
from multiprocessing import Pool

import cv2
import numpy as np


def _init_worker():
    cv2.setNumThreads(1)


class TransformReal(object):
    """把 BlenderProc 渲染的 BOP 格式数据 (output/bop_data/lm/train_pbr) 转换为
    EPro-PnP-6DoF (CDPN) 使用的 lm_full 格式, 目录约定见 EPro-PnP-6DoF_v2/lib/ref.py:

        <save_dir>/real_train/<name>/<scene>_<img>-color.png   RGB (png)
                                     <scene>_<img>-depth.png   深度 (uint16, 单位 mm)
                                     <scene>_<img>-label.png   可见掩码 (像素值 = obj_id)
                                     <scene>_<img>-box.txt     可见框 x y w h (每行一个值)
                                     <scene>_<img>-pose.txt    3x4 位姿 [R|t], t 单位 m
                                     <scene>_<img>-coor.pkl    {u,l,h,w,coor(h,w,3)float32}
                                                               物体系表面点坐标, 单位 m
        <save_dir>/real_test/<name>/ 同上, 但 box 存为 -box_fasterrcnn.txt (x1 y1 x2 y2)

    coor 由渲染深度反投影得到: 对可见掩码内的像素, 先用内参把深度反投影到相机系,
    再用 R^T (p - t) 变换到物体坐标系; 掩码外 / 无深度的像素置 0。
    """

    def __init__(self, configs, save_dir="datasets"):
        self.configs = configs
        # 目标物体在 scene_gt.json 中的 obj_id, 同时也是 label.png 的像素值,
        # 需与 EPro-PnP ref.py 中 idx2obj 里该物体的编号一致
        self.obj_id = int(configs.get("obj_id", 1))
        # 可见比例低于该阈值的样本直接跳过 (遮挡过重, 无监督价值)
        self.min_visib_fract = float(configs.get("min_visib_fract", 0.1))
        self.workers = int(configs.get("workers", max(1, (os.cpu_count() or 2) // 2)))

        self.train_save_dir = os.path.join(save_dir, "real_train", configs["name"])
        self.test_save_dir = os.path.join(save_dir, "real_test", configs["name"])
        os.makedirs(self.train_save_dir, exist_ok=True)
        os.makedirs(self.test_save_dir, exist_ok=True)

        source_dir = configs["dir"]
        source_dir_trainpbr = os.path.join(source_dir, "train_pbr")
        scene_names = sorted(
            name for name in os.listdir(source_dir_trainpbr)
            if os.path.isdir(os.path.join(source_dir_trainpbr, name))
        )
        if not scene_names:
            raise FileNotFoundError(f"No scene dirs found in {source_dir_trainpbr}")

        self.cam_params = self.get_camera_params(source_dir)

        # 按场景划分 train/test, 固定种子保证可复现
        np.random.seed(42)
        train_names = np.random.choice(
            scene_names,
            size=int(len(scene_names) * self.configs["split_rate"]),
            replace=False,
        ).tolist()
        test_names = [name for name in scene_names if name not in train_names]

        self.real_source_train_dir = self.get_real_source_dir(source_dir_trainpbr, sorted(train_names))
        self.real_source_test_dir = self.get_real_source_dir(source_dir_trainpbr, test_names)

    def transform_dataset(self):
        train_saved, train_skipped = self.transform(self.real_source_train_dir, "train")
        test_saved, test_skipped = self.transform(self.real_source_test_dir, "test")
        print(f"转换完成: train {train_saved} 张 (跳过 {train_skipped}), "
              f"test {test_saved} 张 (跳过 {test_skipped})")
        print(f"保存路径: {self.train_save_dir} | {self.test_save_dir}")

    def transform(self, real_source_dirs, name_dir="train"):
        if name_dir == "train":
            save_dir = self.train_save_dir
        elif name_dir == "test":
            save_dir = self.test_save_dir
        else:
            raise ValueError("The function transform's second param must be train or test")

        jobs = [(scene_dir, save_dir, name_dir) for scene_dir in real_source_dirs]
        if self.workers > 1 and len(jobs) > 1:
            with Pool(min(self.workers, len(jobs)), initializer=_init_worker) as pool:
                results = pool.starmap(self.transform_scene, jobs)
        else:
            results = [self.transform_scene(*job) for job in jobs]

        num_saved = sum(r[0] for r in results)
        num_skipped = sum(r[1] for r in results)
        print(f"[{name_dir}] {len(jobs)} 个场景 -> {num_saved} 张, 跳过 {num_skipped} 张")
        return num_saved, num_skipped

    def transform_scene(self, scene_dir, save_dir, name_dir):
        scene_name = os.path.basename(os.path.normpath(scene_dir))  # 获取文件夹的最后一级名
        scene_gt = self.load_json(os.path.join(scene_dir, "scene_gt.json"))
        scene_camera = self.load_json(os.path.join(scene_dir, "scene_camera.json"))
        info_path = os.path.join(scene_dir, "scene_gt_info.json")
        scene_gt_info = self.load_json(info_path) if os.path.exists(info_path) else None

        rgb_dir = os.path.join(scene_dir, "rgb")
        depth_dir = os.path.join(scene_dir, "depth")
        mask_dir = os.path.join(scene_dir, "mask_visib")

        num_saved, num_skipped = 0, 0
        for rgb_name in sorted(os.listdir(rgb_dir)):
            base, ext = os.path.splitext(rgb_name)  # 将文件名拆成基础名和后缀名
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            im_key = str(int(base))
            gts = scene_gt[im_key]
            cam = scene_camera[im_key]
            K = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam.get("depth_scale", self.cam_params.get("depth_scale", 1.0)))

            gt_indices = [j for j, gt in enumerate(gts) if int(gt["obj_id"]) == self.obj_id]
            rgb, depth_raw = None, None
            for gt_idx in gt_indices:
                if scene_gt_info is not None:
                    visib = float(scene_gt_info[im_key][gt_idx].get("visib_fract", 1.0))
                    if visib < self.min_visib_fract:
                        num_skipped += 1
                        continue

                mask_path = os.path.join(mask_dir, f"{base}_{gt_idx:06d}.png")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(f"Failed to load mask: {mask_path}")
                x, y, w, h = cv2.boundingRect(mask)
                if w == 0 or h == 0:
                    num_skipped += 1
                    continue

                if rgb is None:
                    rgb = cv2.imread(os.path.join(rgb_dir, rgb_name), cv2.IMREAD_COLOR)
                    depth_raw = cv2.imread(os.path.join(depth_dir, base + ".png"), cv2.IMREAD_UNCHANGED)
                    if rgb is None or depth_raw is None:
                        raise FileNotFoundError(f"Failed to load rgb/depth for {scene_dir}/{base}")

                # 同一物体在一张图中出现多次时加 gt 序号后缀避免覆盖
                suffix = "" if len(gt_indices) == 1 else f"_{gt_idx:02d}"
                prefix = os.path.join(save_dir, f"{scene_name}_{base}{suffix}")
                pose = self.gt_to_pose(gts[gt_idx])

                cv2.imwrite(prefix + "-color.png", rgb)

                # 65535 是 BlenderProc 的无效深度标记, 存盘时置 0 (缺测)
                depth_valid = depth_raw.astype(np.float64) * (depth_raw < 65535)
                depth_mm = np.round(depth_valid * depth_scale).astype(np.uint16)
                cv2.imwrite(prefix + "-depth.png", depth_mm)

                label = np.where(mask > 0, np.uint8(self.obj_id), np.uint8(0))
                cv2.imwrite(prefix + "-label.png", label)

                if name_dir == "train":
                    np.savetxt(prefix + "-box.txt", np.asarray([x, y, w, h], dtype=np.float64))
                else:
                    # 测试集 box 为 xyxy (闭区间), loader 端 xyxy_to_xywh 会 +1 还原
                    np.savetxt(prefix + "-box_fasterrcnn.txt",
                               np.asarray([x, y, x + w - 1, y + h - 1], dtype=np.float64))

                np.savetxt(prefix + "-pose.txt", pose)

                coor = self.build_coor(depth_raw[y:y + h, x:x + w], mask[y:y + h, x:x + w],
                                       x, y, K, depth_scale, pose)
                with open(prefix + "-coor.pkl", "wb") as f:
                    pickle.dump({"u": y, "l": x, "h": h, "w": w, "coor": coor}, f, protocol=2)

                num_saved += 1

        print(f"[{name_dir}] scene {scene_name}: 保存 {num_saved} 张, 跳过 {num_skipped} 张")
        return num_saved, num_skipped

    @staticmethod
    def build_coor(depth_crop_raw, mask_crop, x, y, K, depth_scale, pose):
        """裁剪区域内逐像素的物体系坐标 (h, w, 3), 单位 m, 无效像素为 0"""
        h, w = depth_crop_raw.shape
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        z = depth_crop_raw.astype(np.float64) * depth_scale / 1000.0  # -> m
        us = np.arange(x, x + w, dtype=np.float64)[None, :]
        vs = np.arange(y, y + h, dtype=np.float64)[:, None]
        px = (us - cx) * z / fx
        py = (vs - cy) * z / fy
        points_cam = np.stack([px, py, z], axis=2)

        R, t = pose[:, :3], pose[:, 3]
        coor = (points_cam - t) @ R  # 等价于逐点 R^T (p - t)

        # 65535 是 BlenderProc 深度图的无效标记 (光线未命中), 常出现在掩码边缘
        valid = (mask_crop > 0) & (depth_crop_raw > 0) & (depth_crop_raw < 65535)
        coor[~valid] = 0.0
        return coor.astype(np.float32)

    @staticmethod
    def gt_to_pose(gt):
        """scene_gt 条目 -> 3x4 [R|t], t 由 mm 转为 m"""
        pose = np.zeros((3, 4), dtype=np.float64)
        pose[:, :3] = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        pose[:, 3] = np.asarray(gt["cam_t_m2c"], dtype=np.float64) / 1000.0
        return pose

    @staticmethod
    def load_json(path):
        with open(path, "r") as f:
            return json.load(f)

    @staticmethod
    def get_camera_params(source_dir):
        camera_param_path = os.path.join(source_dir, "camera.json")
        if not os.path.exists(camera_param_path):
            return {}
        with open(camera_param_path, "r") as f:
            return json.load(f)

    @staticmethod
    def get_crop(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask:{mask_path}")
        min_x, min_y, w, h = cv2.boundingRect(mask)
        return {"min_x": min_x, "min_y": min_y, "w": w, "h": h}

    @staticmethod
    def get_pose(pose_path, base_name):
        index = int(base_name)
        with open(pose_path, "r") as f:
            gt = json.load(f)

        pose = np.eye(4, dtype=np.float32)
        gt_raw = gt[str(index)][0]
        pose[:3, :3] = np.asarray(gt_raw["cam_R_m2c"], dtype=np.float32).reshape(3, 3)
        pose[:3, 3] = np.asarray(gt_raw["cam_t_m2c"], dtype=np.float32) / 1000.0
        return pose

    @staticmethod
    def get_real_source_dir(source_dir, source_namedir):
        return [os.path.join(source_dir, name) for name in source_namedir]


if __name__ == "__main__":
    import yaml

    parser = argparse.ArgumentParser(description="BOP train_pbr -> lm_full 格式转换")
    parser.add_argument("--cfg", default="configs/tools.yaml")
    parser.add_argument("--save-dir", default="datasets")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        configs = yaml.safe_load(f)

    transformer = TransformReal(configs["real"], save_dir=args.save_dir)
    transformer.transform_dataset()
