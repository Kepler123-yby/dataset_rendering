import numpy as np
import os
import cv2
import shutil
import pickle
import json

class TransformReal(object):
    def __init__(self, configs, save_dir = "datasets"):
        self.configs = configs
        self.train_save_dir = os.path.join(save_dir, "real_train", self.configs["name"])
        self.test_save_dir = os.path.join(save_dir, "real_test", self.configs["name"])
        os.makedirs(self.train_save_dir, exist_ok=True)
        os.makedirs(self.test_save_dir, exist_ok=True)

        source_dir = self.configs["dir"]
        source_dir_trainpbr = os.path.join(source_dir, "train_pbr")
        source_dir_names = os.listdir(source_dir_trainpbr)

        self.cam_params = self.get_camera_params(source_dir)

        np.random.seed(42)
        source_train_namedir = np.random.choice(
            source_dir_names,
            size = int(len(source_dir_names) * self.configs["split_rate"]),
            replace = False
        )

        source_test_namedir = [dir for dir in source_dir_names if dir not in source_train_namedir]
        
        self.real_source_train_dir = self.get_real_source_dir(source_dir_trainpbr, source_test_namedir)
        self.real_source_test_dir = self.get_real_source_dir(source_dir_trainpbr, source_test_namedir)

    def get_keypoints_2d(self, depth_path, crop):
        depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        visib_points_2to3 = np.zeros((crop["h"], crop["w"], 3), dtype=np.float32)

        # for point in crop["visib_point"]:
        #     depth_raw = depth_img[int(point[0]), int(point[1])]   # 0:y, 1:x
        #     depth = depth_raw * self.cam_params["depth_scale"]
        #     visib_points_2to3[int(point[0] - crop["min_y"]), int(point[1]-crop["min_x"]), :] = [point[0], point[1], depth]
        index = 0
        for y in range(crop["h"]):
            for x in range(crop["w"]):
                depth_raw = depth_img[y + crop["min_y"], x + crop["min_x"]] # 0:y, 1:x
                depth = depth_raw * self.cam_params["depth_scale"] / 1000.
                current_point = crop["visib_point"][index]
                if y + crop["min_y"] == current_point[0] and x + crop["min_x"] == current_point[1]:
                    visib_points_2to3[y, x, :] = [y + crop["min_y"], x + crop["min_x"], depth]
                    if index < crop["visib_point"].shape[0] - 1:    
                        index = index + 1
                else: 
                    visib_points_2to3[y, x, :] = [0, 0, depth]

        return visib_points_2to3
    
    def transform(self, real_source_dirs, name_dir = "train"):
        if name_dir == "train":
            save_dir = self.train_save_dir
        elif name_dir == "test":
            save_dir == self.test_save_dir
        else:
            raise ValueError("The function transform's second param must be train or test")
        
        # 获取源文件
        for real_source_dir in real_source_dirs:
            rgb_dir = os.path.join(real_source_dir, "rgb")
            mask_dir = os.path.join(real_source_dir, "mask_visib")
            depth_dir = os.path.join(real_source_dir, "depth")
            rgb_names = sorted(rgb_dir)
            for name in rgb_names:
                base_name = name.split(".")[0]
                save_names = self.get_names(base_name)
                
                rgb_path = os.path.join(rgb_dir, name)
                mask_path = os.path.join(mask_dir, base_name + "_000000.png")
                depth_path = os.path.join(depth_dir, base_name + ".png")
                pose_path = os.path.join(real_source_dir, "scene_gt.json")

                # box
                crop = self.get_crop(mask_path)
                box_save_path = os.path.join(save_dir, save_names["box_name"])
                with open(box_save_path, "w") as f:
                    f.write(str(crop["min_x"]) + "\n")
                    f.write(str(crop["min_y"]) + "\n")
                    f.write(str(crop["w"]) + "\n")
                    f.write(str(crop["h"]) + "\n")
                
                # color
                color_save_path = os.path.join(save_dir, save_names["color_name"])
                self.copy(rgb_path, color_save_path)

                # depth
                depth_save_path = os.path.join(save_dir, save_names["depth_name"])
                self.copy(depth_path, depth_save_path)

                # label
                label_save_path = os.path.join(save_dir, save_names["label_name"])
                self.copy(mask_path, label_save_path)

                # pose
                pose_raw = self.get_pose(pose_path, base_name)
                pose = pose_raw[:3, :]
                pose_save_path = os.path.join(save_dir, save_names["pose_name"])
                with open(pose_save_path, "r") as f:
                    for i in range(pose.shape[0]):
                        for j in range(pose.shape[1]):
                            f.write(str(pose[i, j]))
                            if j == pose.shape[1] - 1:
                                continue
                            else:
                                f.write(" ")
                        f.write("\n")
                
                # coor
                points_2dt3 = self.get_keypoints_2d(depth_path=depth_save_path, crop=crop)
                pose_inv = np.linalg.inv(pose_raw)


    def get_2d_link_3d(self, points_2dt3, pose_inv):
        coor = np.copy(points_2dt3)
        h, w = coor.shape[:2]
        for i in range(h):
            for j in range(w):
                point = np.asarray([coor[i,j][1], coor[i,j][0], coor[i,j][2]], dtype=np.float32)
                point[0] = (point[0] - self.cam_params["cx"]) * point[2] / self.cam_params["fx"]
                point[1] = (point[1] - self.cam_params["cy"]) * point[2] / self.cam_params["fy"]

                point_4d = np.vstack([point.reshape(3,1), np.array([[1]])])
                point_obj = np.dot(pose_inv[:3, :], point_4d)
                coor[i, j] = point_obj.flatten()
        return coor


    @staticmethod
    def copy(source_path, save_path):
        if os.path.exists(os.path.dirname(source_path)) and os.path.exists(os.path.dirname(save_path)):
            shutil(source_path, save_path)
        elif os.path.exists(os.path.dirname(source_path)) and not os.path.exists(os.path.dirname(save_path)):
            raise FileExistsError(f"Not exsit path:{save_path}")
        elif not os.path.exists(os.path.dirname(source_path)) and os.path.exists(os.path.dirname(save_path)):
            raise FileExistsError(f"Not exsit path:{source_path}")
        else:
            raise FileExistsError(f"Not exsit all paths")

    @staticmethod
    def get_camera_params(source_dir):
        camera_param_path = os.path.join(source_dir, "camera.json")

        with open(camera_param_path, "r") as f:
            camera_param = json.load(f)

        return camera_param
    

    @staticmethod
    def get_crop(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask:{mask_path}")
        min_x, min_y, w, h = cv2.boundingRect(mask)
        visib_point_list = []
        for y in range(min_y, min_y + h):
            for x in range(min_x, min_x + w):
                if mask[y, x] > 0:
                    visib_point_list.append([y, x])
        crop = {
            "min_x" : min_x,
            "min_y" : min_y,
            "w" : w,
            "h" : h,
            "visib_point" : np.asarray(visib_point_list, dtype=np.float32)
        }

        return crop
    

    @staticmethod
    def get_pose(pose_path, base_name):
        index = int(base_name)
        with open(pose_path, "r") as f:
            gt = json.load(f)
        
        pose = np.eye(4, dtype=np.float32)
        gt_raw = gt[str(index)][0]
        pose[:3, :3] = np.asarray(gt_raw["cam_R_m2c"], dtype=np.float32).reshape(3,3)
        pose[:3, 3] = np.asarray(gt_raw["cam_t_m2c"], dtype=np.float32) / 1000.0

        return pose



    @staticmethod
    def get_names(before_name):

        color_name = before_name + "-color.png"
        box_name = before_name + "-box.txt"
        coor_name = before_name + "-coor.pkl"
        depth_name = before_name + "-depth.png"
        label_name = before_name + "-label.png"

        name_dict = {
            "color_name" : color_name,
            "box_name" : box_name,
            "coor_name" : coor_name,
            "depth_name" : depth_name,
            "label_name" : label_name
        }

        return name_dict
    
    @staticmethod
    def get_real_source_dir(source_dir, source_namedir):
        real_source_dir = []
        for name in source_namedir:
            real_source_dir.append(os.path.join(source_dir, name))
        
        return real_source_dir
        
