import sys
import pickle
import json
import random
import operator
import numpy as np
import torch
import os

from functools import reduce
from pathlib import Path
from copy import deepcopy

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
except:
    print("nuScenes devkit not found!")

from det3d.datasets.custom import PointCloudDataset
from det3d.datasets.nuscenes.nusc_common import (
    general_to_detection,
    cls_attr_dist,
    _second_det_to_nusc_box,
    _lidar_nusc_box_to_global,
    eval_main
)
from det3d.datasets.registry import DATASETS


@DATASETS.register_module
class NuScenesDataset(PointCloudDataset):
    NumPointFeatures = 5  # x, y, z, intensity, ring_index

    def __init__(
        self,
        info_path,
        root_path,
        nsweeps=0, # here set to zero to catch unset nsweep
        cfg=None,
        pipeline=None,
        class_names=None,
        test_mode=False,
        version="v1.0-trainval",
        load_interval=1,
        **kwargs,
    ):
        self.load_interval = load_interval 
        super(NuScenesDataset, self).__init__(
            root_path, info_path, pipeline, test_mode=test_mode, class_names=class_names
        )

        self.nsweeps = nsweeps
        assert self.nsweeps > 0, "At least input one sweep please!"
        print(self.nsweeps)
        self.pointcloud_alignment = kwargs.get('pointcloud_alignment')
        print(f"Pointcloud Alignment: {self.pointcloud_alignment}")

        self._info_path = info_path
        self._class_names = class_names

        if not hasattr(self, "_nusc_infos"):
            self.load_infos(self._info_path)

        self._num_point_features = NuScenesDataset.NumPointFeatures
        self._name_mapping = general_to_detection

        self.virtual = kwargs.get('virtual', False)
        if self.virtual:
            self._num_point_features = 16 

        self.version = version
        self.eval_version = "detection_cvpr_2019"
        # === 新增代码 ===
        # 建立 token 到 index 的映射，方便通过 token 瞬间找到对应帧在 list 中的位置
        if hasattr(self, '_nusc_infos'):
            self.token2idx = {info['token']: i for i, info in enumerate(self._nusc_infos)}

    def reset(self):
        self.logger.info(f"re-sample {self.frac} frames from full set")
        random.shuffle(self._nusc_infos_all)
        self._nusc_infos = self._nusc_infos_all[: self.frac]

    def load_infos(self, info_path):

        with open(self._info_path, "rb") as f:
            _nusc_infos_all = pickle.load(f)

        _nusc_infos_all = _nusc_infos_all[::self.load_interval]

        if not self.test_mode:  # if training
            self.frac = int(len(_nusc_infos_all) * 0.25)

            _cls_infos = {name: [] for name in self._class_names}
            for info in _nusc_infos_all:
                for name in set(info["gt_names"]):
                    if name in self._class_names:
                        _cls_infos[name].append(info)

            duplicated_samples = sum([len(v) for _, v in _cls_infos.items()])
            _cls_dist = {k: len(v) / max(duplicated_samples, 1) for k, v in _cls_infos.items()}

            self._nusc_infos = []

            frac = 1.0 / len(self._class_names)
            ratios = [frac / v for v in _cls_dist.values()]

            for cls_infos, ratio in zip(list(_cls_infos.values()), ratios):
                self._nusc_infos += np.random.choice(
                    cls_infos, int(len(cls_infos) * ratio)
                ).tolist()

            _cls_infos = {name: [] for name in self._class_names}
            for info in self._nusc_infos:
                for name in set(info["gt_names"]):
                    if name in self._class_names:
                        _cls_infos[name].append(info)

            _cls_dist = {
                k: len(v) / len(self._nusc_infos) for k, v in _cls_infos.items()
            }
        else:
            if isinstance(_nusc_infos_all, dict):
                self._nusc_infos = []
                for v in _nusc_infos_all.values():
                    self._nusc_infos.extend(v)
            else:
                self._nusc_infos = _nusc_infos_all

    def __len__(self):

        if not hasattr(self, "_nusc_infos"):
            self.load_infos(self._info_path)

        return len(self._nusc_infos)

    @property
    def ground_truth_annotations(self):
        if "gt_boxes" not in self._nusc_infos[0]:
            return None
        cls_range_map = config_factory(self.eval_version).serialize()['class_range']
        gt_annos = []
        for info in self._nusc_infos:
            gt_names = np.array(info["gt_names"])
            gt_boxes = info["gt_boxes"]
            mask = np.array([n != "ignore" for n in gt_names], dtype=np.bool_)
            gt_names = gt_names[mask]
            gt_boxes = gt_boxes[mask]
            # det_range = np.array([cls_range_map[n] for n in gt_names_mapped])
            det_range = np.array([cls_range_map[n] for n in gt_names])
            det_range = det_range[..., np.newaxis] @ np.array([[-1, -1, 1, 1]])
            mask = (gt_boxes[:, :2] >= det_range[:, :2]).all(1)
            mask &= (gt_boxes[:, :2] <= det_range[:, 2:]).all(1)
            N = int(np.sum(mask))
            gt_annos.append(
                {
                    "bbox": np.tile(np.array([[0, 0, 50, 50]]), [N, 1]),
                    "alpha": np.full(N, -10),
                    "occluded": np.zeros(N),
                    "truncated": np.zeros(N),
                    "name": gt_names[mask],
                    "location": gt_boxes[mask][:, :3],
                    "dimensions": gt_boxes[mask][:, 3:6],
                    "rotation_y": gt_boxes[mask][:, 6],
                    "token": info["token"],
                }
            )
        return gt_annos
    
    

    def get_sensor_data(self, idx):
        # 1. 获取当前帧 info
        info = self._nusc_infos[idx]

        # ----------------------------------------------------------
        # 内部函数：构建 res 字典（包含你的新增需求：metadata注入时序）
        # ----------------------------------------------------------
        def build_res_dict(info_item, frame_idx_val):
            res = {
                "lidar": {
                    "type": "lidar",
                    "points": None,
                    "nsweeps": self.nsweeps,
                    "annotations": None,
                },
                "metadata": {
                    "image_prefix": self._root_path,
                    "num_point_features": self._num_point_features,
                    
                    # === 注入时序信息 ===
                    "token": info_item["token"],
                    "prev": info_item.get("prev", ""),
                    "next": info_item.get("next", ""),
                    "frame_idx": info_item.get("frame_idx"),
                    # ===================
                },
                "ref_from_car": info_item['ref_from_car'],
                "car_from_global": info_item['car_from_global'],
                'lidar_path': os.path.join(self._root_path, info_item['lidar_path']),
                "calib": None,
                "cam": {},
                "mode": "val" if self.test_mode else "train",
                "virtual": self.virtual 
            }
            return res
    

        # ----------------------------------------------------------
        # 2. 处理当前帧
        # ----------------------------------------------------------
        res_curr = build_res_dict(info, idx)
        data_curr, _ = self.pipeline(res_curr, info)
        data_curr['ref_from_car'] = res_curr['ref_from_car']
        data_curr['car_from_global'] = res_curr['car_from_global']

        # ----------------------------------------------------------
        # 3. 处理前一帧 (使用 token2idx 查找)
        # ----------------------------------------------------------
        prev_token = info.get("prev", "") # 获取当前帧记录的前一帧 token
        
        # 去字典里查
        if prev_token in self.token2idx:
            # 找到了前一帧在 list 中的真实位置
            prev_idx = self.token2idx[prev_token]
            prev_info = self._nusc_infos[prev_idx]
            
            res_prev = build_res_dict(prev_info, prev_idx)
            data_prev, _ = self.pipeline(res_prev, prev_info)
            data_prev['ref_from_car'] = res_prev['ref_from_car']
            data_prev['car_from_global'] = res_prev['car_from_global']
        else:
            # === 边界情况：当前帧是场景的第一帧 (First frame of a scene) ===
            # 此时 prev_token 通常为空字符串 ""，或者在 token2idx 里找不到
            # 做法：复制当前帧作为前一帧 (Padding)，保持 batch 维度一致
            
            # 重新构建一份当前帧的数据作为 prev (避免引用同一块内存)
            res_prev = build_res_dict(info, idx)
            # 在 metadata 里可以标记一下这是虚拟的前一帧（可选）
            # res_prev['metadata']['is_padded_prev'] = True 
            data_prev, _ = self.pipeline(res_prev, info)
            data_prev['ref_from_car'] = res_prev['ref_from_car']
            data_prev['car_from_global'] = res_prev['car_from_global']
        
        # ----------------------------------------------------------
        # 4. 执行点云对齐 (Point Cloud Alignment)
        # ----------------------------------------------------------
        # 只有当 prev 真的存在（不是 padding 的当前帧）时才需要计算
        # 如果是 padding (复制的当前帧)，矩阵相同，计算结果也是不变，所以为了代码简单可以直接运行
        #################添加坐标系转换函数#######################
        def align_point_cloud(data_target, data_source):
            """
            将 data_source (上一帧) 的点云对齐到 data_target (当前帧) 的坐标系
            【正确版本】：
            - Dataset 内只使用 numpy
            - 禁止 torch / device / .to()
            """

            # ----------------------------
            # 0. 强制检查：Dataset 里只允许 numpy
            # ----------------------------
            assert isinstance(data_source['points'], np.ndarray), \
                "Dataset 中 points 必须是 numpy.ndarray"

            assert isinstance(data_target['ref_from_car'], np.ndarray)
            assert isinstance(data_target['car_from_global'], np.ndarray)
            assert isinstance(data_source['ref_from_car'], np.ndarray)
            assert isinstance(data_source['car_from_global'], np.ndarray)

            # ----------------------------
            # 1. 取矩阵（numpy）
            # ----------------------------
            curr_r2c = data_target['ref_from_car']
            curr_c2g = data_target['car_from_global']
            prev_r2c = data_source['ref_from_car']
            prev_c2g = data_source['car_from_global']

            # T = Ego2LiDAR @ Global2Ego
            trans_curr = curr_r2c @ curr_c2g
            trans_prev = prev_r2c @ prev_c2g

            # Prev → Curr
            target_from_source = trans_curr @ np.linalg.inv(trans_prev)

            # ----------------------------
            # 2. 点云对齐（numpy）
            # ----------------------------
            points = data_source['points']        # (N, C)
            xyz = points[:, :3]

            ones = np.ones((xyz.shape[0], 1), dtype=xyz.dtype)
            xyz_hom = np.hstack([xyz, ones])      # (N, 4)

            xyz_new = (xyz_hom @ target_from_source.T)[:, :3]

            # 写回
            data_source['points'][:, :3] = xyz_new

            return data_source

        
        # # 确保数据在同一设备上 (CPU Tensor) 且类型一致
        # # 如果前面没有转 Tensor，这里要先转
        # if not isinstance(data_curr['ref_from_car'], torch.Tensor):
        #      data_curr['ref_from_car'] = torch.from_numpy(data_curr['ref_from_car']).float()
        #      data_curr['car_from_global'] = torch.from_numpy(data_curr['car_from_global']).float()
             
        # if not isinstance(data_prev['ref_from_car'], torch.Tensor):
        #      data_prev['ref_from_car'] = torch.from_numpy(data_prev['ref_from_car']).float()
        #      data_prev['car_from_global'] = torch.from_numpy(data_prev['car_from_global']).float()
        
        ##调用点云对齐
        if self.pointcloud_alignment:
            data_prev = align_point_cloud(data_curr, data_prev)

        
        # ----------------------------------------------------------
        # 4. 返回 List[当前, 前一帧]
        # ----------------------------------------------------------
        
        data_curr["prev"] = data_prev
        
        return data_curr

    def __getitem__(self, idx):
        return self.get_sensor_data(idx)

    def evaluation(self, detections, output_dir=None, testset=False):
        version = self.version
        eval_set_map = {
            "v1.0-mini": "mini_val",
            "v1.0-trainval": "val",
            "v1.0-test": "test",
        }

        if not testset:
            dets = []
            gt_annos = self.ground_truth_annotations
            assert gt_annos is not None

            miss = 0
            for gt in gt_annos:
                try:
                    dets.append(detections[gt["token"]])
                except Exception:
                    miss += 1

            assert miss == 0
        else:
            dets = [v for _, v in detections.items()]
            assert len(detections) == 6008

        nusc_annos = {
            "results": {},
            "meta": None,
        }

        nusc = NuScenes(version=version, dataroot=str(self._root_path), verbose=True)

        mapped_class_names = []
        for n in self._class_names:
            if n in self._name_mapping:
                mapped_class_names.append(self._name_mapping[n])
            else:
                mapped_class_names.append(n)

        for det in dets:
            annos = []
            boxes = _second_det_to_nusc_box(det)
            boxes = _lidar_nusc_box_to_global(nusc, boxes, det["metadata"]["token"])
            for i, box in enumerate(boxes):
                name = mapped_class_names[box.label]
                if np.sqrt(box.velocity[0] ** 2 + box.velocity[1] ** 2) > 0.2:
                    if name in [
                        "car",
                        "construction_vehicle",
                        "bus",
                        "truck",
                        "trailer",
                    ]:
                        attr = "vehicle.moving"
                    elif name in ["bicycle", "motorcycle"]:
                        attr = "cycle.with_rider"
                    else:
                        attr = None
                else:
                    if name in ["pedestrian"]:
                        attr = "pedestrian.standing"
                    elif name in ["bus"]:
                        attr = "vehicle.stopped"
                    else:
                        attr = None

                nusc_anno = {
                    "sample_token": det["metadata"]["token"],
                    "translation": box.center.tolist(),
                    "size": box.wlh.tolist(),
                    "rotation": box.orientation.elements.tolist(),
                    "velocity": box.velocity[:2].tolist(),
                    "detection_name": name,
                    "detection_score": box.score,
                    "attribute_name": attr
                    if attr is not None
                    else max(cls_attr_dist[name].items(), key=operator.itemgetter(1))[
                        0
                    ],
                }
                annos.append(nusc_anno)
            nusc_annos["results"].update({det["metadata"]["token"]: annos})

        nusc_annos["meta"] = {
            "use_camera": False,
            "use_lidar": True,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        }

        name = self._info_path.split("/")[-1].split(".")[0]
        res_path = str(Path(output_dir) / Path(name + ".json"))
        with open(res_path, "w") as f:
            json.dump(nusc_annos, f)

        print(f"Finish generate predictions for testset, save to {res_path}")

        if not testset:
            eval_main(
                nusc,
                self.eval_version,
                res_path,
                eval_set_map[self.version],
                output_dir,
            )

            with open(Path(output_dir) / "metrics_summary.json", "r") as f:
                metrics = json.load(f)

            detail = {}
            result = f"Nusc {version} Evaluation\n"
            for name in mapped_class_names:
                detail[name] = {}
                for k, v in metrics["label_aps"][name].items():
                    detail[name][f"dist@{k}"] = v
                threshs = ", ".join(list(metrics["label_aps"][name].keys()))
                scores = list(metrics["label_aps"][name].values())
                mean = sum(scores) / len(scores)
                scores = ", ".join([f"{s * 100:.2f}" for s in scores])
                result += f"{name} Nusc dist AP@{threshs}\n"
                result += scores
                result += f" mean AP: {mean}"
                result += "\n"
            res_nusc = {
                "results": {"nusc": result},
                "detail": {"nusc": detail},
            }
        else:
            res_nusc = None

        if res_nusc is not None:
            res = {
                "results": {"nusc": res_nusc["results"]["nusc"],},
                "detail": {"eval.nusc": res_nusc["detail"]["nusc"],},
            }
        else:
            res = None

        return res, None
