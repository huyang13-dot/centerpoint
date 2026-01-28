from ..registry import DETECTORS
from .single_stage import SingleStageDetector
from det3d.torchie.trainer import load_checkpoint
import torch
import torch.nn as nn
from torch.nn import functional as F 
from copy import deepcopy 
from det3d.models import builder
from .analyze_config import FUSION_MODLE

@DETECTORS.register_module
class VoxelNet(SingleStageDetector):
    def __init__(
        self,
        reader,
        backbone,
        neck,
        bbox_head,
        temporal_fusion=None,
        train_cfg=None,
        test_cfg=None,
        pretrained=None,
    ):
        super(VoxelNet, self).__init__(
            reader, backbone, neck, bbox_head, train_cfg, test_cfg, pretrained
        )
        
        if temporal_fusion is not None and FUSION_MODLE in ['weighted_sum', 'sum']:
            self.temporal_fusion = builder.build_neck(temporal_fusion)
            self.weight_generator = nn.Sequential(
                        nn.Conv2d(
                            512, 
                            512, 
                            kernel_size=3, 
                            padding=1, 
                            groups=512, # 关键：让每个通道独立学习空间权重
                            bias=False
                        ),
                        nn.BatchNorm2d(512), # 归一化有助于训练稳定
                        nn.Sigmoid() # 将权重限制在 (0, 1) 之间
                    )
            
        elif FUSION_MODLE == 'BEVformer':
            self.temporal_fusion = builder.build_neck(temporal_fusion)

        else:    
            self.temporal_fusion = None

    def extract_feat(self, data):
        if 'voxels' not in data:
            output = self.reader(data['points'])    
            voxels, coors, shape = output 

            data = dict(
                features=voxels,
                coors=coors,
                batch_size=len(data['points']),
                input_shape=shape,
                voxels=voxels
            )
            input_features = voxels
        else:
            data = dict(
                features=data['voxels'],
                num_voxels=data["num_points"],
                coors=data["coordinates"],
                batch_size=len(data['points']),
                input_shape=data["shape"][0],
            )
            input_features = self.reader(data["features"], data['num_voxels'])

        x, voxel_feature = self.backbone(
                input_features, data["coors"], data["batch_size"], data["input_shape"]
            )

        if self.with_neck:
            x = self.neck(x)

        return x, voxel_feature

    def forward(self, example, return_loss=True, **kwargs):
        
        pre = example["prev"]
        x, _ = self.extract_feat(example)
        pre["points"] = [p.to(x.device) for p in pre["points"]]
        pre["coordinates"] = pre["coordinates"].to(x.device)
        pre['voxels'] = pre['voxels'].to(x.device)
        pre['num_voxels'] = pre['num_voxels'].to(x.device)
        pre_r2g = pre['ref_from_car'] @ pre['car_from_global']
        cur_r2g = example['ref_from_car'] @ example['car_from_global']
        
        x_previous,_ = self.extract_feat(pre)

        #============== Temporal Fusion ============== by dh
        if self.temporal_fusion is not None:

            if FUSION_MODLE == 'weighted_sum':
                x_temp = self.temporal_fusion(x, x_previous) 
                w = self.weight_generator(x) # 生成权重
                x = x + w * x_temp
            
            elif FUSION_MODLE == 'sum':
                x_temp = self.temporal_fusion(x, x_previous)
                x = x + x_temp
            
            elif FUSION_MODLE == 'BEVformer':

                pc_range = self.train_cfg['point_cloud_range']
                x = self.temporal_fusion(x, x_previous, pre_r2g, cur_r2g, pc_range )
         #============== Temporal Fusion ==============end by dh        
        
        preds, _ = self.bbox_head(x)

        if return_loss:
            return self.bbox_head.loss(example, preds, self.test_cfg)
        else:
            return self.bbox_head.predict(example, preds, self.test_cfg)

    def forward_two_stage(self, example, return_loss=True, **kwargs):
        x, voxel_feature = self.extract_feat(example)
        bev_feature = x 
        preds, final_feat = self.bbox_head(x)

        if return_loss:
            # manual deepcopy ...
            new_preds = []
            for pred in preds:
                new_pred = {} 
                for k, v in pred.items():
                    new_pred[k] = v.detach()
                new_preds.append(new_pred)

            boxes = self.bbox_head.predict(example, new_preds, self.test_cfg)

            return boxes, bev_feature, voxel_feature, final_feat, self.bbox_head.loss(example, preds, self.test_cfg)
        else:
            boxes = self.bbox_head.predict(example, preds, self.test_cfg)
            return boxes, bev_feature, voxel_feature, final_feat, None 