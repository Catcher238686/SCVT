"""
S-CVT Attention Fusion 数据加载器

适配原始CVT的逐层注意力融合模型
支持：
- 多视角无人机图像
- 卫星图像
- 相机内外参
- 建筑物掩码和标签
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image

import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torch.nn.functional as F

# 从dataloader_utils导入工具函数
from src.data.dataloader_utils import create_dataloaders


class SCVTAttentionFusionDataset(Dataset):
    """
    S-CVT Attention Fusion 联合数据集

    将无人机和卫星数据对齐，适配逐层注意力融合模型
    """

    def __init__(
        self,
        drone_data_root: str,
        satellite_data_root: str,
        scene_ids: Optional[List[str]] = None,
        # 无人机参数
        num_sample_images: int = 20,
        drone_image_size: Tuple[int, int] = (512, 512),
        random_sample: bool = True,
        # 卫星参数
        satellite_image_size: Tuple[int, int] = (512, 512),
        # 数据增强
        augment: bool = False,
        normalize: bool = True,
        # 数据增强配置
        augmentation_config: Optional[Dict] = None,
    ):
        """
        Args:
            drone_data_root: 无人机数据根目录 (/data/wangcheng/dataset/university-test/D)
            satellite_data_root: 卫星数据根目录 (/data/wangcheng/dataset/university-test/S)
            scene_ids: 场景ID列表，None则自动加载所有公共场景
            num_sample_images: 每个场景采样的无人机图像数量
            drone_image_size: 无人机图像尺寸 (H, W)
            random_sample: 是否随机采样无人机图像
            satellite_image_size: 卫星图像尺寸 (H, W)
            augment: 是否启用数据增强
            normalize: 是否使用ImageNet标准化
            augmentation_config: 数据增强配置字典，包含各种增强参数
        """
        self.drone_data_root = Path(drone_data_root)
        self.satellite_data_root = Path(satellite_data_root)
        self.num_sample_images = num_sample_images
        self.drone_image_size = drone_image_size
        self.satellite_image_size = satellite_image_size
        self.random_sample = random_sample
        self.augment = augment
        self.normalize = normalize
        self.augmentation_config = augmentation_config or {}

        # 图像预处理
        drone_transform_list = []
        sat_transform_list = []

        # 数据增强
        if augment and self.augmentation_config.get('enabled', True):
            aug_transforms = self._build_augmentation_transforms()
            drone_transform_list.extend(aug_transforms)
            sat_transform_list.extend(aug_transforms)

        # 基础变换
        drone_transform_list.extend([
            T.Resize(drone_image_size),
            T.ToTensor()
        ])
        sat_transform_list.extend([
            T.Resize(satellite_image_size),
            T.ToTensor()
        ])

        # 标准化
        if normalize:
            normalize_transform = T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            drone_transform_list.append(normalize_transform)
            sat_transform_list.append(normalize_transform)

        self.drone_transform = T.Compose(drone_transform_list)
        self.sat_transform = T.Compose(sat_transform_list)

        # 加载场景对
        self.scene_pairs = self._load_scene_pairs(scene_ids)

        print(f"\nSCVTAttentionFusionDataset initialized:")
        print(f"  - Total scene pairs: {len(self.scene_pairs)}")
        print(f"  - Drone images per scene: {num_sample_images}")
        print(f"  - Drone image size: {drone_image_size}")
        print(f"  - Satellite image size: {satellite_image_size}")
        print(f"  - Data augmentation: {augment}")

    def _build_augmentation_transforms(self) -> List:
        """
        根据配置文件构建数据增强变换列表

        Returns:
            增强变换列表
        """
        aug_transforms = []

        # 水平翻转
        h_flip_cfg = self.augmentation_config.get('horizontal_flip', {})
        if h_flip_cfg.get('enabled', True):
            prob = h_flip_cfg.get('probability', 0.5)
            aug_transforms.append(T.RandomHorizontalFlip(p=prob))

        # 竖直翻转
        v_flip_cfg = self.augmentation_config.get('vertical_flip', {})
        if v_flip_cfg.get('enabled', True):
            prob = v_flip_cfg.get('probability', 0.5)
            aug_transforms.append(T.RandomVerticalFlip(p=prob))

        # 旋转
        rotation_cfg = self.augmentation_config.get('rotation', {})
        if rotation_cfg.get('enabled', True):
            prob = rotation_cfg.get('probability', 0.5)
            degrees = rotation_cfg.get('degrees', [-30, 30])
            aug_transforms.append(
                T.RandomApply(
                    [T.RandomRotation(degrees=degrees)],
                    p=prob
                )
            )

        # 缩放
        scaling_cfg = self.augmentation_config.get('scaling', {})
        if scaling_cfg.get('enabled', True):
            prob = scaling_cfg.get('probability', 0.5)
            scale_range = scaling_cfg.get('scale_range', [0.8, 1.2])
            aug_transforms.append(
                T.RandomApply(
                    [T.RandomResizedCrop(
                        size=self.drone_image_size,
                        scale=scale_range,
                        ratio=(0.9, 1.1)
                    )],
                    p=prob
                )
            )

        # 颜色抖动
        cj_cfg = self.augmentation_config.get('color_jitter', {})
        if cj_cfg.get('enabled', True):
            brightness = cj_cfg.get('brightness', 0.2)
            contrast = cj_cfg.get('contrast', 0.2)
            saturation = cj_cfg.get('saturation', 0.2)
            hue = cj_cfg.get('hue', 0.1)
            aug_transforms.append(
                T.ColorJitter(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    hue=hue
                )
            )

        # 高斯模糊
        gb_cfg = self.augmentation_config.get('gaussian_blur', {})
        if gb_cfg.get('enabled', True):
            prob = gb_cfg.get('probability', 0.2)
            kernel_size = gb_cfg.get('kernel_size', 3)
            aug_transforms.append(
                T.RandomApply(
                    [T.GaussianBlur(kernel_size=kernel_size)],
                    p=prob
                )
            )

        return aug_transforms

    def _load_scene_pairs(self, scene_ids: Optional[List[str]]) -> List[Dict]:
        """加载所有匹配的场景对"""
        scene_pairs = []

        # 获取所有可用的场景ID（从无人机目录中获取）
        if scene_ids is None:
            # 从D文件夹中的子目录获取场景ID
            drone_scenes = set([d.name for d in self.drone_data_root.iterdir() if d.is_dir()])
            # 从S文件夹中查找对应的卫星图像（S文件夹下是平的，文件名为 {scene_id}.jpg 和 {scene_id}.json）
            sat_files = set()
            for f in self.satellite_data_root.iterdir():
                if f.is_file() and f.suffix == '.jpg':
                    sat_files.add(f.stem)  # 获取不带扩展名的文件名

            common_scenes = sorted(list(drone_scenes & sat_files))
        else:
            common_scenes = scene_ids

        print(f"Found {len(common_scenes)} potential scenes: {common_scenes[:10]}")

        for scene_id in common_scenes:
            drone_dir = self.drone_data_root / scene_id

            # 检查无人机相机参数
            drone_camera_params_path = drone_dir / 'colmap_result' / 'camera_params.json'

            if not drone_camera_params_path.exists():
                print(f"Warning: {scene_id} 无人机无 camera_params.json，跳过")
                continue

            # 加载无人机相机参数
            try:
                with open(drone_camera_params_path, 'r') as f:
                    drone_camera_params_data = json.load(f)
            except Exception as e:
                print(f"Warning: {scene_id} 无法加载相机参数：{e}，跳过")
                continue

            # 检查卫星图像
            sat_image_path = self.satellite_data_root / f"{scene_id}.jpg"
            if not sat_image_path.exists():
                print(f"Warning: {scene_id} 无卫星图像 {sat_image_path}，跳过")
                continue

            # 检查卫星标注（JSON格式）
            sat_annotation_path = self.satellite_data_root / f"{scene_id}.json"
            if not sat_annotation_path.exists():
                print(f"Warning: {scene_id} 无卫星标注文件，跳过")
                continue

            # 加载卫星标注
            try:
                with open(sat_annotation_path, 'r') as f:
                    sat_annotation = json.load(f)
            except Exception as e:
                print(f"Warning: {scene_id} 无法加载卫星标注：{e}，跳过")
                continue

            pair = {
                'scene_id': scene_id,
                'drone_dir': drone_dir,
                'sat_image_path': sat_image_path,
                'sat_annotation': sat_annotation,
                'drone_camera_params': drone_camera_params_data,
            }
            scene_pairs.append(pair)

        if len(scene_pairs) == 0:
            raise ValueError(f"No valid scene pairs found in {self.drone_data_root} and {self.satellite_data_root}")

        print(f"Found {len(scene_pairs)} valid scene pairs")

        return scene_pairs

    def __len__(self) -> int:
        return len(self.scene_pairs)

    def __getitem__(self, idx: int) -> Dict:
        """
        返回一个场景的完整数据

        Returns:
            {
                'scene_id': str,
                'drone_images': Tensor (N, 3, H, W),
                'intrinsics': Tensor (N, 3, 3),
                'extrinsics': Tensor (N, 4, 4),
                'satellite_image': Tensor (3, H, W),
                'masks': List[Tensor],
                'labels': Tensor,
                'segmentation_mask': Tensor (H, W),
                'image_names': List[str],
                'metadata': Dict
            }
        """
        pair = self.scene_pairs[idx]
        scene_id = pair['scene_id']
        drone_dir = pair['drone_dir']
        camera_params = pair['drone_camera_params']
        sat_image_path = pair['sat_image_path']
        sat_annotation = pair['sat_annotation']

        # 1. 加载无人机图像和相机参数
        drone_images, intrinsics, extrinsics, image_names = self._load_drone_data(
            drone_dir, camera_params
        )

        # 2. 加载卫星图像
        satellite_image = self._load_satellite_image(sat_image_path)

        # 3. 加载建筑物掩码
        masks, labels, instance_ids = self._load_masks(sat_annotation)

        # 4. 生成分割标注
        segmentation_mask = self._generate_segmentation_mask(masks, satellite_image.shape[1:])
        
        # 5. 生成实例分割掩码
        instance_mask = self._generate_instance_mask(masks, instance_ids, satellite_image.shape[1:])

        return {
            'scene_id': scene_id,
            'drone_images': drone_images,
            'intrinsics': intrinsics,
            'extrinsics': extrinsics,
            'satellite_image': satellite_image,
            'masks': masks,
            'labels': labels,
            'instance_ids': instance_ids,
            'segmentation_mask': segmentation_mask,
            'instance_mask': instance_mask,
            'image_names': image_names,
            'metadata': {
                'drone_dir': str(drone_dir),
                'sat_image_path': str(sat_image_path),
                'num_buildings': len(masks),
            }
        }

    def _load_drone_data(self, drone_dir: Path, camera_params: Dict) -> Tuple:
        """加载无人机图像和相机参数"""
        all_image_names = camera_params['image_names']
        total_images = len(all_image_names)

        # 采样图像索引
        if self.random_sample and total_images > self.num_sample_images:
            sample_indices = np.random.choice(
                total_images,
                size=self.num_sample_images,
                replace=False
            )
        else:
            sample_indices = np.arange(min(self.num_sample_images, total_images))

        sample_indices = sorted(sample_indices)

        # 加载图像
        images_list = []
        intrinsics_list = []
        extrinsics_list = []
        selected_image_names = []

        for idx in sample_indices:
            image_name = all_image_names[idx]
            # 尝试多种可能的图像路径
            image_path = None
            for suffix in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                candidate = drone_dir / f"{image_name.replace('.jpg', '').replace('.jpeg', '').replace('.png', '')}{suffix}"
                if candidate.exists():
                    image_path = candidate
                    break

            # 如果还是找不到，尝试直接使用 image_name
            if image_path is None:
                image_path = drone_dir / image_name

            # 加载图像
            if not image_path.exists():
                print(f"Warning: Image {image_path} not found, skipping")
                continue

            try:
                image = Image.open(image_path).convert('RGB')
                image = self.drone_transform(image)
                images_list.append(image)

                # 加载相机内参和外参
                intrinsic = np.array(camera_params['intrinsics'][idx], dtype=np.float32)
                extrinsic = np.array(camera_params['extrinsics'][idx], dtype=np.float32)

                intrinsics_list.append(torch.from_numpy(intrinsic))
                extrinsics_list.append(torch.from_numpy(extrinsic))
                selected_image_names.append(image_name)
            except Exception as e:
                print(f"Warning: Error loading image {image_path}: {e}")
                continue

        if len(images_list) == 0:
            print(f"Warning: No images loaded from {drone_dir}")
            # 返回一个空的有效张量以避免崩溃
            return (
                torch.zeros(1, 3, *self.drone_image_size),
                torch.eye(3).unsqueeze(0),
                torch.eye(4).unsqueeze(0),
                ["dummy"]
            )

        # 堆叠张量
        drone_images = torch.stack(images_list)  # (N, 3, H, W)
        intrinsics = torch.stack(intrinsics_list)  # (N, 3, 3)
        extrinsics = torch.stack(extrinsics_list)  # (N, 4, 4)

        return drone_images, intrinsics, extrinsics, selected_image_names

    def _load_satellite_image(self, image_path: Path) -> torch.Tensor:
        """加载卫星图像"""
        image = Image.open(image_path).convert('RGB')
        image = self.sat_transform(image)
        return image

    def _load_masks(self, sat_annotation: Dict) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """从卫星标注加载建筑物掩码（实例分割格式）

        标注格式为LabelImg JSON，包含shapes列表，每个shape为一个多边形建筑物

        Returns:
            masks: List[torch.Tensor] - 每个建筑物的二值掩码
            labels: torch.Tensor - 每个建筑物的类别标签（都为1：建筑物）
            instance_ids: torch.Tensor - 每个建筑物的实例ID（从group_id或索引）
        """
        masks = []
        labels = []
        instance_ids_list = []

        # 获取标注中的shape列表（多边形标注）
        shapes = sat_annotation.get('shapes', [])

        for i, shape in enumerate(shapes):
            # 初始化掩码
            mask = torch.zeros(self.satellite_image_size, dtype=torch.float32)

            if shape.get('shape_type') == 'polygon' and 'points' in shape:
                # 从多边形点坐标生成掩码
                points = shape['points']

                if len(points) >= 3:  # 有效多边形至少需要3个点
                    # 转换点坐标为numpy数组，用于OpenCV填充
                    polygon = np.array(points, dtype=np.int32)

                    # 使用OpenCV填充多边形为掩码
                    mask_np = np.zeros(self.satellite_image_size, dtype=np.uint8)
                    cv2.fillPoly(mask_np, [polygon], 1)
                    mask = torch.from_numpy(mask_np.astype(np.float32))

            # 获取实例ID（优先使用group_id，否则使用索引）
            instance_id = shape.get('group_id')
            if instance_id is None:
                instance_id = i + 1  # 如果group_id缺失，使用索引+1

            masks.append(mask)
            labels.append(1)  # 建筑物类别标签
            instance_ids_list.append(instance_id)

        # 如果没有标注，创建一个空的掩码列表
        if len(masks) == 0:
            mask = torch.zeros(self.satellite_image_size, dtype=torch.float32)
            masks.append(mask)
            labels.append(0)
            instance_ids_list.append(0)

        # 确保所有instance_ids都是整数，处理None值
        instance_ids_list = [int(iid) if iid is not None else (i + 1) for i, iid in enumerate(instance_ids_list)]

        labels = torch.tensor(labels, dtype=torch.long)
        instance_ids = torch.tensor(instance_ids_list, dtype=torch.long)

        return masks, labels, instance_ids

    def _generate_segmentation_mask(
        self,
        masks: List[torch.Tensor],
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """生成二分类分割掩码（0: 背景, 1: 建筑物）

        注意：这里的target_size应该与模型输出的BEV特征图大小一致
        对于512x512输入，BEV特征图通常是256x256或128x128
        """
        segmentation_mask = torch.zeros(target_size, dtype=torch.float32)

        for mask in masks:
            # 如果mask大小与target_size不匹配，进行插值调整
            if mask.shape != target_size:
                mask_resized = F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0),  # (1, 1, H, W)
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)  # (H, W)
            else:
                mask_resized = mask

            # 使用OR操作组合所有建筑物掩码
            segmentation_mask = torch.max(segmentation_mask, mask_resized)

        return segmentation_mask
    
    def _generate_instance_mask(
        self,
        masks: List[torch.Tensor],
        instance_ids: torch.Tensor,
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """生成实例分割掩码，每个实例有唯一ID

        Args:
            masks: 实例掩码列表
            instance_ids: 实例ID列表
            target_size: 目标大小（应与BEV特征图大小一致）

        Returns:
            实例分割掩码，背景为0，每个实例有唯一ID
        """
        instance_mask = torch.zeros(target_size, dtype=torch.long)

        for mask, instance_id in zip(masks, instance_ids):
            # 如果mask大小与target_size不匹配，进行插值调整
            if mask.shape != target_size:
                mask_resized = F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0),  # (1, 1, H, W)
                    size=target_size,
                    mode='nearest'  # 实例掩码使用nearest插值保持整数值
                ).squeeze(0).squeeze(0)  # (H, W)
            else:
                mask_resized = mask

            # 将每个实例掩码转换为对应ID
            instance_mask[mask_resized > 0.5] = instance_id

        return instance_mask


def custom_collate_fn(batch):
    """
    自定义 collate 函数，处理不同大小的掩码和分割标注
    """
    collated_batch = {
        'scene_id': [],
        'drone_images': [],
        'intrinsics': [],
        'extrinsics': [],
        'satellite_image': [],
        'masks': [],
        'labels': [],
        'instance_ids': [],
        'segmentation_mask': [],
        'instance_mask': [],
        'image_names': [],
        'metadata': [],
    }

    for sample in batch:
        collated_batch['scene_id'].append(sample['scene_id'])
        collated_batch['drone_images'].append(sample['drone_images'])
        collated_batch['intrinsics'].append(sample['intrinsics'])
        collated_batch['extrinsics'].append(sample['extrinsics'])
        collated_batch['satellite_image'].append(sample['satellite_image'])
        collated_batch['masks'].append(sample['masks'])
        collated_batch['labels'].append(sample['labels'])
        collated_batch['instance_ids'].append(sample['instance_ids'])
        collated_batch['segmentation_mask'].append(sample['segmentation_mask'])
        collated_batch['instance_mask'].append(sample['instance_mask'])
        collated_batch['image_names'].append(sample['image_names'])
        collated_batch['metadata'].append(sample['metadata'])

    # 堆叠固定大小的张量
    collated_batch['drone_images'] = torch.stack(collated_batch['drone_images'])
    collated_batch['intrinsics'] = torch.stack(collated_batch['intrinsics'])
    collated_batch['extrinsics'] = torch.stack(collated_batch['extrinsics'])
    collated_batch['satellite_image'] = torch.stack(collated_batch['satellite_image'])
    collated_batch['segmentation_mask'] = torch.stack(collated_batch['segmentation_mask'])
    collated_batch['instance_mask'] = torch.stack(collated_batch['instance_mask'])

    # masks, labels 和 instance_ids 保持为列表（大小可能不同）

    return collated_batch


# 导出所有公开API
__all__ = [
    'SCVTAttentionFusionDataset',
    'custom_collate_fn',
    'create_dataloaders'
]
