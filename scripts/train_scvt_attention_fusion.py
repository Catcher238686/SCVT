#!/usr/bin/env python3
"""
S-CVT Attention Fusion 训练入口脚本

方案B（卫星主体）：
- 无人机多视角 (384x384) → CVT编码 → BEV特征 (80x80)
- 卫星图像 (512x512) → ResNet编码 → 卫星特征 (512x512)
- BEV特征投影到卫星空间，交叉注意力融合
- 输出：卫星空间的分割掩码 (512x512)
"""

import os
import sys
from pathlib import Path
import logging
import argparse

# 添加项目路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.trainers.scvt_trainer import SCVTTrainer
from src.utils.config import load_config
from src.utils.distributed import init_distributed_mode

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """
    训练入口函数
    """
    parser = argparse.ArgumentParser(
        description='S-CVT Attention Fusion 训练 (方案B - 卫星主体)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：

1. 单GPU训练：
   python scripts/train_scvt_attention_fusion.py --config default.yaml

2. 多GPU分布式训练（4个GPU）：
   torchrun --nproc_per_node=4 --master_port=29520 scripts/train_scvt_attention_fusion.py --config default.yaml

3. 禁用稀疏注意力（减少显存占用）：
   torchrun --nproc_per_node=4 --master_port=29520 scripts/train_scvt_attention_fusion.py --config default.yaml --no-sparse

4. 从检查点恢复训练：
   torchrun --nproc_per_node=4 --master_port=29520 scripts/train_scvt_attention_fusion.py --config default.yaml --resume /path/to/checkpoint.pth
        """
    )

    # 配置参数
    parser.add_argument(
        '--config',
        type=str,
        default='default.yaml',
        help='配置文件路径（相对于configs目录）'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='从检查点恢复训练'
    )

    # 稀疏注意力参数
    parser.add_argument(
        '--use-sparse',
        action='store_true',
        default=True,
        help='使用稀疏多视角注意力（默认启用）'
    )
    parser.add_argument(
        '--no-sparse',
        dest='use_sparse',
        action='store_false',
        help='禁用稀疏注意力'
    )
    parser.add_argument(
        '--sparse-ratio',
        type=float,
        default=0.05,
        help='稀疏比例（0-1），默认0.05'
    )

    # 分布式训练参数（由torchrun自动设置）
    parser.add_argument(
        '--dist-url',
        default='env://',
        help='分布式训练初始化URL'
    )
    parser.add_argument(
        '--world-size',
        default=None,
        type=int,
        help='分布式进程总数'
    )
    parser.add_argument(
        '--rank',
        default=0,
        type=int,
        help='当前进程rank'
    )
    parser.add_argument(
        '--local-rank',
        default=0,
        type=int,
        help='本地GPU rank'
    )

    args = parser.parse_args()

    # 初始化分布式训练
    init_distributed_mode(args)

    # 加载配置
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        logger.error(f"配置文件未找到: {e}")
        logger.error(f"请确保在项目根目录运行此脚本，并且配置文件存在")
        sys.exit(1)
    except Exception as e:
        logger.error(f"加载配置失败: {e}")
        sys.exit(1)

    # 覆盖命令行参数
    config['training']['use_sparse'] = args.use_sparse
    config['training']['sparse_ratio'] = args.sparse_ratio
    config['training']['resume'] = args.resume

    # 只在主进程创建输出目录
    if args.rank == 0 or not args.distributed:
        for dir_path in [config['paths']['checkpoint_dir'], config['paths']['log_dir']]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    if args.rank == 0:
        logger.info("="*80)
        logger.info("S-CVT Attention Fusion 训练 - 方案B（卫星主体）")
        logger.info("="*80)
        logger.info(f"配置文件: {args.config}")
        logger.info(f"使用稀疏注意力: {args.use_sparse}")
        logger.info(f"稀疏比例: {args.sparse_ratio}")
        logger.info(f"批次大小: {config['training']['batch_size']}")
        logger.info(f"训练轮数: {config['training']['num_epochs']}")
        logger.info(f"学习率: {config['training']['learning_rate']}")
        logger.info(f"卫星输出分辨率: {config['data']['satellite_image_size']}")
        logger.info(f"分布式: {args.distributed}")
        if args.distributed:
            logger.info(f"总GPU数: {args.world_size}, 当前rank: {args.rank}")
        logger.info("="*80)

    try:
        # 创建训练器
        trainer = SCVTTrainer(config)

        # 开始训练
        trainer.train()

        if args.rank == 0:
            logger.info("="*80)
            logger.info("训练完成！")
            logger.info(f"最佳模型: {config['paths']['checkpoint_dir']}/best_model.pth")
            logger.info(f"日志文件: {config['paths']['log_dir']}")
            logger.info("="*80)

    except KeyboardInterrupt:
        logger.info("训练被用户中断")
        sys.exit(0)
    except Exception as e:
        logger.error(f"训练出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
