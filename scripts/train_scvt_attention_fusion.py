#!/usr/bin/env python3
"""
S-CVT Attention Fusion 训练入口脚本

重构后的训练脚本，提供清晰的命令行接口和模块化设计
"""

import os
import sys
from pathlib import Path
import logging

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
    import argparse
    
    parser = argparse.ArgumentParser(description='S-CVT Attention Fusion 训练')
    parser.add_argument('--config', type=str, default='default.yaml', 
                        help='配置文件路径，相对于configs目录')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复训练')
    
    # 稀疏注意力参数
    parser.add_argument('--use-sparse', action='store_true', default=True, 
                        help='使用稀疏多视角注意力')
    parser.add_argument('--no-sparse', dest='use_sparse', action='store_false', 
                        help='禁用稀疏注意力')
    parser.add_argument('--sparse-ratio', type=float, default=0.2, 
                        help='稀疏比例，默认0.2（20%）')
    
    # 分布式训练参数
    parser.add_argument('--dist-url', default='env://', 
                        help='分布式训练初始化URL')
    parser.add_argument('--world-size', default=None, type=int, 
                        help='分布式进程数量')
    parser.add_argument('--rank', default=0, type=int, 
                        help='进程组内进程标识符')
    parser.add_argument('--local-rank', default=0, type=int, 
                        help='本地进程rank')
    
    args = parser.parse_args()
    
    # 初始化分布式训练
    init_distributed_mode(args)
    
    # 加载配置
    config = load_config(args.config)
    
    # 覆盖命令行参数（修复：使用字典访问方式）
    config['training']['use_sparse'] = args.use_sparse
    config['training']['sparse_ratio'] = args.sparse_ratio
    config['training']['resume'] = args.resume
    
    # 确保输出目录存在（仅主进程）
    if args.rank == 0 or not args.distributed:
        # 修复：使用字典访问方式
        for dir_path in [config['paths']['checkpoint_dir'], config['paths']['log_dir']]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # 创建训练器
    trainer = SCVTTrainer(config)
    
    # 开始训练
    trainer.train()

if __name__ == '__main__':
    main()