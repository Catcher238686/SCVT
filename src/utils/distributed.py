"""
分布式训练工具模块

提供分布式训练的初始化和辅助功能
"""

import os
import torch
import torch.distributed as dist
import logging

logger = logging.getLogger(__name__)

def init_distributed_mode(args):
    """
    初始化分布式训练模式
    
    Args:
        args: 命令行参数对象，包含rank、world_size等信息
    """
    # 检查环境变量是否设置了分布式训练参数
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    else:
        logger.info('未使用分布式训练模式')
        args.distributed = False
        return
    
    args.distributed = True
    
    # 设置CUDA设备
    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'  # 使用NCCL作为分布式后端
    
    logger.info(f'| 分布式训练初始化 (rank {args.rank}): {args.dist_url}')
    
    # 初始化进程组
    dist.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank
    )
    
    # 等待所有进程初始化完成
    dist.barrier()
    
    # 设置非主进程的打印行为
    setup_for_distributed(args.rank == 0)

def setup_for_distributed(is_master):
    """
    设置分布式训练中的打印行为
    
    Args:
        is_master: 是否为主进程
    """
    import builtins as builtins_module
    builtin_print = builtins_module.print
    
    def print(*args, **kwargs):
        """仅在主进程打印输出"""
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)
    
    builtins_module.print = print

def get_rank():
    """
    获取当前进程的rank
    
    Returns:
        int: 进程rank，非分布式环境返回0
    """
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()

def is_main_process():
    """
    检查是否为主进程
    
    Returns:
        bool: True表示主进程
    """
    return get_rank() == 0

def get_world_size():
    """
    获取分布式世界大小
    
    Returns:
        int: 进程数量，非分布式环境返回1
    """
    if not dist.is_available():
        return 1
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()

def cleanup_distributed():
    """
    清理分布式训练资源
    """
    if dist.is_initialized():
        dist.destroy_process_group()
