"""
配置管理模块

提供配置文件加载和解析功能
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class Config:
    """配置数据类"""
    data: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    paths: Dict[str, Any] = field(default_factory=dict)
    
    def __getitem__(self, key: str) -> Any:
        """支持字典式访问"""
        return getattr(self, key)
    
    def __contains__(self, key: str) -> bool:
        """支持in操作符"""
        return hasattr(self, key)

def load_config(config_file: str) -> Config:
    """
    从YAML文件加载配置
    
    Args:
        config_file: 配置文件路径，相对于configs目录或绝对路径
    
    Returns:
        Config对象，包含所有配置参数
    """
    # 确定配置文件路径
    if not os.path.isabs(config_file):
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "configs" / config_file
    else:
        config_path = Path(config_file)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    # 加载YAML配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    # 转换为Config对象
    config = Config()
    
    # 加载各个配置部分
    for section, values in config_dict.items():
        if hasattr(config, section):
            setattr(config, section, values)
    
    return config

def save_config(config: Config, output_path: str) -> None:
    """
    保存配置到YAML文件
    
    Args:
        config: Config对象
        output_path: 输出文件路径
    """
    # 转换为字典
    config_dict = {
        'data': config.data,
        'model': config.model,
        'training': config.training,
        'paths': config.paths
    }
    
    # 保存到文件
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
