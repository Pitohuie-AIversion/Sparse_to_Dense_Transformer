"""
Reynolds流场数据集适配器
将4D张量数据 [reynolds_cases, time_steps, height, width] 转换为模型可用格式
"""

import inspect
import os
import zipfile
from copy import copy

import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, Callable
import h5py
from pathlib import Path


class ReynoldsFlowDataset(Dataset):
    """Reynolds流场数据集
    
    处理形状为 [reynolds_cases, time_steps, height, width] 的4D张量数据
    """
    
    def __init__(
        self, 
        data_path: str,
        input_size: int = 20,
        output_size: int = 200,
        transform: Optional[Callable] = None,
        use_time_sequence: bool = False,
        sequence_length: int = 5,
        low_memory: bool = False,
    ):
        """
        Args:
            data_path: 数据文件路径 (.pt 或 .h5)
            input_size: 输入网格尺寸 (input_size × input_size)
            output_size: 输出网格尺寸 (output_size × output_size)
            transform: 数据变换函数
            use_time_sequence: 是否使用时间序列预测
            sequence_length: 时间序列长度
            low_memory: HDF5 仅读取当前帧，支持 mmap 的 PyTorch 按需映射新版 PT 文件。
                此模式下源文件须保持不变。按帧读取 HDF5 时不保留完整压力张量，
                可用 get_spatial_dimensions 查询网格尺寸。
        """
        self.data_path = Path(data_path).absolute()
        self._stream_h5 = low_memory and self.data_path.suffix == ".h5"
        self._mmap_pt = (
            low_memory
            and self.data_path.suffix == ".pt"
            and "mmap" in inspect.signature(torch.load).parameters
            and zipfile.is_zipfile(self.data_path)
        )
        self._reader = None
        self._reader_pid = None
        self.input_size = input_size
        self.output_size = output_size
        self.transform = transform
        self.use_time_sequence = use_time_sequence
        self.sequence_length = sequence_length
        
        # 加载数据
        self._load_data()
        
        # 计算样本数量
        self._calculate_samples()
    
    def _load_data(self):
        """加载数据文件"""
        self.time_steps = None
        self.reynolds_numbers = None
        if self.data_path.suffix == '.pt':
            # PyTorch tensor文件
            options = {"mmap": True} if self._mmap_pt else {}
            data = torch.load(self.data_path, map_location="cpu", **options)
            if isinstance(data, dict):
                # 假设数据保存为字典格式
                self.input_data = data.get('input_pressure', data.get('in_pressure'))
                self.output_data = data.get('output_pressure', data.get('pressure'))
                self.reynolds_numbers = data.get('reynolds_numbers', None)
                self.time_steps = data.get('time_steps', None)
            else:
                # 假设数据直接保存为tensor
                self.input_data = data
                self.output_data = data  # 如果没有分离，使用相同数据
                
        elif self.data_path.suffix == '.h5':
            # HDF5文件
            with h5py.File(self.data_path, 'r') as f:
                if self._stream_h5:
                    input_shape = f["input_pressure"].shape
                    output_shape = f["output_pressure"].shape
                    self.input_data = self.output_data = None
                else:
                    self.input_data = torch.from_numpy(f["input_pressure"][:])
                    self.output_data = torch.from_numpy(f["output_pressure"][:])
                # Metadata must outlive the file, including in spawned workers.
                if "reynolds_numbers" in f:
                    self.reynolds_numbers = f["reynolds_numbers"][()]
                if "time_steps" in f:
                    self.time_steps = f["time_steps"][()]
        else:
            raise ValueError(f"不支持的文件格式: {self.data_path.suffix}")
        
        if not self._stream_h5:
            if self.input_data is None:
                raise ValueError("缺少输入压力数据")
            if self.output_data is None:
                self.output_data = self.input_data
            input_shape = self.input_data.shape
            output_shape = self.output_data.shape
        if len(input_shape) != 4:
            raise ValueError("输入压力必须是包含工况和时间维度的 4D 张量")
        if len(output_shape) != 4 or input_shape[:2] != output_shape[:2]:
            raise ValueError("输入和输出压力的工况数和时间步数必须一致")
        if self.use_time_sequence and self.sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        
        self.n_reynolds, self.n_timesteps, self.input_h, self.input_w = input_shape
        self.output_h, self.output_w = output_shape[-2:]
        
        # 如果没有时间步信息，创建默认值
        if self.time_steps is None:
            self.time_steps = torch.arange(self.n_timesteps).float()
        else:
            self.time_steps = torch.as_tensor(self.time_steps)
            if self.time_steps.shape not in ((self.n_timesteps,), (self.n_reynolds, self.n_timesteps)):
                raise ValueError("time_steps must have shape (time,) or (cases, time)")
        
        print(f"数据加载完成:")
        print(f"  Reynolds数量: {self.n_reynolds}")
        print(f"  时间步数: {self.n_timesteps}")
        print(f"  输入尺寸: {self.input_h}×{self.input_w}")
        print(f"  输出尺寸: {self.output_h}×{self.output_w}")
    
    def close(self):
        """Release the current process's HDF5 reader. Later reads reopen it."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._reader_pid = None

    def __getstate__(self):
        # A spawned worker must not inherit an open h5py handle or receive
        # a serialized copy of a file-backed tensor.
        state = vars(self).copy()
        state["_reader"] = state["_reader_pid"] = None
        if self._mmap_pt:
            for field in ("input_data", "output_data", "time_steps", "reynolds_numbers"):
                state.pop(field, None)
        return state

    def __copy__(self):
        # A training view in the same process can share mapped tensors. Only
        # spawned workers need to reload them. Keep HDF5 handles independent.
        view = type(self).__new__(type(self))
        view.__dict__ = vars(self).copy()
        view._reader = view._reader_pid = None
        return view

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._mmap_pt:
            self._load_data()

    def _read_pair(self, case, step):
        if not self._stream_h5:
            return self.input_data[case, step], self.output_data[case, step]
        pid = os.getpid()
        if self._reader is None or self._reader_pid != pid:
            self.close()
            self._reader = h5py.File(self.data_path, "r")
            self._reader_pid = pid
        return (
            torch.from_numpy(self._reader["input_pressure"][case, step]),
            torch.from_numpy(self._reader["output_pressure"][case, step]),
        )

    def _calculate_samples(self):
        """计算总样本数"""
        if self.use_time_sequence:
            # 时间序列模式：每个Reynolds数的每个有效时间窗口是一个样本
            self.samples_per_reynolds = max(0, self.n_timesteps - self.sequence_length + 1)
            self.total_samples = self.n_reynolds * self.samples_per_reynolds
        else:
            # 单时间步模式：每个Reynolds数的每个时间步是一个样本
            self.total_samples = self.n_reynolds * self.n_timesteps
        
        print(f"总样本数: {self.total_samples}")
    
    def __len__(self) -> int:
        return self.total_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """获取样本
        
        Returns:
            input_flat: 展平的输入压力场 (input_size²,)
            output_flat: 展平的输出压力场 (output_size²,)
            time_step: 对应的时间步
        """
        # Sequence mode predicts at the last frame of each valid window.
        reynolds_idx, time_idx = self.get_reynolds_info(idx)
        input_pressure, output_pressure = self._read_pair(reynolds_idx, time_idx)
        time_step = (self.time_steps[time_idx] if self.time_steps.ndim == 1
                     else self.time_steps[reynolds_idx, time_idx])

        # 数据变换
        if self.transform:
            input_pressure, output_pressure = self.transform((input_pressure, output_pressure))
        
        # 展平数据
        input_flat = input_pressure.reshape(-1)  # (input_size²,)
        output_flat = output_pressure.reshape(-1)  # (output_size²,)
        
        return input_flat, output_flat, time_step.item()
    
    def get_reynolds_info(self, idx: int) -> Tuple[int, int]:
        """获取样本对应的Reynolds数索引和时间步索引"""
        if not -self.total_samples <= idx < self.total_samples:
            raise IndexError(idx)
        idx %= self.total_samples
        if self.use_time_sequence:
            reynolds_idx = idx // self.samples_per_reynolds
            seq_start_idx = idx % self.samples_per_reynolds
            time_idx = seq_start_idx + self.sequence_length - 1
        else:
            reynolds_idx = idx // self.n_timesteps
            time_idx = idx % self.n_timesteps
        
        return reynolds_idx, time_idx
    
    def get_spatial_dimensions(self) -> Tuple[int, int, int, int]:
        """获取空间维度信息"""
        return self.input_h, self.input_w, self.output_h, self.output_w


def create_reynolds_loaders(
    data_path: str,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    use_time_sequence: bool = False,
    train_transform: Optional[Callable] = None,
    **kwargs
) -> Tuple:
    """创建Reynolds数据的训练、验证、测试加载器"""
    from torch.utils.data import DataLoader, random_split
    
    # 创建数据集 (同时先提取 DataLoader 相关参数，避免误传给数据集构造)
    # 先提取 DataLoader 相关参数，避免传入到数据集构造
    num_workers = kwargs.pop('num_workers', 0)
    pin_memory = kwargs.pop('pin_memory', torch.cuda.is_available())
    prefetch_factor = kwargs.pop('prefetch_factor', 2)
    persistent_workers = kwargs.pop('persistent_workers', None)
    if persistent_workers is None:
        persistent_workers = num_workers > 0

    # 创建数据集（仅传入与数据集有关的参数）
    dataset = ReynoldsFlowDataset(
        data_path=data_path,
        use_time_sequence=use_time_sequence,
        **kwargs
    )
    
    # 计算分割大小
    total_size = len(dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size
    
    # 随机分割数据集
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    if train_transform is not None:
        train_dataset.dataset = copy(dataset)
        train_dataset.dataset.transform = train_transform
    
    # 创建数据加载器 (Windows兼容性：默认num_workers=0；若需要可根据机器配置调大并设置 persistent_workers=True)
    # 上方已通过 kwargs.pop 提取了 DataLoader 相关参数: num_workers, pin_memory, prefetch_factor, persistent_workers

    common_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    if prefetch_factor is not None and num_workers > 0:
        common_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True,
        **common_kwargs
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        drop_last=False,
        **common_kwargs
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        drop_last=False,
        **common_kwargs
    )
    
    return train_loader, val_loader, test_loader, dataset