"""
生成用于超分辨率训练的切片数据脚本
适用场景：用户提供 HR 和 LR_align 两个根目录，其中每个时间点（如 "5min", "10min", ... ）下包含 Glc.nii 等代谢物文件。
功能：
  - 对 LR_align 下每个时间点的 Glc.nii 随机选择 n 个 z 轴切片（默认 n=32，axis 可选 'x','y','z'，抛弃前后各20个位置的切片），
    并按命名规则保存到 train_data_glc/data 下；对应的 HR 在相同切片位置提取，保存到 train_data_glc/label 下。
  - 支持输出为 .npy（默认）并可选导出可视化 png。
  - 生成一个 manifest CSV 列表（data_path,label_path,time,metab,z_index）便于训练读取。

使用方法：
  python generate_mrsi_slices.py
  或者在代码中调用 generate_slices(...) 函数以编程方式生成。

注意：
  - 依赖：nibabel, numpy, imageio (可选), tqdm
  - 假设 NIfTI 文件的体素维度顺序为 (Z, Y, X) 或者常见的三维数组，轴映射由 axis 参数确定。
  - 如果请求的 n 大于某一时间点的该轴长度，脚本会抛出错误并跳过该时间点。

"""

import os
import sys
import csv
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import nibabel as nib
from tqdm import tqdm

try:
    from imageio import imwrite
    _HAS_IMAGEIO = True
except Exception:
    _HAS_IMAGEIO = False


def _axis_to_index(axis: str) -> int:
    axis = axis.lower()
    if axis == 'z':
        return 0
    if axis == 'y':
        return 1
    if axis == 'x':
        return 2
    raise ValueError(f"Unsupported axis: {axis}. Choose from 'x','y','z'.")


def _ensure_dir(p: Path):
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)


def _normalize_for_png(arr: np.ndarray) -> np.ndarray:
    # 将浮点数组缩放到 0-255（uint8），使用 1st-99th 百分位裁剪以避免极值影响
    lo, hi = np.percentile(arr, (1, 99))
    arr_clipped = np.clip(arr, lo, hi)
    if hi - lo < 1e-6:
        out = np.zeros_like(arr_clipped, dtype=np.uint8)
    else:
        out = ((arr_clipped - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return out


def generate_slices(
    hr_root: str,
    lr_root: str,
    times: List[str],
    metabolite: str = 'Glc',
    n_slices: int = 32,
    axis: str = 'z',
    out_base: str = r'D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\train_data',
    seed: Optional[int] = 1234,
    save_png: bool = False,
    overwrite: bool = False
):
    """
    生成训练切片对。

    Args:
        hr_root: HR 根目录（例如 D:\...\HR）
        lr_root: LR_align 根目录（例如 D:\...\LR_align）
        times: 时间点目录列表，例如 ['5min','10min',...]
        metabolite: 代谢物文件名（不含扩展名），例如 'Glc'
        n_slices: 每个时间点随机选择的切片数量
        axis: 切片轴：'x','y' 或 'z'。默认 'z'
        out_base: 输出根目录；data 存到 out_base/data，label 存到 out_base/label
        seed: 随机种子，便于复现；传 None 则不固定
        save_png: 是否同时保存用于可视化的 png（需要 imageio）
        overwrite: 如果输出文件已存在，是否覆盖
    Returns:
        manifest_path: 生成的 CSV manifest 路径
    """

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    axis_idx = _axis_to_index(axis)

    out_base = Path(out_base)
    out_data = out_base / 'data'
    out_label = out_base / 'label'
    _ensure_dir(out_data)
    _ensure_dir(out_label)

    manifest_path = out_base / 'manifest_glc.csv'

    rows = []

    for t in tqdm(times, desc='timepoints'):
        lr_file = Path(lr_root) / t / f"{metabolite}.nii"
        hr_file = Path(hr_root) / t / f"{metabolite}.nii"

        if not lr_file.exists():
            print(f"WARN: LR file missing: {lr_file}. Skipping {t}.")
            continue
        if not hr_file.exists():
            print(f"WARN: HR file missing: {hr_file}. Skipping {t}.")
            continue

        try:
            lr_img = nib.load(str(lr_file))
            hr_img = nib.load(str(hr_file))
        except Exception as e:
            print(f"ERROR: cannot load nii for time {t}: {e}")
            continue

        lr_data = lr_img.get_fdata(dtype=np.float32)
        hr_data = hr_img.get_fdata(dtype=np.float32)

        if lr_data.shape != hr_data.shape:
            print(f"WARN: shape mismatch at {t}: LR {lr_data.shape} vs HR {hr_data.shape}. Skipping.")
            continue

        dim = lr_data.shape[axis_idx]
        if n_slices > dim:
            print(f"WARN: requested n_slices={n_slices} > axis length {dim} at {t}. Skipping.")
            continue

        # 随机不重复选择索引
        # indices = sorted(random.sample(list(range(dim)), n_slices))
        valid_range = list(range(20, dim - 20))
        if len(valid_range) < n_slices:
            raise ValueError(f"可选切片数量不足：有效范围长度 {len(valid_range)} < n_slices {n_slices}")
        indices = sorted(random.sample(valid_range, n_slices))


        for idx in indices:
            # 取出切片
            lr_slice = np.take(lr_data, indices=idx, axis=axis_idx)
            hr_slice = np.take(hr_data, indices=idx, axis=axis_idx)

            # 文件命名
            # 例如: 15min_glc_89.npy
            fname = f"{t.lower()}_{metabolite.lower()}_{idx}"
            data_path = out_data / (fname + '.npy')
            label_path = out_label / (fname + '.npy')

            if not overwrite and (data_path.exists() or label_path.exists()):
                print(f"INFO: file exists and overwrite=False, skipping {fname}")
                continue

            # 保存为 float32 的 numpy
            np.save(str(data_path), lr_slice.astype(np.float32))
            np.save(str(label_path), hr_slice.astype(np.float32))

            if save_png:
                if not _HAS_IMAGEIO:
                    print("WARN: imageio not available; cannot save pngs")
                else:
                    png_data = _normalize_for_png(lr_slice)
                    png_label = _normalize_for_png(hr_slice)
                    imwrite(str(out_data / (fname + '.png')), png_data)
                    imwrite(str(out_label / (fname + '.png')), png_label)

            rows.append([str(data_path), str(label_path), t, metabolite, str(idx)])

    # 写 manifest
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['data_path', 'label_path', 'time', 'metabolite', 'z_index'])
        writer.writerows(rows)

    print(f"Done. Wrote {len(rows)} slice pairs. Manifest: {manifest_path}")
    return str(manifest_path)


if __name__ == '__main__':
    # 用户场景示例：按题主目录结构
    HR_ROOT = r'D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\HR'
    LR_ROOT = r'D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\LR_align'

    # 时间点列表：5min,10min,15min,...,80min 共 16 个
    times = [f"{t}min" for t in [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80]]

    # 仅处理 Glc（如果要同时处理其他代谢物，可循环调用）
    manifest = generate_slices(
        hr_root=HR_ROOT,
        lr_root=LR_ROOT,
        times=times,
        metabolite='Glc',
        n_slices=32,
        axis='z',
        out_base=r'D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\train_data',
        seed=2025,
        save_png=False,
        overwrite=False
    )
    print('Manifest generated at:', manifest)
