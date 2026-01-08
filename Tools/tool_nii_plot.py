# -------------------------------------------------------------------------
# FileName:          tool_nii_plot.py
# Author:            mcliu
# Date:              2025/12/10
# Description:       绘制nii文件的轴位切片
# Referred Program: 
# --------------------------------------------------------------------------

#!/usr/bin/env python3
"""
extract_save_slices.py

提供函数 `extract_and_save_slices(path, n=5, axis='z', locs=None)` 可被外部调用。

功能：
- 读取给定 NIfTI 文件（.nii / .nii.gz）。
- 根据 axis ('x','y','z') 在对应轴上抽取若干轴向切片。
  - 若 locs 为非空列表/数组，则按 locs 中位置取切片（越界位置自动丢弃）。
  - 若 locs 为空或 None，则在图像中心附近自动选择 n 个位置（等间隔，做边界裁剪）。
- 将每张切片以 PNG 格式保存到与输入 NIfTI 同一目录，文件名包含原文件名、axis 和位置索引，例如:
    subj01_z_45.png
- 在屏幕/会话中显示一张图（1 行 n 列），所有子图共享同一 colorbar 范围（使用 1%/99% 百分位作为 vmin/vmax）。
- 返回一个字典，包含: {'output_png_paths': [...], 'positions': [...], 'vmin':..., 'vmax':...}

依赖：
  - nibabel
  - numpy
  - matplotlib
  - tool_nii_shape.py 中的 get_nii_shapes(path)（脚本假定与该模块位于同一路径且可导入）

使用示例（在脚本中或导入此函数后）：
    extract_and_save_slices(r"D:\data\subj01.nii.gz", n=5, axis='z', locs=[])
"""

from typing import Sequence, Optional, List, Dict, Any
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# 导入用户提供的工具（脚本假定 tool_nii_shape.py 与本文件在同一路径）
try:
    from tool_nii_shape import get_nii_shapes
except Exception:
    # 如果不可用，则后备使用 nibabel 直接获取
    def get_nii_shapes(path):
        img = nib.load(path)
        return img.get_fdata().shape

def _basename_noext(path: str) -> str:
    bn = os.path.basename(path)
    # 处理 .nii.gz
    if bn.lower().endswith('.nii.gz'):
        return bn[:-7]
    if bn.lower().endswith('.nii'):
        return bn[:-4]
    return os.path.splitext(bn)[0]

def _axis_to_index(axis: str) -> int:
    axis = axis.lower()
    if axis == 'x':
        return 0
    if axis == 'y':
        return 1
    if axis == 'z':
        return 2
    raise ValueError("axis 必须是 'x', 'y' 或 'z'。")

def _ensure_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    return [x]

def _choose_centered_positions(length: int, n: int) -> List[int]:
    """
    在 axis 长度为 length 的情况下，围绕中心等间隔选 n 个位置，结果为整数索引且在 [0, length-1] 内。
    若 n == 1 则返回中心点。
    使用一个小跨度（span = max(1, length // 8)）保证“中心附近”。
    """
    if n <= 0:
        return []
    center = (length - 1) // 2
    if n == 1:
        return [int(center)]
    span = max(1, length // 8)
    # 以 center 为中点，在 [-span, +span] 范围内等距选择 n 个点
    offsets = np.linspace(-span, span, n)
    positions = np.round(center + offsets).astype(int)
    positions = np.clip(positions, 0, length - 1)
    # 去重并保持顺序
    uniq = []
    for p in positions:
        if int(p) not in uniq:
            uniq.append(int(p))
    # 如果去重后数量少于 n，补充在可用范围内均匀采样（从中心开始扩展）
    if len(uniq) < n:
        all_pos = list(range(length))
        # 排序优先靠近中心
        all_pos_sorted = sorted(all_pos, key=lambda x: abs(x - center))
        for p in all_pos_sorted:
            if p not in uniq:
                uniq.append(p)
            if len(uniq) >= n:
                break
    return uniq[:n]

def extract_and_save_slices(path: str,
                            n: int = 5,
                            axis: str = 'z',
                            locs: Optional[Sequence[int]] = None,
                            cmap: str = 'gray') -> Dict[str, Any]:
    """
    主函数：从给定 NIfTI 文件提取切片并保存与展示。

    参数：
      - path: 输入 NIfTI 文件路径 (.nii 或 .nii.gz)
      - n: 若 locs 为空则生成的切片数量（默认 5）
      - axis: 切片轴，'x'|'y'|'z'（默认 'z'）
      - locs: 可选位置序列（int 索引）。若提供则按其取切片（越界位置会被丢弃），此时 n 被忽略。
      - cmap: matplotlib colormap 用于显示（默认 'gray'）

    返回：
      字典，包含输出 PNG 路径列表、实际使用的位置列表、以及 colorbar 范围 vmin/vmax。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到文件: {path}")

    # 读取 shape（优先使用 tool_nii_shape 提供的函数）
    shape = get_nii_shapes(path)
    # 如果 get_nii_shapes 返回多组（例如文件夹情况），则取第一个；确保为 tuple
    if isinstance(shape, (list, tuple)) and len(shape) == 0:
        raise ValueError("无法从 get_nii_shapes 获取有效尺寸。")
    # 有些实现返回 (x,y,z,...)，有些返回列表，确保为 tuple
    try:
        spatial_shape = tuple(shape[:3])
    except Exception:
        # 退回 nibabel
        img_tmp = nib.load(path)
        spatial_shape = tuple(img_tmp.get_fdata().shape[:3])

    axis_idx = _axis_to_index(axis)
    axis_len = spatial_shape[axis_idx]

    locs_list = _ensure_list(locs)
    if len(locs_list) == 0:
        positions = _choose_centered_positions(axis_len, max(1, int(n)))
    else:
        # 过滤越界位置，保证为 int
        positions = []
        for p in locs_list:
            try:
                pi = int(p)
            except Exception:
                continue
            if 0 <= pi < axis_len:
                positions.append(pi)
        if len(positions) == 0:
            raise ValueError("提供的 locs 中没有合法的索引（越界或无法转换为整数）。")

    # 读取数据
    img = nib.load(path)
    data = img.get_fdata(dtype=np.float32)
    # data 可能是 2D/3D/4D，确保至少 3 维
    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    # 保持 data 结构不变（若有 4D，后两维保持）
    # 提取切片函数
    def slice_at_position(arr: np.ndarray, axis_i: int, pos: int) -> np.ndarray:
        # support N-D where first three axes are spatial
        if axis_i == 0:
            sl = arr[pos, ...]
        elif axis_i == 1:
            sl = arr[:, pos, ...]
        else:
            sl = arr[:, :, pos, ...]
        # 如果结果仍有多维（例如含时间/通道），尝试取第一个额外维（或压缩）
        if sl.ndim > 2:
            # 将后续维度保持为 channels if exist; for visualization, collapse by taking first volume
            sl_vis = sl[..., 0]
        else:
            sl_vis = sl
        return np.asarray(sl_vis, dtype=np.float32)

    # 收集所有切片矩阵
    slices = []
    actual_positions = []
    for p in positions:
        sl = slice_at_position(data, axis_idx, p)
        # ensure 2D
        if sl.ndim != 2:
            # try squeeze
            sl = np.squeeze(sl)
            if sl.ndim != 2:
                # as fallback, flatten to 2D by taking first plane
                sl = sl[..., 0]
        slices.append(sl)
        actual_positions.append(int(p))

    if len(slices) == 0:
        raise RuntimeError("未能提取到任何切片。")

    # 计算 colorbar 范围（使用 1%/99% 百分位以避免极端值）
    all_pixels = np.concatenate([s.flatten() for s in slices])
    vmin = float(np.percentile(all_pixels, 1.0))
    vmax = float(np.percentile(all_pixels, 99.0))
    if vmin == vmax:
        # 若数据非常单一，退回到 min/max
        vmin = float(all_pixels.min())
        vmax = float(all_pixels.max())
        if vmin == vmax:
            # 防止完全一致导致 imshow 警告
            vmin -= 1.0
            vmax += 1.0

    # prepare output folder and base name
    out_dir = os.path.dirname(os.path.abspath(path))
    base = _basename_noext(path)
    output_paths = []

    # 保存每张切片为 PNG
    for pos, sl in zip(actual_positions, slices):
        out_fn = f"{base}_{axis.lower()}_{pos}.png"
        out_path = os.path.join(out_dir, out_fn)
        # normalize for saving? We'll let imsave handle via vmin/vmax when saving with matplotlib
        fig, ax = plt.subplots(1, 1)
        im = ax.imshow(np.rot90(sl), vmin=vmin, vmax=vmax, cmap=cmap)  # rot90 for typical neurological display orientation
        ax.set_title(f"{base} {axis.lower()}={pos}")
        ax.axis('off')
        # single colorbar for this single image
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.savefig(out_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        output_paths.append(out_path)

    # 生成合并展示图（1 x n）
    n_show = len(slices)
    fig, axes = plt.subplots(1, n_show, figsize=(3 * n_show, 3))
    if n_show == 1:
        axes = [axes]
    ims = []
    for ax, sl, pos in zip(axes, slices, actual_positions):
        im = ax.imshow(np.rot90(sl), vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(f"{axis.lower()}={pos}")
        ax.axis('off')
        ims.append(im)
    # 统一 colorbar（放在右侧）
    cbar = fig.colorbar(ims[-1], ax=axes, fraction=0.03, pad=0.02)
    fig.tight_layout()
    # 保存合并图
    merged_out_fn = f"{base}_{axis.lower()}_slices_{'_'.join(map(str, actual_positions))}.png"
    merged_out_path = os.path.join(out_dir, merged_out_fn)
    fig.savefig(merged_out_path, bbox_inches='tight', dpi=200)
    plt.show(block=False)  # 弹出显示（在交互环境中）
    plt.close(fig)

    # 返回结果信息
    return {
        'output_png_paths': output_paths,
        'merged_png': merged_out_path,
        'positions': actual_positions,
        'vmin': vmin,
        'vmax': vmax,
        'input_shape': spatial_shape
    }


# 如果直接作为脚本运行，提供简单的命令行接口
if __name__ == "__main__":
    # import argparse
    # parser = argparse.ArgumentParser(description="从 NIfTI 文件提取多张轴向切片并保存可视化图像。")
    # parser.add_argument("nii_path", type=str, help="输入 NIfTI 文件路径 (.nii / .nii.gz)")
    # parser.add_argument("--n", type=int, default=5, help="默认切片数量（当 locs 为空时生效）")
    # parser.add_argument("--axis", type=str, default='z', choices=['x', 'y', 'z'], help="切片轴 (x/y/z)")
    # parser.add_argument("--locs", type=int, nargs='*', help="显式位置列表（整数索引）。若提供则按这些位置取切片；越界位置会被忽略。")
    # parser.add_argument("--cmap", type=str, default='gray', help="用于显示的 colormap（matplotlib 名称）")
    # args = parser.parse_args()
    #
    # res = extract_and_save_slices(args.nii_path, n=args.n, axis=args.axis, locs=args.locs, cmap=args.cmap)
    # print("完成。输出文件：")
    # for p in res['output_png_paths']:
    #     print("  ", p)
    # print("合并图：", res['merged_png'])
    # print("使用位置：", res['positions'])
    # print("colorbar range: vmin=%s vmax=%s" % (res['vmin'], res['vmax']))


    path = r"D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\4_downsample\sub-03_T1w_ACPC_CSF_down4.nii"
    extract_and_save_slices(path=path )
