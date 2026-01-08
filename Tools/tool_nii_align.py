# -------------------------------------------------------------------------
# FileName:          tool_nii_align.py
# Author:            mcl
# Date:              2025/12/9
# Description:       将B中的文件尺寸对齐到A，保存到C中
# Referred Program:
# --------------------------------------------------------------------------

#!/usr/bin/env python3
"""
resample_to_target_shape.py

功能：
- 输入三个文件夹 A, B, C。
- 先检查文件夹 A 中所有 .nii / .nii.gz 文件的空间尺寸（仅比较空间维度前 3 个）。
  - 若存在不一致的空间尺寸，脚本打印错误信息并退出（非零退出码）。
  - 若一致，脚本把文件夹 B 中的所有 .nii / .nii.gz 文件上/下采样到 A 中的目标空间尺寸，
    使用 MR 常用的插值（scipy.ndimage.zoom, order=3 -> cubic/tricubic 插值）。
  - 结果写入文件夹 C（若 C 不存在则创建）。输出文件与 B 中对应文件同名。

注意：
- 仅对空间维度（x,y,z）进行重采样；若影像为 4D（含时间/通道），时间维保持不变。
- 尽量保留原始 affine 的物理空间位置（通过调整 affine 的空间列，使重采样后 voxel size 改变而整体 FOV 保持一致）。
- 需要 Python 库： nibabel, numpy, scipy
    pip install nibabel scipy numpy
"""

import os
import sys
import argparse
from glob import glob

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from nibabel.affines import voxel_sizes

def find_nii_files(folder):
    exts = ("*.nii", "*.nii.gz")
    files = []
    for e in exts:
        files.extend(glob(os.path.join(folder, e)))
    files.sort()
    return files

def spatial_shape_of_img(img):
    """返回图像的空间形状 (nx, ny, nz)。如果是 2D 返回 (nx, ny, 1)。"""
    d = img.shape
    if len(d) >= 3:
        return tuple(d[:3])
    elif len(d) == 2:
        return (d[0], d[1], 1)
    else:
        return (d[0], 1, 1)

def compute_new_affine_for_resampled(affine, src_shape, tgt_shape):
    """
    计算新的 affine，使得 resampled 图像在物理空间（FOV）与原始图像一致，
    但 voxel size 按 src_shape/tgt_shape 缩放。
    方法： new_affine[:3,:3] = affine[:3,:3] @ diag(src_shape / tgt_shape)
    保留原 affine 的平移项（取原来的 origin，若需要可改进）。
    """
    src_shape = np.array(src_shape, dtype=float)
    tgt_shape = np.array(tgt_shape, dtype=float)
    if np.any(tgt_shape == 0):
        raise ValueError("目标尺寸存在 0。")
    scale = src_shape / tgt_shape  # 每个轴的缩放比例
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] @ np.diag(scale)
    return new_affine

def resample_data_to_shape(data, src_shape, tgt_shape, order=3):
    """
    data: np.ndarray, 2D/3D/4D...
    src_shape: (sx,sy,sz) - spatial shape in data
    tgt_shape: (tx,ty,tz)
    order: interpolation order for scipy.ndimage.zoom (0-5). 3 -> cubic (tricubic for 3D)
    Returns resampled array.
    """
    data_shape = data.shape
    # build zoom factors: apply to first three axes
    zoom_factors = []
    for i in range(3):
        s = src_shape[i] if i < len(src_shape) else 1
        t = tgt_shape[i]
        zoom_factors.append(float(t) / float(s))
    # if data has more dims beyond 3 (e.g., time or channels), keep them unchanged
    for _ in range(len(data_shape) - 3):
        zoom_factors.append(1.0)
    # scipy.ndimage.zoom works with array axes in order
    res = zoom(data, zoom=zoom_factors, order=order)
    return res

def main(folder_a, folder_b, folder_c, interp_order=3, verbose=True):
    # list nii files in A
    a_files = find_nii_files(folder_a)
    if len(a_files) == 0:
        print(f"[ERROR] 在 A 文件夹中未找到 .nii/.nii.gz 文件: {folder_a}", file=sys.stderr)
        sys.exit(2)

    # collect spatial shapes
    shapes = []
    for f in a_files:
        try:
            img = nib.load(f)
        except Exception as e:
            print(f"[ERROR] 读取 {f} 失败: {e}", file=sys.stderr)
            sys.exit(3)
        shapes.append(spatial_shape_of_img(img.get_fdata()))

    # ensure all shapes identical
    unique_shapes = {tuple(s) for s in shapes}
    if len(unique_shapes) != 1:
        print("[ERROR] 文件夹 A 中检测到不一致的空间尺寸 (仅比较前 3 个维度)。详情：", file=sys.stderr)
        for f, s in zip(a_files, shapes):
            print(f"  {os.path.basename(f)} -> spatial shape: {s}", file=sys.stderr)
        print("请先确保 A 中所有 NIfTI 的空间尺寸一致后再运行。", file=sys.stderr)
        sys.exit(4)

    target_shape = tuple(list(unique_shapes)[0])
    if verbose:
        print(f"[INFO] A 中统一的目标空间尺寸 (x,y,z): {target_shape}")

    # prepare B and C
    b_files = find_nii_files(folder_b)
    if len(b_files) == 0:
        print(f"[ERROR] 在 B 文件夹中未找到 .nii/.nii.gz 文件: {folder_b}", file=sys.stderr)
        sys.exit(5)

    os.makedirs(folder_c, exist_ok=True)

    # process each file in B
    for bf in b_files:
        bn = os.path.basename(bf)
        out_path = os.path.join(folder_c, bn)
        if verbose:
            print(f"[INFO] 处理 {bn} ...", end=" ")

        try:
            img = nib.load(bf)
            data = img.get_fdata(dtype=np.float32)  # load as float32
            src_shape = spatial_shape_of_img(data)
            # if src_shape already equals target, just copy (but still update header if needed)
            if tuple(src_shape) == tuple(target_shape):
                # still adjust header/affine: compute new affine consistent with keeping FOV
                new_affine = compute_new_affine_for_resampled(img.affine, src_shape, target_shape)
                # update header zooms
                hdr = img.header.copy()
                try:
                    old_vox = voxel_sizes(img.affine)
                except Exception:
                    old_vox = (1.0, 1.0, 1.0)
                new_vox = tuple(np.array(old_vox[:3]) * (np.array(src_shape) / np.array(target_shape)))
                # keep other dims zoom same (e.g., time)
                if hdr.get_data_shape() is not None and len(hdr.get_zooms()) > 3:
                    other_zooms = hdr.get_zooms()[3:]
                    hdr.set_zooms(new_vox + tuple(other_zooms))
                else:
                    hdr.set_zooms(new_vox)
                out_img = nib.Nifti1Image(data.astype(np.float32), new_affine, hdr)
                nib.save(out_img, out_path)
                if verbose:
                    print("已复制（空间尺寸已与目标一致）。")
                continue

            # resample
            res = resample_data_to_shape(data, src_shape, target_shape, order=interp_order)

            # new affine
            new_affine = compute_new_affine_for_resampled(img.affine, src_shape, target_shape)

            # update header zooms
            hdr = img.header.copy()
            try:
                old_vox = voxel_sizes(img.affine)
            except Exception:
                old_vox = (1.0, 1.0, 1.0)
            new_vox = tuple(np.array(old_vox[:3]) * (np.array(src_shape) / np.array(target_shape)))
            if hdr.get_data_shape() is not None and len(hdr.get_zooms()) > 3:
                other_zooms = hdr.get_zooms()[3:]
                hdr.set_zooms(new_vox + tuple(other_zooms))
            else:
                hdr.set_zooms(new_vox)

            out_img = nib.Nifti1Image(res.astype(np.float32), new_affine, hdr)
            nib.save(out_img, out_path)
            if verbose:
                print("完成。")
        except Exception as e:
            print(f"\n[ERROR] 处理 {bn} 时发生异常: {e}", file=sys.stderr)
            continue

    if verbose:
        print(f"[INFO] 所有文件处理完成。输出目录：{folder_c}")

if __name__ == "__main__":
    # ap = argparse.ArgumentParser(description="把 B 文件夹内的 NIfTI 重采样到与 A 文件夹中 NIfTI 一致的空间尺寸，并保存到 C 文件夹。")
    # ap.add_argument("folder_a", type=str, help="A: 包含目标空间尺寸的 NIfTI 文件夹（用于检测目标尺寸）")
    # ap.add_argument("folder_b", type=str, help="B: 需要被重采样的 NIfTI 文件夹")
    # ap.add_argument("folder_c", type=str, help="C: 输出文件夹（若不存在则创建）")
    # ap.add_argument("--order", type=int, default=3, help="插值阶数 (0-5)。默认 3 -> cubic/tricubic（MRI 常用）")
    # ap.add_argument("--quiet", action="store_true", help="不打印过程信息")
    # args = ap.parse_args()
    #
    # main(args.folder_a, args.folder_b, args.folder_c, interp_order=args.order, verbose=not args.quiet)

    # ---------------------------------------------------------

    A = r"D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\HR\5min"
    B = r"D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\LR\5min"
    C = r"D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\LR_align\5min"

    main(A, B, C, interp_order=3)
