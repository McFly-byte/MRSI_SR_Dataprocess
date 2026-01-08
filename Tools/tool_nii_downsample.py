# -------------------------------------------------------------------------
# FileName:          tool_nii_downsample.py
# Author:            mcl
# Date:              2025/12/14
# Description:          调用： python downsample_nii.py input_file.nii output_file.nii 2
# Referred Program: 
# --------------------------------------------------------------------------

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import argparse
import os

# 将文件下采样 n 倍
def downsample_nii(input_nii, output_nii, downsample_factor):
    # 加载nii文件
    img = nib.load(input_nii)
    data = img.get_fdata()

    # 计算新的尺寸
    new_shape = np.array(data.shape) // downsample_factor
    # 对数据进行下采样
    downsampled_data = zoom(data, [1 / downsample_factor] * data.ndim, order=3)

    # 确保下采样后的尺寸与目标尺寸一致（由于浮动，可能会有小的误差）
    downsampled_data = downsampled_data[:new_shape[0], :new_shape[1], :new_shape[2]]

    # 创建新的nifti图像对象
    downsampled_img = nib.Nifti1Image(downsampled_data, img.affine)

    # 保存下采样后的nii文件
    nib.save(downsampled_img, output_nii)
    print(f"下采样后的文件已保存为: {output_nii}")


def main():
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description="Downsample a NIfTI file by a given factor")
    parser.add_argument('input_nii', type=str, help="Input NIfTI file path")
    parser.add_argument('output_nii', type=str, help="Output NIfTI file path")
    parser.add_argument('downsample_factor', type=int, help="Downsample factor")

    args = parser.parse_args()

    # 执行下采样
    downsample_nii(args.input_nii, args.output_nii, args.downsample_factor)


if __name__ == '__main__':
    main()
