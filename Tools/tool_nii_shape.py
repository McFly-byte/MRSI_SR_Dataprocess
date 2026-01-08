# -------------------------------------------------------------------------
# FileName:          tool_nii_shape.py
# Author:            mcl
# Date:              2025/12/9
# Description:       输入一个文件夹路径，遍历其中所有 .nii / .nii.gz 文件，并打印文件名及其数据维度(shape)。
#                    输入一个nii文件，直接输出其数据维度
# Referred Program: 
# --------------------------------------------------------------------------
import os
import nibabel as nib

def print_folder_shapes(folder):
    """
    输入一个文件夹路径，遍历其中所有 .nii / .nii.gz 文件，
    并打印文件名及其数据维度(shape)。
    """
    if not os.path.exists(folder):
        raise ValueError(f"路径不存在: {folder}")

    nii_files = [f for f in os.listdir(folder) if f.endswith(".nii") or f.endswith(".nii.gz")]

    if not nii_files:
        print("该文件夹中未检测到 NIfTI 文件 (.nii / .nii.gz)")
        return

    print("检测到文件如下：\n")

    for f in nii_files:
        path = os.path.join(folder, f)
        print( get_nii_shapes(path) )

def get_nii_shapes(path):
    """
    返回.nii / .nii.gz 文件数据维度（shape）
    """
    if not os.path.exists(path):
        raise ValueError(f"路径不存在: {path}")

    try:
        img = nib.load(path)
        shape = img.get_fdata().shape
        print(f"{path} -> shape: {shape}")
    except Exception as e:
        print(f"{path} -> 读取失败: {e}")

    return shape

if __name__ == "__main__":
    folder_path = r"D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\2_downsample"
    # folder_path = r"D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\LR_align\15min"
    # path = r"D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\LR_align\5min\Glc.nii"
    print_folder_shapes(folder_path)
    # print( print_nii_shapes(path) )