"""
Seg2Kin_pro_gpu_concs_only_annotated.py

按组织先生成动力学曲线，再按分割概率加权混合，最后只输出每体素在单个时间点的4种代谢物浓度

20260108 标记已弃用
"""

import os
import time
import tempfile
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.fft import fftfreq
from multiprocessing import Process, Queue, set_start_method
from tqdm import tqdm
import shutil, gc

# ------------------- 配置 -------------------
# 以下配置为全局可调参数。修改时请慎重，优先只修改 PATCH_SIZE / BATCH_VOX / USE_CUPY
USE_CUPY = True                # 是否尝试使用 GPU（需安装 cupy-cudaXX）
GPU_DEVICE_LIST = None         # None -> auto detect all GPUs, 或者手动指定 [0,1,2]
PATCH_SIZE = 32                # 单个 patch 立方体边长（建议 16 或 32；64 容易导致 OOM）
STRIDE = 16                    # 补丁滑动步长，决定覆盖与重叠程度
T_IDX = 40                     # 采用的时间点索引（t=40s 的索引）
BATCH_VOX = 4096               # GPU 内部每批体素数量（用于避免一次性申请过大显存）
WORKDIR_TMP = None             # None -> 自动创建临时目录（保存中间 .npy 补丁文件）
OUTPUT_DIR = r'D:\LMC\projects\MRSI_SR_Dataprocess\output'  # 输出路径（保存最后的 NIfTI 等）
N_CPU_WORKERS = 1              # 可选：启动的 CPU worker 数量（用于混合 CPU/GPU 处理）
# FIT_MODE 可选值：
#   'defaults'               -> 直接使用 DEFAULT_PARAMS（最保守）
#   'fit_GM_and_scale'       -> 用 literature_data 拟合 GM 的 Vmax/k_g，然后按比例映射到其他组织
#   'fit_each_if_available'  -> 若对每个组织有对应 literature_data（dict keyed by tissue），则分别拟合
FIT_MODE = 'fit_GM_and_scale'
# -------------------------------------------

# ---------- 物理与谱参数（可调） ----------
# 这些参数控制代谢动力学，谱峰位置与宽度等。基于文献经验设置了合理默认值。
PLASMA_GLUCOSE_C0 = 5.0 # 血浆葡萄糖的初始（t=0）等效浓度
PLASMA_GLUCOSE_K  = 0.01 # 初始血糖的指数衰减速率常数
F_BLOOD = 0.6 # 血流/灌注相关比例因子
VOLUME_FRAC = 0.3 # 体积分数 v，用于把组织内浓度与血浆浓度的交换项关联起来，近似体液/细胞内外分布效应
KM = 10.0 # Michaelis-Menten 常数，控制葡萄糖摄取的非线性饱和特性

# 默认组织参数（V_max, V_lac, V_glx, V_lipid, k_g, k_lac, k_glx, k_lipid） （k代表一阶清除/衰减速率常数）
# GM>WM，CSF≈0，SKULL 有较明显脂质基线。
DEFAULT_PARAMS = {
    'GM':   [0.55, 0.15, 0.10, 0.01, 0.06, 0.07, 0.03, 0.01],  # GM的葡萄糖摄取速率设置较高
    'WM':   [0.35, 0.05, 0.05, 0.005, 0.05, 0.06, 0.03, 0.01],  # WM的葡萄糖摄取速率适中
    'CSF':  [0.03, 0.01, 0.02, 0.01, 0.001, 0.05, 0.03, 0.01],  # CSF的代谢速率较低
    'SKULL':[0.0,  0.0,  0.0,  0.002, 0.05, 0.06, 0.03, 0.01]   # SKULL主要是脂质基线
}


# 代谢物化学位移与T2*（用于谱峰位置和线宽建模）
PEAK_PPM = {'Glc':5.2, 'Lac':1.3, 'Glx':2.35, 'Lipid':1.3}
T2_STAR  = {'Glc':0.3, 'Lac':0.4, 'Glx':0.2, 'Lipid':0.1}

# 频谱采样设置
N_SPEC = 1024                   # 频谱点数（决定分辨率与计算量）
SWEEP_WIDTH = 200.0             # 带宽 (Hz)
DT = 1.0 / SWEEP_WIDTH              # 采样间隔 (s)
TIME_VECTOR = np.arange(N_SPEC) * DT # 时间轴 (s)
FREQ_AXIS = fftfreq(N_SPEC, DT) # 频率轴 (Hz)

# Artifact 伪影相关参数
B0_SHIFT_STD_PPM = 0.05        # B0 偏移标准差 (ppm)
LINE_BROAD_FWHM_HZ = 5.0       # Lorentz 展宽 FWHM (Hz)
NOISE_SNR = 20                 # 信噪比（峰值/噪声 std）
# -------------------------------------------

# Detect cupy availability in master process (workers re-import inside their processes)
cupy_available = False
if USE_CUPY:
    try:
        import cupy as cp
        cupy_available = True
    except Exception:
        cupy_available = False

# ----------------- 代谢动力学函数 -----------------
# 用于生成组织的浓度随时间变化曲线。
def metabolic_model(t, y, V_max, V_lac, V_glx, V_lipid,
                    k_g, k_lac, k_glx, k_lipid):
    """
    修正说明：
      - Glc 的组织摄取作为正源项加入。
      - Lipid 的产生改为与血浆 Cp 相关的（饱和）产生项，避免恒定线性增长。
    """
    Cp = PLASMA_GLUCOSE_C0 * np.exp(-PLASMA_GLUCOSE_K * t)
    Glc, Lac, Glx, Lipid = y
    f, v, k_m = F_BLOOD, VOLUME_FRAC, KM

    # 组织与血浆交换项（把交换视作把血浆中的 Glc 拉入组织）
    exchange = k_g * (Cp - Glc / v)

    # 组织对葡萄糖的“利用/转化”导致组织内葡萄糖增加（表现为正源项）
    # 使用 Michaelis-Menten 型对血浆 Cp 的依赖，转化系数为 f*V_max/(f*v*k_m + Cp)
    uptake_into_tissue = f * V_max * Cp / (f * v * k_m + Cp)

    dGlc_dt = exchange + uptake_into_tissue
    dLac_dt = f * V_lac * Cp / (f * v * k_m + Cp) - k_lac * Lac
    dGlx_dt = f * V_glx * Cp / (f * v * k_m + Cp) - k_glx * Glx

    # Lipid 产生用 Cp 相关饱和项，避免常数 V_lipid 导致线性发散
    lipid_prod = f * V_lipid * Cp / (f * v * (k_m + 1.0) + Cp)
    dLipid_dt = lipid_prod - k_lipid * Lipid

    return [dGlc_dt, dLac_dt, dGlx_dt, dLipid_dt]



# 为每个组织生成动力学曲线
def generate_kinetics(t_eval, params):
    """
    参数：
        t_eval：时间点数组（s）。
        params：长度8的参数列表 [V_max, V_lac, V_glx, V_lipid, k_g, k_lac, k_glx, k_lipid]。
    返回：形状 (4, len(t_eval)) 的浓度矩阵，行对应 [Glc, Lac, Glx, Lipid]。
    """
    y0 = [0,0,0,0]
    sol = solve_ivp(metabolic_model, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, args=tuple(params))
    kinetics = np.clip(sol.y, 0, None)
    # print(f"[DEBUG] Generated kinetics with params: {params} ; kinetics[:,0:80] sample:\n{kinetics[:, :80]}")
    return kinetics  # shape (4, len(t_eval))


def get_tissue_metabolism_params(tissue_type, literature_data=None):
    """
    如果提供 literature_data，只用它来拟合 GM 的 V_max,k_g；
    然后根据 tissue_type 用不同的 scale 将 V_max 映射到各代谢物的 V_*。
    如果无法拟合（或没有 literature_data），返回 DEFAULT_PARAMS。
    """
    # 定义每个组织相对于 V_max 的代谢物分配比例
    tissue_scales = {
        'GM': [1.00, 0.45, 0.30, 0.08],  # GM代谢物比例：更高的Glc和Lac/Glx
        'WM': [0.65, 0.25, 0.15, 0.02],  # WM代谢物比例：较低的整体代谢
        'CSF': [0.0, 0.0, 0.0, 0.0],  # CSF几乎没有代谢
        'SKULL': [0.0, 0.0, 0.0, 0.2]  # SKULL主要是脂质
    }

    if literature_data and 't' in literature_data and 'Glc' in literature_data and tissue_type == 'GM':
        t = literature_data['t']; Glc = literature_data['Glc']
        def model(t, V_max, k_g):
            Cp = PLASMA_GLUCOSE_C0 * np.exp(-PLASMA_GLUCOSE_K * t)
            return V_max * (1 - np.exp(-k_g * t)) * Cp / PLASMA_GLUCOSE_C0
        try:
            popt, _ = curve_fit(model, t, Glc, p0=[0.4,0.05], bounds=([0.05,0.005],[2.0,1.0]))
            V_max_fit, k_g = popt
            scales = tissue_scales.get(tissue_type, [1.0,0.4,0.25,0.05])
            V_glc = V_max_fit * scales[0]
            V_lac = V_max_fit * scales[1]
            V_glx = V_max_fit * scales[2]
            V_lipid = V_max_fit * scales[3]
            # keep other k's as defaults (or tune)
            return [V_glc, V_lac, V_glx, V_lipid, k_g, 0.055, 0.03, 0.01]
        except Exception:
            pass

    # fallback to defaults
    return DEFAULT_PARAMS[tissue_type]

# ------------- 绘制各组织中每种代谢物浓度-时间曲线 ------------------------
def plot_tissue_kinetics(tissue_curves, t_eval, t_line=None, out_png=None):
    """
    绘制 4 种组织中各代谢物浓度随时间变化的曲线，并在 t_line 处画竖虚线。

    参数：
        tissue_curves: dict，键为组织名 ('GM','WM','CSF','SKULL')，
                       值为形状 (4, len(t_eval)) 的 numpy 数组，
                       行顺序对应 [Glc, Lac, Glx, Lipid]
        t_eval: 时间点数组 (len_T,)
        t_line: 可选，float，在该时间点画竖虚
        out_png: 可选，输出文件路径；若为 None，则仅显示不保存
    """
    import matplotlib.pyplot as plt

    metabolites = ['Glc', 'Lac', 'Glx', 'Lipid']
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

    tissues = list(tissue_curves.keys())
    n_t = len(tissues)

    # 修改为2行2列，保持纵轴共享
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 7), sharey=True)

    # 将axes转换为1D数组，便于索引
    axes = axes.flatten()

    for idx, tissue in enumerate(tissues):
        kinetics = tissue_curves[tissue]
        ax = axes[idx]
        for m_idx, met in enumerate(metabolites):
            ax.plot(t_eval, kinetics[m_idx, :], label=met, color=colors[m_idx], lw=1.8)
        if t_line is not None:
            ax.axvline(t_line, color='k', linestyle='--', lw=1)
        ax.set_ylabel("concentration (a.u.)")
        ax.set_title(f"{tissue}")
        ax.grid(True, alpha=0.3)
        if idx == n_t - 1:
            ax.set_xlabel("time (s)")
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)

    # 去除空白的子图（如果有）
    for i in range(n_t, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"[INFO] Saved kinetics plot to {out_png}")
    else:
        plt.show()


# ---------------- 辅助函数 ----------------------
def ask_continue():
    user_input = input("是否继续执行？([y/N]): ").strip().lower()  # 读取输入，去掉首尾空白并转为小写
    if user_input == 'n':  # 如果用户输入 'n' 或 'N'
        print("程序终止。")
        exit(0)  # 终止程序
    else:
        print("继续执行程序。")

# ---------------- GPU worker loop (modified to output concentrations only) ----------------
def gpu_worker_loop(gpu_id, task_queue: Queue, result_queue: Queue,
                    prob_path, tissue_path, tmp_dir, batch_vox=4096):
    """
    GPU worker process: 绑定单张 GPU，读取任务队列中的补丁坐标，
    计算每个体素在时间点 T_IDX 的四通道浓度，并保存为 (px,py,pz,4) 的 .npy 文件。

    关键点：
      - 在主进程中已把大数组写为 npy 文件。worker 以 mmap 模式读取对应补丁，避免 pickle 拷贝。
      - kinetics（组织混合）在 CPU 上使用 tensordot 计算（高效且避免小规模主机<->GPU 传输）。
      - 仅保存浓度，不生成完整频谱，节省大量显存/磁盘。
    """
    import cupy as cp
    cp.cuda.Device(gpu_id).use()

    # 预载 tissue_mat 到 host（worker 进程共享），但实际混合在 CPU 完成
    tissue_mat = np.load(tissue_path)
    prob_maps_mmap = np.load(prob_path, mmap_mode='r')

    while True:
        task = task_queue.get()
        if task is None:
            break
        coord = task
        i,j,k,i_end,j_end,k_end = coord
        patch_prob = prob_maps_mmap[i:i_end, j:j_end, k:k_end, :]  # view
        px, py, pz, _ = patch_prob.shape
        N_vox = px * py * pz

        if N_vox == 0:
            # 防御性处理：保存空数组
            out_path = os.path.join(tmp_dir, f"patch_conc_{i}_{j}_{k}_{os.getpid()}.npy")
            np.save(out_path, np.zeros((px,py,pz,4), dtype=np.float32), allow_pickle=False)
            result_queue.put((coord, out_path))
            continue

        # weights: (N_vox, 4)
        weights = patch_prob.reshape(-1, 4).astype(np.float64)

        # kinetics_mix: (N_vox, 4 metabolites, T)
        kinetics_mix = np.tensordot(weights, tissue_mat, axes=([1],[0]))
        # concs at desired time point: shape (N_vox, 4)
        concs = kinetics_mix[:, :, T_IDX]

        # reshape to patch shape and save concentrations only (float32)
        patch_concs = concs.reshape(px, py, pz, 4).astype(np.float32)
        out_path = os.path.join(tmp_dir, f"patch_conc_{i}_{j}_{k}_{os.getpid()}_{int(time.time()*1000)}.npy")
        np.save(out_path, patch_concs, allow_pickle=False)
        result_queue.put((coord, out_path))

    # worker 退出信号
    result_queue.put(("__worker_exit__", gpu_id))
    return

# ---------------- CPU worker (modified to output concentrations only) ----------------
def cpu_worker_loop(task_queue: Queue, result_queue: Queue, prob_path, tissue_path, tmp_dir):
    prob_maps_mmap = np.load(prob_path, mmap_mode='r')
    tissue_mat = np.load(tissue_path)
    while True:
        task = task_queue.get()
        if task is None:
            break
        coord = task
        i,j,k,i_end,j_end,k_end = coord
        patch_prob = prob_maps_mmap[i:i_end, j:j_end, k:k_end, :]
        px, py, pz, _ = patch_prob.shape
        weights = patch_prob.reshape(-1, 4)
        kinetics_mix = np.tensordot(weights, tissue_mat, axes=([1],[0]))
        concs = kinetics_mix[:,:, T_IDX]
        patch_concs = concs.reshape(px, py, pz, 4).astype(np.float32)
        out_path = os.path.join(tmp_dir, f"patch_conc_{i}_{j}_{k}_cpu_{os.getpid()}.npy")
        np.save(out_path, patch_concs, allow_pickle=False)
        result_queue.put((coord, out_path))
    result_queue.put(("__worker_exit__","cpu"))
    return

# ---------------- Master: assemble concentrations ----------------
def run_master(t1w_path, seg_paths, output_dir, literature_data=None):

# 1. 准备目录
    os.makedirs(output_dir, exist_ok=True)

# 2. 加载T1w、分割图并归一化
    t1w_img = nib.load(t1w_path); t1w = t1w_img.get_fdata(); affine = t1w_img.affine
    seg_order = ['GM','WM','CSF','SKULL']
    seg_arrays = [nib.load(seg_paths[s]).get_fdata() for s in seg_order]
    prob_maps = np.stack(seg_arrays, axis=-1)
    prob_sum = prob_maps.sum(axis=-1, keepdims=True); prob_sum[prob_sum==0]=1.0
    prob_maps = prob_maps / prob_sum

# 3. 生成动力学曲线
    # generate tissue kinetics once in master
    t_eval = np.linspace(0, 80, 81) # 80个时间点
    tissue_curves = {}
    for tissue in seg_order:
        params = get_tissue_metabolism_params(tissue, literature_data)
        kinetics = generate_kinetics(t_eval, params) # 生成代谢物浓度随时间变化的曲线
        # if tissue == 'CSF':
        #     kinetics[:] = 0.0
        tissue_curves[tissue] = kinetics
        print(f"[DEBUG] {tissue} params: {params} ; kinetics[:,0:5] sample:\n{kinetics[:, :5]}")
    tissue_mat = np.stack([tissue_curves[t] for t in seg_order], axis=0)  # (4 tissues,4 mets,T)
    # 调用可视化函数，展示 4 种组织的代谢物浓度随时间变化的曲线
    plot_tissue_kinetics(tissue_curves, t_eval, t_line=T_IDX, out_png=os.path.join(output_dir, f'tissue_kinetics_t{T_IDX}.png'))
    # 根据曲线决定是不是要继续
    ask_continue()

# 4. 保存中间数据
    tmp_dir = WORKDIR_TMP or tempfile.mkdtemp(prefix="seg2kin_tmp_")
    print("Tempdir:", tmp_dir)
    # save large arrays for mmap access by workers
    # 分割概率图prob_maps & 动力学曲线tissue_mat
    prob_path = os.path.join(tmp_dir, "prob_maps.npy")
    tissue_path = os.path.join(tmp_dir, "tissue_mat.npy")
    np.save(prob_path, prob_maps, allow_pickle=False)
    np.save(tissue_path, tissue_mat, allow_pickle=False)

# 5. 将数据切分成patch
    # build patch list
    X,Y,Z = t1w.shape
    coords = []
    for i in range(0, X, STRIDE):
        for j in range(0, Y, STRIDE):
            for k in range(0, Z, STRIDE):
                i_end = min(i + PATCH_SIZE, X)
                j_end = min(j + PATCH_SIZE, Y)
                k_end = min(k + PATCH_SIZE, Z)
                coords.append((i,j,k,i_end,j_end,k_end))

    n_patches = len(coords)
    print("Total patches:", n_patches)

# 6. 启动并行计算任务
    # queues and workers
    task_queue = Queue(maxsize= n_patches + 10)
    result_queue = Queue()

    # detect GPUs
    gpu_list = []
    if USE_CUPY and cupy_available:
        try:
            import cupy as cp
            if GPU_DEVICE_LIST is None:
                ng = cp.cuda.runtime.getDeviceCount()
                gpu_list = list(range(ng))
            else:
                gpu_list = list(GPU_DEVICE_LIST)
        except Exception as e:
            print("CuPy detection failed, fallback to CPU. Error:", e)
            gpu_list = []
    else:
        gpu_list = []

    # start GPU workers
    gpu_workers = []
    for dev in gpu_list:
        p = Process(target=gpu_worker_loop, args=(dev, task_queue, result_queue, prob_path, tissue_path, tmp_dir, BATCH_VOX))
        p.start()
        gpu_workers.append(p)

    # start CPU workers if desired
    cpu_workers = []
    for _ in range(N_CPU_WORKERS):
        p = Process(target=cpu_worker_loop, args=(task_queue, result_queue, prob_path, tissue_path, tmp_dir))
        p.start()
        cpu_workers.append(p)

    # enqueue patches
    for coord in coords:
        task_queue.put(coord)
    for _ in gpu_workers:
        task_queue.put(None)
    for _ in cpu_workers:
        task_queue.put(None)

# 7. 汇总结果
    # prepare accumulation arrays for concentrations: (X,Y,Z,4)
    full_concs = np.zeros((X, Y, Z, 4), dtype=np.float32)
    counts = np.zeros((X, Y, Z), dtype=np.int32)

    received = 0
    pbar = tqdm(total=n_patches)
    worker_exit_signals = 0
    total_workers = len(gpu_workers) + len(cpu_workers)

    while received < n_patches or worker_exit_signals < total_workers:
        item = result_queue.get()
        if isinstance(item, tuple) and item[0] == "__worker_exit__":
            worker_exit_signals += 1
            continue
        coord, filepath = item
        i,j,k,i_end,j_end,k_end = coord
        patch_concs = np.load(filepath, mmap_mode=None)  # shape (px,py,pz,4)
        full_concs[i:i_end, j:j_end, k:k_end, :] += patch_concs
        counts[i:i_end, j:j_end, k:k_end] += 1
        received += 1
        pbar.update(1)
        try:
            os.remove(filepath)
        except Exception:
            pass

    pbar.close()

    # normalize overlapping contributions
    counts[counts==0] = 1
    full_concs = full_concs / counts[..., None]

# 8. 保存结果
    # save per-metabolite NIfTI files
    metabolites = ['Glc','Lac','Glx','Lipid']
    for m_idx, name in enumerate(metabolites):
        arr = full_concs[:,:,:, m_idx]
        nib.Nifti1Image(arr.astype(np.float32), affine).to_filename(os.path.join(output_dir, f'{name}_t{T_IDX}.nii'))
        low = zoom( arr, 0.1, order=3 )
        nib.Nifti1Image(low.astype(np.float32), affine).to_filename(os.path.join(output_dir, f'lowres_{name}_t{T_IDX}.nii'))


    # save total intensity map for convenience
    # intensity = np.sum(full_concs, axis=-1)
    # nib.Nifti1Image(intensity.astype(np.float32), affine).to_filename(os.path.join(output_dir, f'intensity_t{T_IDX}.nii'))

    # optional downsampled low-res
    # low = zoom(intensity, 0.1, order=3)
    # nib.Nifti1Image(low.astype(np.float32), affine).to_filename(os.path.join(output_dir,f'lowres_intensity_t{T_IDX}.nii'))

    print("Done. Results saved to:", output_dir)
    print("Temporary directory:", tmp_dir)

    # join workers
    for p in gpu_workers + cpu_workers:
        p.join(timeout=1)

# 9. 空间释放
    # 强制回收可能的 mmap 对象引用
    gc.collect()

    # 只在 tmp_dir 是自动创建时删除（如果用户指定 WORKDIR_TMP，保留以便调试）
    if WORKDIR_TMP is None:
        try:
            # 删除单个临时 npy（若存在）
            if os.path.exists(prob_path):
                os.remove(prob_path)
            if os.path.exists(tissue_path):
                os.remove(tissue_path)
            # 删除整个临时目录（会删除目录下残余文件）
            shutil.rmtree(tmp_dir)
            print("Temporary directory removed:", tmp_dir)
        except Exception as e:
            print("Failed to remove tmp_dir:", e)
    else:
        print("WORKDIR_TMP set by user; tmp_dir not removed for inspection:", tmp_dir)



# --------------------------- Entry point ---------------------------
if __name__ == '__main__':
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass

    # paths -- 使用你提供的路径
    t1w_path = r'D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\sub-03_T1w_ACPC.nii'
    seg_paths = {
        'GM': r'D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\segmentation\sub-03_T1w_ACPC_GM.nii',
        'WM': r'D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\segmentation\sub-03_T1w_ACPC_WM.nii',
        'CSF': r'D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\segmentation\sub-03_T1w_ACPC_CSF.nii',
        'SKULL': r'D:\LMC\projects\MRSI_SR_Dataprocess\data\sub-03\segmentation\sub-03_T1w_ACPC_SKULL.nii'
    }
    timestamp = time.strftime("%Y%m%d_%H%M")
    output_dir = os.path.join(OUTPUT_DIR, timestamp) # 输出文件夹路径
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Glc = 5.0 * (1 - np.exp(-0.05 * np.linspace(0, 80, 81)))
    # literature_data = {'t': np.linspace(0, 80, 81), 'Glc': Glc}
    literature_data = None

    run_master(t1w_path, seg_paths, output_dir, literature_data)


