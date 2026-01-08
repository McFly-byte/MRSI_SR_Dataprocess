#!/usr/bin/env python3
"""
12.3
根据T1w及4种组织分割掩膜，生成4种代谢物0-80分钟的HR-LR数据

build_MRSIdata_improved.py

可运行脚本：基于输入文件夹（包含 T1w 与 4 个组织掩膜）生成
0-80 min（每隔 5 min）逐体素代谢物浓度 HR / LR(N=4) 并保存中心切片图片。

特性：
- 自动匹配输入文件（通过文件名包含 GM/WM/CSF/SKULL 或 T1w）
- 生成并保存组织动力学（0-80 min），绘图（2x2）
- 按 patch/stride 分块计算，避免 OOM
- 支持 GPU（cupy）或 CPU 回退；worker 内按 batch 计算，避免产生 (N,4,T) 巨阵
- 使用 memmap 在磁盘上累积结果以减少内存占用
- 保存 HR/ LR nifti，修正 LR affine，保存中心切片 png（归一化为 1%-99% 百分位）
- 记录 run_config.json 和 run.log

用法示例：
    python build_MRSIdata_improved.py --input_dir /path/to/inputs --output_base ./output

"""

from __future__ import annotations
import os
import sys
import time
import json
import shutil
import logging
import argparse
import tempfile
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from scipy.integrate import solve_ivp
from multiprocessing import Process, Queue, set_start_method
from tqdm import tqdm
import math

# ----------------------- 默认参数（可在 CLI 覆盖） -----------------------
DEFAULTS = {
    'USE_CUPY': True,
    'GPU_DEVICE_LIST': None,      # None -> auto detect
    'PATCH_SIZE': 32,
    'STRIDE': 16,
    'BATCH_VOX': 4096,
    'DOWNSAMPLE_FACTOR': 4,
    'TIME_POINTS': list(range(0, 81, 5)),  # minutes
    'OUTPUT_BASE': 'output',
    'FIT_MODE': 'defaults',
    'WORKDIR_TMP': None,
    'N_CPU_WORKERS': 2,
    'QUEUE_MAXTASKS': 256,
}

# --------- 生理/动力学默认参数（单位：分钟） ---------
PLASMA_GLUCOSE_C0 = 5.0
PLASMA_GLUCOSE_K = 0.01  # per minute
F_BLOOD = 0.6
VOLUME_FRAC = 0.3
KM = 10.0

DEFAULT_PARAMS = {
    'GM':   [0.55, 0.15, 0.10, 0.01, 0.06, 0.07, 0.03, 0.01],
    'WM':   [0.35, 0.05, 0.05, 0.005, 0.05, 0.06, 0.03, 0.01],
    'CSF':  [0.03, 0.01, 0.02, 0.01, 0.001, 0.05, 0.03, 0.01],
    'SKULL':[0.0,  0.0,  0.0,  0.002, 0.05, 0.06, 0.03, 0.01]
}

MET_NAMES = ['Glc','Lac','Glx','Lipid']
TISSUES = ['GM','WM','CSF','SKULL']

# ----------------------- 日志 -----------------------
logger = logging.getLogger('build_MRSIdata')

# ----------------------- 动力学模型 -----------------------
def metabolic_model(t, y, V_max, V_lac, V_glx, V_lipid,
                    k_g, k_lac, k_glx, k_lipid):
    # t in minutes
    Cp = PLASMA_GLUCOSE_C0 * np.exp(-PLASMA_GLUCOSE_K * t)
    Glc, Lac, Glx, Lipid = y
    f, v, k_m = F_BLOOD, VOLUME_FRAC, KM
    exchange = k_g * (Cp - Glc / v)
    uptake_into_tissue = f * V_max * Cp / (f * v * k_m + Cp)
    dGlc_dt = exchange + uptake_into_tissue
    dLac_dt = f * V_lac * Cp / (f * v * k_m + Cp) - k_lac * Lac
    dGlx_dt = f * V_glx * Cp / (f * v * k_m + Cp) - k_glx * Glx
    lipid_prod = f * V_lipid * Cp / (f * v * (k_m + 1.0) + Cp)
    dLipid_dt = lipid_prod - k_lipid * Lipid
    return [dGlc_dt, dLac_dt, dGlx_dt, dLipid_dt]


def generate_kinetics(t_eval: np.ndarray, params):
    y0 = [0.0,0.0,0.0,0.0]
    sol = solve_ivp(metabolic_model, (float(t_eval[0]), float(t_eval[-1])), y0,
                    t_eval=t_eval, args=tuple(params), rtol=1e-6, atol=1e-9)
    return np.clip(sol.y, 0.0, None)  # shape (4, len(t_eval))


# ----------------------- 绘图 -----------------------
def plot_tissue_kinetics(tissue_curves: dict, t_eval: np.ndarray, out_png: str):
    import matplotlib.pyplot as plt
    mets = MET_NAMES
    colors = ['tab:blue','tab:orange','tab:green','tab:red']
    fig, axes = plt.subplots(2,2,figsize=(10,7),sharey=True)
    axes = axes.flatten()
    for idx,(tissue,curve) in enumerate(tissue_curves.items()):
        ax = axes[idx]
        for m_i,m in enumerate(mets):
            ax.plot(t_eval, curve[m_i,:], label=m, color=colors[m_i], lw=1.6)
        ax.set_title(tissue); ax.grid(True,alpha=0.3)
        if idx==0: ax.legend()
        ax.set_ylabel("conc (a.u.)")
        ax.set_xlabel("time (min)")
    for i in range(len(tissue_curves), len(axes)):
        fig.delaxes(axes[i])
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()
    logger.info(f"Saved kinetics figure: %s", out_png)


# ----------------------- Affine 缩放（下采样） -----------------------
def scaled_affine(affine: np.ndarray, scale: float) -> np.ndarray:
    # scale: e.g. 4 means voxel size become 4x larger
    new_aff = affine.copy()
    # assume affine[:3,:3] encodes voxel scaling and rotation; scale voxel sizes
    new_aff[:3,:3] = affine[:3,:3] * scale
    return new_aff


# ----------------------- PNG 保存（中心切片并归一化） -----------------------
def save_center_slice_png(arr: np.ndarray, out_png: str, title: str = ""):
    import matplotlib.pyplot as plt
    zc = arr.shape[2] // 2
    slice_data = arr[:,:,zc]
    # percentile normalization to avoid all-black
    vmin = np.percentile(slice_data, 1)
    vmax = np.percentile(slice_data, 99)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    norm = (slice_data - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)
    plt.figure(figsize=(5,5))
    plt.imshow(np.flipud(norm.T), origin='lower', cmap='inferno', vmin=0, vmax=1)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()


# ----------------------- Worker: CPU 计算（按 batch） -----------------------
def cpu_worker_loop(task_q: Queue, res_q: Queue, prob_path: str, tissue_path: str, tmp_dir: str, time_idx: int, BATCH_VOX: int):
    try:
        prob_maps = np.load(prob_path, mmap_mode='r')
        tissue_mat = np.load(tissue_path, mmap_mode='r')  # (4 tissues, 4 mets, T)
        t_slice = tissue_mat[:, :, time_idx]  # (4,4)
    except Exception as e:
        res_q.put(('__worker_error__', str(e)))
        return

    while True:
        coord = task_q.get()
        if coord is None:
            break
        i,j,k,i_end,j_end,k_end = coord
        patch_prob = prob_maps[i:i_end, j:j_end, k:k_end, :]
        px,py,pz,_ = patch_prob.shape
        N = px*py*pz
        if N == 0:
            out_path = os.path.join(tmp_dir, f"patch_{i}_{j}_{k}_cpu_{os.getpid()}.npy")
            np.save(out_path, np.zeros((px,py,pz,4), dtype=np.float32), allow_pickle=False)
            res_q.put((coord, out_path)); continue
        weights = patch_prob.reshape(-1,4).astype(np.float64)
        out_vals = np.empty((N,4), dtype=np.float32)
        for s in range(0, N, BATCH_VOX):
            e = min(s+BATCH_VOX, N)
            out_vals[s:e] = weights[s:e].dot(t_slice)  # (batch,4)
        patch_concs = out_vals.reshape((px,py,pz,4))
        out_path = os.path.join(tmp_dir, f"patch_{i}_{j}_{k}_cpu_{os.getpid()}_{int(time.time()*1000)}.npy")
        np.save(out_path, patch_concs, allow_pickle=False)
        res_q.put((coord, out_path))

    res_q.put(('__exit__', 'cpu'))
    return


# ----------------------- Worker: GPU 计算（可选） -----------------------
def gpu_worker_loop(gpu_id: int, task_q: Queue, res_q: Queue, prob_path: str, tissue_path: str, tmp_dir: str, time_idx: int, BATCH_VOX: int):
    try:
        import cupy as cp
        cp.cuda.Device(gpu_id).use()
    except Exception as e:
        res_q.put(('__worker_error__', f'cupy init failed: {e}'))
        return
    # load small arrays as memmap for reading slices on CPU and moving to GPU by batch
    prob_maps = np.load(prob_path, mmap_mode='r')
    tissue_mat = np.load(tissue_path, mmap_mode='r')
    t_slice = tissue_mat[:, :, time_idx]  # (4,4)
    # convert t_slice to gpu once
    t_slice_gpu = cp.asarray(t_slice.astype(np.float32))

    while True:
        coord = task_q.get()
        if coord is None:
            break
        i,j,k,i_end,j_end,k_end = coord
        patch_prob = prob_maps[i:i_end, j:j_end, k:k_end, :]
        px,py,pz,_ = patch_prob.shape
        N = px*py*pz
        if N == 0:
            out_path = os.path.join(tmp_dir, f"patch_{i}_{j}_{k}_gpu{gpu_id}.npy")
            np.save(out_path, np.zeros((px,py,pz,4), dtype=np.float32), allow_pickle=False)
            res_q.put((coord, out_path)); continue
        weights = patch_prob.reshape(-1,4).astype(np.float32)
        out_vals = np.empty((N,4), dtype=np.float32)
        for s in range(0, N, BATCH_VOX):
            e = min(s+BATCH_VOX, N)
            w_batch = cp.asarray(weights[s:e])              # host->gpu
            o_batch = w_batch.dot(t_slice_gpu)              # (batch,4) on GPU
            out_vals[s:e] = cp.asnumpy(o_batch)
            del w_batch, o_batch; cp.get_default_memory_pool().free_all_blocks()
        patch_concs = out_vals.reshape((px,py,pz,4))
        out_path = os.path.join(tmp_dir, f"patch_{i}_{j}_{k}_gpu{gpu_id}_{int(time.time()*1000)}.npy")
        np.save(out_path, patch_concs, allow_pickle=False)
        res_q.put((coord, out_path))

    res_q.put(('__exit__', f'gpu{gpu_id}'))
    return


# ----------------------- 主流程 run() -----------------------
def run(input_dir: str, cfg: dict):
    # 1. prepare output dir & logging
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    out_dir_base = os.path.join(cfg['OUTPUT_BASE'], timestamp)
    os.makedirs(out_dir_base, exist_ok=True)
    log_path = os.path.join(out_dir_base, 'run.log')
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s: %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)])
    logger.info('Run output: %s', out_dir_base)
    # save config
    with open(os.path.join(out_dir_base, 'run_config.json'), 'w') as fh:
        json.dump(cfg, fh, indent=2)

    # 2. scan input files
    nii_files = [os.path.join(input_dir,f) for f in os.listdir(input_dir) if f.lower().endswith('.nii') or f.lower().endswith('.nii.gz')]
    if not nii_files:
        logger.error('No nii files found in %s', input_dir); return
    seg_paths = {}
    t1w_path = None
    for f in nii_files:
        name = os.path.basename(f).lower()
        if 'gm' in name and 'seg' in name or 'gm.nii' in name or 'gm_' in name or '_gm' in name:
            seg_paths['GM'] = f
        elif 'wm' in name and ('seg' in name or 'wm.nii' in name or 'wm_' in name or '_wm' in name):
            seg_paths['WM'] = f
        elif 'csf' in name:
            seg_paths['CSF'] = f
        elif 'skull' in name:
            seg_paths['SKULL'] = f
        elif 't1' in name or 't1w' in name:
            t1w_path = f
    # fallback heuristics: if some tissue not found, try contains substrings
    for tissue in TISSUES:
        if tissue not in seg_paths:
            for f in nii_files:
                if tissue.lower() in os.path.basename(f).lower():
                    seg_paths[tissue] = f; break
    # find T1w if still None
    if t1w_path is None:
        # choose first file that is not a tissue
        for f in nii_files:
            b = os.path.basename(f).lower()
            if not any(t.lower() in b for t in TISSUES):
                t1w_path = f; break
    if t1w_path is None or len(seg_paths) != 4:
        logger.error('Input parsing failed. found t1w=%s, segs=%s', t1w_path, seg_paths); return
    logger.info('T1w: %s', t1w_path)
    for t in TISSUES:
        logger.info('Seg %s: %s', t, seg_paths[t])

    # 3. load t1 and seg maps
    t1_img = nib.load(t1w_path); affine = t1_img.affine
    seg_arrays = []
    for s in TISSUES:
        arr = nib.load(seg_paths[s]).get_fdata()
        seg_arrays.append(arr)
    prob_maps = np.stack(seg_arrays, axis=-1).astype(np.float32)
    # normalize per-voxel
    prob_sum = prob_maps.sum(axis=-1, keepdims=True)
    prob_sum[prob_sum == 0.0] = 1.0
    prob_maps = prob_maps / prob_sum

    X,Y,Z = prob_maps.shape[:3]
    logger.info('Volume shape: %s', (X,Y,Z))

    # 4. generate kinetics
    t_eval = np.linspace(0.0, 80.0, 81)  # minutes
    tissue_curves = {}
    for tissue in TISSUES:
        logger.info('Generating kinetics for %s', tissue)
        tissue_curves[tissue] = generate_kinetics(t_eval, DEFAULT_PARAMS[tissue])
    kin_png = os.path.join(out_dir_base, 'tissue_kinetics.png')
    plot_tissue_kinetics(tissue_curves, t_eval, kin_png)
    # save tissue_mat (4 tissues, 4 mets, T)
    tissue_mat = np.stack([tissue_curves[t] for t in TISSUES], axis=0)

    # 5. save intermediate arrays to tmp_dir for mmap reading by workers
    tmp_dir = cfg['WORKDIR_TMP'] or os.path.join(out_dir_base, 'tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    prob_path = os.path.join(tmp_dir, 'prob_maps.npy')
    tissue_path = os.path.join(tmp_dir, 'tissue_mat.npy')
    np.save(prob_path, prob_maps, allow_pickle=False)
    np.save(tissue_path, tissue_mat, allow_pickle=False)
    logger.info('Saved prob_maps and tissue_mat to tmp dir: %s', tmp_dir)

    # 6. build patch coords
    PATCH_SIZE = cfg['PATCH_SIZE']; STRIDE = cfg['STRIDE']
    coords = []
    for i in range(0, X, STRIDE):
        for j in range(0, Y, STRIDE):
            for k in range(0, Z, STRIDE):
                i_end = min(i+PATCH_SIZE, X); j_end = min(j+PATCH_SIZE, Y); k_end = min(k+PATCH_SIZE, Z)
                coords.append((i,j,k,i_end,j_end,k_end))
    logger.info('Total patches: %d', len(coords))

    # detect GPUs
    gpu_list = []
    if cfg['USE_CUPY']:
        try:
            import cupy as cp
            ng = cp.cuda.runtime.getDeviceCount()
            gpu_list = list(range(ng)) if cfg['GPU_DEVICE_LIST'] is None else cfg['GPU_DEVICE_LIST']
            logger.info('Detected GPUs: %s', gpu_list)
        except Exception as e:
            logger.warning('CuPy unavailable or failed to init: %s', e)
            gpu_list = []

    # 7. iterate time points
    for t_min in cfg['TIME_POINTS']:
        logger.info('Processing time point %d min', t_min)
        # robust index selection
        time_idx = int(np.argmin(np.abs(t_eval - float(t_min))))
        hr_dir = os.path.join(out_dir_base, 'HR', f'{t_min}min')
        lr_dir = os.path.join(out_dir_base, 'LR', f'{t_min}min')
        os.makedirs(hr_dir, exist_ok=True); os.makedirs(lr_dir, exist_ok=True)

        # prepare memmap accumulator (write-once per time point)
        full_concs_path = os.path.join(hr_dir, 'full_concs.dat')
        counts_path = os.path.join(hr_dir, 'counts.dat')
        full_concs = np.memmap(full_concs_path, dtype=np.float32, mode='w+', shape=(X,Y,Z,4))
        counts = np.memmap(counts_path, dtype=np.int32, mode='w+', shape=(X,Y,Z))
        full_concs[:] = 0.0; counts[:] = 0

        # setup queues and workers
        task_q = Queue(maxsize=min(cfg['QUEUE_MAXTASKS'], max(8, len(coords)//4)))
        res_q = Queue()
        workers = []
        # start GPU workers if available
        if gpu_list:
            for dev in gpu_list:
                p = Process(target=gpu_worker_loop, args=(dev, task_q, res_q, prob_path, tissue_path, tmp_dir, time_idx, cfg['BATCH_VOX']))
                p.start(); workers.append(p)
        # always start some cpu workers as fallback / to increase throughput
        n_cpu = max(1, cfg['N_CPU_WORKERS'])
        for _ in range(n_cpu):
            p = Process(target=cpu_worker_loop, args=(task_q, res_q, prob_path, tissue_path, tmp_dir, time_idx, cfg['BATCH_VOX']))
            p.start(); workers.append(p)

        # enqueue tasks
        for coord in coords:
            task_q.put(coord)
        # send termination
        for _ in workers:
            task_q.put(None)

        # receive and accumulate
        received = 0; worker_exit = 0; total_workers = len(workers)
        pbar = tqdm(total=len(coords), desc=f't={t_min}min')
        while received < len(coords) or worker_exit < total_workers:
            item = res_q.get()
            if isinstance(item, tuple) and item[0] == '__exit__':
                worker_exit += 1; continue
            if isinstance(item, tuple) and item[0] == '__worker_error__':
                logger.error('Worker error: %s', item[1]); worker_exit += 1; continue
            coord, fpath = item
            try:
                patch = np.load(fpath, mmap_mode=None)
                i,j,k,i_end,j_end,k_end = coord
                full_concs[i:i_end, j:j_end, k:k_end, :] += patch
                counts[i:i_end, j:j_end, k:k_end] += 1
                received += 1; pbar.update(1)
            except Exception as e:
                logger.exception('Failed process patch %s: %s', fpath, e)
            finally:
                try:
                    os.remove(fpath)
                except Exception:
                    pass
        pbar.close()

        # normalize and save per-metabolite nifti + center png + LR
        counts[counts == 0] = 1
        full_concs[:] = full_concs[:] / counts[..., None]
        for m_i, name in enumerate(MET_NAMES):
            arr = np.asarray(full_concs[:,:,:,m_i])
            # save HR nifti
            nib.Nifti1Image(arr.astype(np.float32), affine).to_filename(os.path.join(hr_dir, f'{name}.nii'))
            save_center_slice_png(arr, os.path.join(hr_dir, f'{name}.png'), title=f'{name} HR {t_min} min')
            # downsample
            low = zoom(arr, 1.0 / cfg['DOWNSAMPLE_FACTOR'], order=3)
            new_aff = scaled_affine(affine, cfg['DOWNSAMPLE_FACTOR'])
            nib.Nifti1Image(low.astype(np.float32), new_aff).to_filename(os.path.join(lr_dir, f'{name}.nii'))
            save_center_slice_png(low, os.path.join(lr_dir, f'{name}.png'), title=f'{name} LR {t_min} min')

        # join workers
        for p in workers:
            p.join(timeout=2)
        # flush memmap to disk
        del full_concs; del counts
        logger.info('Finished time point %d min, results in %s', t_min, hr_dir)

    # cleanup tmp
    try:
        if cfg['WORKDIR_TMP'] is None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.info('Removed tmp dir %s', tmp_dir)
        else:
            logger.info('WORKDIR_TMP set; tmp_dir preserved: %s', tmp_dir)
    except Exception as e:
        logger.warning('Failed to remove tmp dir: %s', e)

    logger.info('All time points processed. Output base: %s', out_dir_base)
    return


# ----------------------- CLI -----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--output_base', default=DEFAULTS['OUTPUT_BASE'])
    p.add_argument('--patch_size', type=int, default=DEFAULTS['PATCH_SIZE'])
    p.add_argument('--stride', type=int, default=DEFAULTS['STRIDE'])
    p.add_argument('--batch_vox', type=int, default=DEFAULTS['BATCH_VOX'])
    p.add_argument('--downsample', type=int, default=DEFAULTS['DOWNSAMPLE_FACTOR'])
    p.add_argument('--use_cupy', action='store_true')
    p.add_argument('--no_gpu', action='store_true')
    p.add_argument('--n_cpu_workers', type=int, default=DEFAULTS['N_CPU_WORKERS'])
    p.add_argument('--time_points', nargs='*', type=int, default=DEFAULTS['TIME_POINTS'])
    p.add_argument('--workdir_tmp', default=DEFAULTS['WORKDIR_TMP'])
    return p.parse_args()


if __name__ == '__main__':
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass
    args = parse_args()
    cfg = {
        'USE_CUPY': args.use_cupy and not args.no_gpu,
        'GPU_DEVICE_LIST': None,
        'PATCH_SIZE': args.patch_size,
        'STRIDE': args.stride,
        'BATCH_VOX': args.batch_vox,
        'DOWNSAMPLE_FACTOR': args.downsample,
        'TIME_POINTS': args.time_points,
        'OUTPUT_BASE': args.output_base,
        'FIT_MODE': DEFAULTS['FIT_MODE'],
        'WORKDIR_TMP': args.workdir_tmp,
        'N_CPU_WORKERS': args.n_cpu_workers,
        'QUEUE_MAXTASKS': DEFAULTS['QUEUE_MAXTASKS'],
    }
    run(args.input_dir, cfg)
