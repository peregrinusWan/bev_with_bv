#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""相机内参标定的重投影误差（RMS）统计与汇报素材生成。

用法
----
    python Tools\calib_report.py
    python Tools\calib_report.py --bw 7 --bh 5 --out calib_report

做的事
------
1. 用"已经部署"的 K/D（SurroundBirdEyeView/data/<dir>/camera_<dir>_K/D.npy）逐张
   重投影该相机的所有标定图，统计每个角点的像素误差；
2. 输出 CSV + Markdown 表格（可直接贴进 PPT）；
3. 输出三张图：RMS 汇总、角点覆盖范围、去畸变前后对比。

误差定义
--------
    e_i = || p_i(检测) - p_i(重投影) ||        单位：像素
    RMS = sqrt( (1/N) * Σ e_i^2 )             N = 总角点数
    Mean = (1/N) * Σ e_i
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 方向 -> 标定图目录（相对仓库根目录）
DEFAULT_MAP = {
    'front': os.path.join('Tools', 'collect_data', 'camera01'),
    'left': os.path.join('Tools', 'collect_data', 'camera02'),
    'back': os.path.join('Tools', 'collect_data', 'camera03'),
    'right': os.path.join('Tools', 'collect_data', 'camera04'),
}
DIRS = ['front', 'left', 'back', 'right']
CN = {'front': '前视', 'left': '左视', 'back': '后视', 'right': '右视'}


def find_corners(gray, bw, bh, subpix=5):
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    ok, pts = cv2.findChessboardCorners(gray, (bw, bh), flags)
    if not ok:
        return None
    pts = cv2.cornerSubPix(
        gray, pts, (subpix, subpix), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return pts.reshape(-1, 2)


def board_object_points(bw, bh, square):
    obj = np.zeros((bw * bh, 3), np.float64)
    obj[:, :2] = np.mgrid[0:bw, 0:bh].T.reshape(-1, 2) * square
    return obj


def fisheye_project(obj, rvec, tvec, K, D):
    """按 OpenCV 鱼眼模型把三维点投影到像素坐标。"""
    R, _ = cv2.Rodrigues(rvec)
    X = (R @ obj.T).T + tvec.reshape(1, 3)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(r, z)
    k = D.ravel()
    theta_d = theta * (1 + k[0] * theta ** 2 + k[1] * theta ** 4
                       + k[2] * theta ** 6 + k[3] * theta ** 8)
    scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 1.0)
    xd, yd = x * scale, y * scale
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=1)


def eval_camera(name, img_dir, bw, bh, square):
    """按仓库相同的两段式流程重标一次，用返回的位姿逐帧重投影。"""
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    obj = board_object_points(bw, bh, square).reshape(-1, 1, 3)
    op, ip, used, size = [], [], [], None
    for fn in files:
        img = cv2.imread(os.path.join(img_dir, fn))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pts = find_corners(gray, bw, bh)
        if pts is None:
            continue
        op.append(obj.astype(np.float64))
        ip.append(pts.reshape(-1, 1, 2).astype(np.float64))
        used.append(fn)
        size = (img.shape[1], img.shape[0])
    if len(op) < 6:
        return None

    flags = cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
    K, D = np.eye(3), np.zeros((4, 1))
    cv2.fisheye.calibrate(op, ip, size, K, D, flags=flags, criteria=crit)
    K2, D2 = K.copy(), D.copy()
    crit2 = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1e-6)
    ret, K2, D2, rvecs, tvecs = cv2.fisheye.calibrate(
        op, ip, size, K2, D2,
        flags=flags | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS, criteria=crit2)

    rows, all_err, all_pts = [], [], []
    for i, fn in enumerate(used):
        proj = fisheye_project(obj.reshape(-1, 3), rvecs[i], tvecs[i], K2, D2)
        e = np.linalg.norm(ip[i].reshape(-1, 2) - proj, axis=1)
        rows.append(dict(file=fn, ok=True, mean=float(e.mean()),
                         rms=float(np.sqrt((e ** 2).mean())), max=float(e.max())))
        all_err.append(e)
        all_pts.append(ip[i].reshape(-1, 2))
    e_all = np.concatenate(all_err)
    return dict(name=name, K=K2, D=D2, n_img=len(rows), n_corner=len(e_all),
                rms=float(ret), rms_direct=float(np.sqrt((e_all ** 2).mean())),
                mean=float(e_all.mean()),
                p95=float(np.percentile(e_all, 95)), max=float(e_all.max()),
                rows=rows, err=e_all, pts=np.concatenate(all_pts), size=size)


def eval_camera_saved(name, img_dir, K, D, bw, bh, square):
    """固定已部署的 K/D，逐帧解位姿，作为独立交叉验证。"""
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    obj = board_object_points(bw, bh, square)
    errs = []
    for fn in files:
        img = cv2.imread(os.path.join(img_dir, fn))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pts = find_corners(gray, bw, bh)
        if pts is None:
            continue
        und = cv2.fisheye.undistortPoints(
            pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, und, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj = fisheye_project(obj, rvec, tvec, K, D)
        errs.append(np.linalg.norm(pts - proj, axis=1))
    if not errs:
        return None
    e = np.concatenate(errs)
    return float(np.sqrt((e ** 2).mean()))


def md_table(results):
    lines = ['| 相机 | fx | fy | cx | cy | k1 | k2 | k3 | k4 | 图像数 | 角点数 | RMS(px) | 平均(px) | 最大(px) |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        K, D = r['K'], r['D'].ravel()
        lines.append('| {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} '
                     '| {} | {} | **{:.3f}** | {:.3f} | {:.2f} |'.format(
                         CN[r['name']], K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                         D[0], D[1], D[2], D[3],
                         r['n_img'], r['n_corner'], r['rms'], r['mean'], r['max']))
    return '\n'.join(lines)


def plot_figs(results, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # ---- 图1：RMS 汇总 + 分布 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    names = [CN[r['name']] for r in results]
    vals = [r['rms'] for r in results]
    bars = ax.bar(names, vals, color='#4C78A8', width=0.55, zorder=2)
    for i, r in enumerate(results):
        vr = [x['rms'] for x in r['rows']]
        ax.scatter(np.full(len(vr), i) + np.random.uniform(-0.12, 0.12, len(vr)),
                   vr, s=18, color='#F58518', alpha=0.75, zorder=3,
                   label='单张图像' if i == 0 else None)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, '%.3f' % v,
                ha='center', va='bottom', fontsize=10)
    ax.axhline(1.0, color='#D62728', ls='--', lw=1, label='1 px 警戒线')
    ax.set_ylabel('重投影误差 RMS (px)')
    ax.set_title('四路相机内参标定精度')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_ylim(0, max(max(vals) * 1.6, 1.2))

    ax = axes[1]
    ax.hist(np.concatenate([r['err'] for r in results]), bins=60,
            color='#54A24B', alpha=0.85)
    ax.set_xlabel('单个角点重投影误差 (px)')
    ax.set_ylabel('角点数量')
    ax.set_title('全部角点误差分布')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(outdir, 'fig_rms.png')
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    # ---- 图2：角点覆盖 ----
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, r in zip(axes, results):
        w, h = r['size']
        ax.scatter(r['pts'][:, 0], r['pts'][:, 1], s=3, color='#E45756', alpha=0.5)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_title('%s (%d 张)' % (CN[r['name']], r['n_img']), fontsize=10)
        ax.set_aspect('equal')
        ax.grid(alpha=0.2, lw=0.4)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    p2 = os.path.join(outdir, 'fig_coverage.png')
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    return p1, p2


def undistort_fig(cam_dirs, outdir, scale=0.5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(len(cam_dirs), 2, figsize=(9, 3.4 * len(cam_dirs)))
    for row, (name, d) in enumerate(cam_dirs.items()):
        kp = os.path.join(ROOT, 'SurroundBirdEyeView', 'data', d, 'camera_%s_K.npy' % d)
        dp = os.path.join(ROOT, 'SurroundBirdEyeView', 'data', d, 'camera_%s_D.npy' % d)
        K, D = np.load(kp), np.load(dp)
        files = sorted(f for f in os.listdir(os.path.join(ROOT, DEFAULT_MAP[d]))
                       if f.lower().endswith('.jpg'))
        img = cv2.imread(os.path.join(ROOT, DEFAULT_MAP[d], files[len(files) // 2]))
        h, w = img.shape[:2]
        newK = K.copy()
        newK[0, 0] *= 1.0
        newK[1, 1] *= 1.0
        newK[0, 2] = w / 2.0
        newK[1, 2] = h / 2.0
        mx, my = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
        und = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        for col, (im, ttl) in enumerate([(img, '原图（鱼眼畸变）'),
                                         (und, '去畸变后')]):
            ax = axes[row][col]
            ax.imshow(cv2.cvtColor(cv2.resize(im, None, fx=scale, fy=scale),
                                   cv2.COLOR_BGR2RGB))
            ax.set_title('%s %s' % (CN[name], ttl), fontsize=10)
            ax.axis('off')
    fig.tight_layout()
    p = os.path.join(outdir, 'fig_undistort.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description='内参标定误差统计 / 汇报素材')
    ap.add_argument('--bw', type=int, default=7)
    ap.add_argument('--bh', type=int, default=5)
    ap.add_argument('--square', type=float, default=32.8, help='格子边长 mm（不影响误差，只影响尺度）')
    ap.add_argument('--out', default=os.path.join(ROOT, 'calib_report'))
    ap.add_argument('--map', default='',
                    help='覆盖图像目录，如 front=Tools\\\\collect_data\\\\camera01,left=...')
    ap.add_argument('--no-fig', action='store_true')
    args = ap.parse_args()

    mapping = dict(DEFAULT_MAP)
    if args.map:
        for kv in args.map.split(','):
            k, v = kv.split('=', 1)
            mapping[k.strip()] = v.strip()

    os.makedirs(args.out, exist_ok=True)
    results = []
    for name in DIRS:
        kp = os.path.join(ROOT, 'SurroundBirdEyeView', 'data', name,
                          'camera_%s_K.npy' % name)
        dp = os.path.join(ROOT, 'SurroundBirdEyeView', 'data', name,
                          'camera_%s_D.npy' % name)
        if not (os.path.exists(kp) and os.path.exists(dp)):
            print('[skip] %s 缺少 K/D' % name)
            continue
        K, D = np.load(kp), np.load(dp)
        img_dir = mapping[name]
        if not os.path.isabs(img_dir):
            img_dir = os.path.join(ROOT, img_dir)
        if not os.path.isdir(img_dir):
            print('[skip] %s 图像目录不存在: %s' % (name, img_dir))
            continue
        r = eval_camera(name, img_dir, args.bw, args.bh, args.square)
        if r is None:
            print('[skip] %s 一张也没检出' % name)
            continue
        cross = eval_camera_saved(name, img_dir, K, D, args.bw, args.bh, args.square)
        r['cross'] = cross
        r['dK'] = (abs(r['K'][0, 0] - K[0, 0]) + abs(r['K'][1, 1] - K[1, 1])
                   + abs(r['K'][0, 2] - K[0, 2]) + abs(r['K'][1, 2] - K[1, 2]))
        results.append(r)
        print('[%s] %d 张 %d 角点  RMS=%.3f (交叉验证 %.3f)  mean=%.3f  max=%.2f  |ΔK|=%.2f px'
              % (CN[name], r['n_img'], r['n_corner'], r['rms'], cross or -1,
                 r['mean'], r['max'], r['dK']))

    if not results:
        raise SystemExit('没有可统计的相机')

    # CSV（逐张）
    csv_path = os.path.join(args.out, 'per_view_error.csv')
    with open(csv_path, 'w', encoding='utf-8-sig') as f:
        f.write('camera,image,mean_px,rms_px,max_px\n')
        for r in results:
            for row in r['rows']:
                f.write('%s,%s,%.4f,%.4f,%.4f\n' % (
                    r['name'], row['file'], row['mean'], row['rms'], row['max']))

    md = md_table(results)
    with open(os.path.join(args.out, 'calib_summary.md'), 'w', encoding='utf-8') as f:
        f.write('# 内参标定结果\n\n' + md + '\n\n')
        f.write('> RMS = sqrt(Σ‖e‖²/N)，单位像素；N 为参与统计的全部角点数。\n')
    print('\n' + md)

    total_n = sum(r['n_corner'] for r in results)
    total_rms = np.sqrt(sum(r['err'].__pow__(2).sum() for r in results) / total_n)
    print('\n四路合计: %d 个角点, 总体 RMS = %.3f px' % (total_n, total_rms))

    if not args.no_fig:
        p1, p2 = plot_figs(results, args.out)
        p3 = undistort_fig(
            {n: n for n in DIRS if any(r['name'] == n for r in results)}, args.out)
        print('图: %s\n    %s\n    %s' % (p1, p2, p3))
    print('CSV: %s' % csv_path)


if __name__ == '__main__':
    main()
