#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成组会汇报素材文件夹 1203/。

只做两件事：
  1. 把已经跑出来的结果图/表搬到 1203/ 下，按汇报顺序分好组（不重跑标定）；
  2. 补画 4 张"外参 H 合理性"的汇总图 + 1 张流程图 + 1 张性能图。

数据来源：
  bev_runs/_h_checks.json   四路 H 的近/远判据、角点残差、棋盘格实测尺寸
  bev_runs/_perf.json       实时链路的耗时分解
  calib_report/calib_summary.md   四路内参结果

用法：
  python Tools/make_report_1203.py
"""
import os
import sys
import csv
import json
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, '1203')

VIEWS = ['front', 'back', 'left', 'right']
CN = {'front': '前视', 'back': '后视', 'left': '左视', 'right': '右视'}

# 实物尺寸：7x5 内角点 -> 8 列 x 6 行格子，格距 32.8 mm
SQUARE = 32.8
PHYS_W = 6 * SQUARE   # 6 个格距（7 个内角点）
PHYS_H = 4 * SQUARE   # 4 个格距（5 个内角点）


def rel(*parts):
    return os.path.join(REPO, *parts)


def ensure(*parts):
    p = os.path.join(OUT, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def copy(src, dst_dir, name=None, as_jpg=None, quality=92):
    """复制文件；as_jpg=True 时用 OpenCV 转成 jpg 以减小体积。"""
    import cv2
    if not os.path.exists(src):
        print('  [跳过] 缺文件 %s' % src)
        return None, None
    name = name or os.path.basename(src)
    if as_jpg:
        dst = os.path.join(dst_dir, os.path.splitext(name)[0] + '.jpg')
        img = cv2.imread(src)
        if img is None:
            shutil.copy2(src, dst)
        else:
            cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        dst = os.path.join(dst_dir, name)
        shutil.copy2(src, dst)
    return dst, os.path.relpath(dst, OUT).replace('\\', '/')


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def parse_intrinsic():
    """从 calib_report/calib_summary.md 解析内参表。"""
    path = rel('calib_report', 'calib_summary.md')
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('|') or line.startswith('|---') or '相机' in line:
                continue
            cells = [c.strip().replace('*', '') for c in line.strip('|').split('|')]
            if len(cells) < 14:
                continue
            rows.append({
                'view': cells[0], 'fx': float(cells[1]), 'fy': float(cells[2]),
                'cx': float(cells[3]), 'cy': float(cells[4]),
                'k1': float(cells[5]), 'k2': float(cells[6]),
                'k3': float(cells[7]), 'k4': float(cells[8]),
                'n_img': int(cells[9]), 'n_pt': int(cells[10]),
                'rms': float(cells[11]), 'mean': float(cells[12]), 'max': float(cells[13]),
            })
    return rows


# ----------------------------------------------------------------------------- 图表
def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                                   'DejaVu Sans']
    rcParams['axes.unicode_minus'] = False
    rcParams['figure.dpi'] = 120
    rcParams['savefig.dpi'] = 200
    rcParams['axes.edgecolor'] = '#666666'
    return plt


BLUE = '#4C78A8'
ORANGE = '#F58518'
RED = '#D62728'
GREEN = '#54A24B'
GREY = '#9E9E9E'


def fig_pipeline(plt, dirname):
    """标定与出图链路。"""
    steps = [
        ('图像采集', 'collect.py\n4 路各 33~35 张', BLUE),
        ('内参标定', 'intrinsicCalib.py\nK / D + 重投影误差', BLUE),
        ('去畸变', 'undistort.py\n-> 2560x1920 针孔图', ORANGE),
        ('俯拍画布', 'prep_overhead.py\n2300 mm -> 1400 px', ORANGE),
        ('外参 H', 'run_extrinsic.py\n棋盘格 -> 单应矩阵', GREEN),
        ('鸟瞰图', 'surroundBEV.py\n4 路融合 + 填盲区', GREEN),
        ('实时 BEV', 'bev_realtime.py\n4 线程 + 30 fps', GREEN),
    ]
    fig, ax = plt.subplots(figsize=(13.2, 3.4))
    ax.set_xlim(0, len(steps) * 2.0)
    ax.set_ylim(0, 2.0)
    ax.axis('off')
    for i, (title, sub, color) in enumerate(steps):
        x = 0.15 + i * 2.0
        ax.add_patch(plt.Rectangle((x, 0.55), 1.62, 1.0, facecolor=color, alpha=0.14,
                                   edgecolor=color, linewidth=1.8))
        ax.text(x + 0.81, 1.22, title, ha='center', va='center', fontsize=12.5, weight='bold')
        ax.text(x + 0.81, 0.84, sub, ha='center', va='center', fontsize=8.6, color='#444444')
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + 2.02, 1.05), xytext=(x + 1.70, 1.05),
                        arrowprops=dict(arrowstyle='-|>', color='#888888', lw=1.6))
    ax.text(0.15, 0.18, '蓝 = 相机自身参数（内参）     橙 = 尺度/画布（外参的前置）     '
            '绿 = 单应矩阵与实时链路',
            fontsize=9, color='#666666')
    path = os.path.join(dirname, 'fig_pipeline.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_new_derivation(plt, dirname):
    """H 是怎么来的：四个点定一张平面，35 个点冗余拟合。"""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    rng = np.random.default_rng(3)

    # 1) 相机图里的棋盘格
    ax = axes[0]
    sq = 1.0
    for r in range(6):
        for c in range(8):
            if (r + c) % 2 == 0:
                ax.add_patch(plt.Rectangle((c * sq, r * sq), sq, sq, facecolor='#222222'))
    ax.set_xlim(-0.6, 8.6); ax.set_ylim(-0.9, 6.4)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('① 相机图：检出 7x5 = 35 个内角点', fontsize=10.5)
    for r in range(5):
        for c in range(7):
            ax.plot(c + 1, r + 1, 'o', ms=2.4, color=ORANGE)

    # 2) 画布里的同一块板
    ax = axes[1]
    for r in range(6):
        for c in range(8):
            if (r + c) % 2 == 0:
                ax.add_patch(plt.Rectangle((c * sq, r * sq), sq, sq, facecolor='#222222'))
    ax.set_xlim(-0.6, 8.6); ax.set_ylim(-1.25, 6.4)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('② 俯拍画布：同一块板的 35 个角点', fontsize=10.5)
    for r in range(5):
        for c in range(7):
            ax.plot(c + 1, r + 1, 'o', ms=2.4, color=GREEN)
    ax.annotate('', xy=(7.5, -0.45), xytext=(1.0, -0.45),
                arrowprops=dict(arrowstyle='<->', color=BLUE, lw=1.5))
    ax.text(4.2, -0.95, '6 x 32.8 = 196.8 mm', ha='center', fontsize=8.6, color=BLUE)

    # 3) 8 自由度 H
    ax = axes[2]
    ax.axis('off')
    ax.text(0.5, 0.92, '③ 单应矩阵 H（8 自由度）', ha='center', fontsize=11, weight='bold')
    ax.text(0.5, 0.80, 'u = (h11·x + h12·y + h13) / (h31·x + h32·y + 1)', ha='center',
            fontsize=9.4)
    ax.text(0.5, 0.73, 'v = (h21·x + h22·y + h23) / (h31·x + h32·y + 1)', ha='center',
            fontsize=9.4)
    ax.text(0.5, 0.60, '35 对点  ->  70 个方程  -  8 个未知数', ha='center', fontsize=10,
            color=GREEN, weight='bold')
    ax.text(0.5, 0.52, '= 62 个冗余约束（用 RANSAC 拟合）', ha='center', fontsize=9.2,
            color='#444444')
    ax.text(0.5, 0.40, '地面是单一平面，所以 H 是“精确模型”：\n'
                       '残差只来自角点定位噪声、剩余畸变、板子不平',
            ha='center', fontsize=8.8, color='#444444', va='top')
    ax.text(0.5, 0.20, '4 个点就能解，但必须有冗余才能判对错',
            ha='center', fontsize=8.8, color=RED)
    fig.suptitle('外参 H 的数学来源：把相机图里的棋盘格，对齐到俯拍画布里的棋盘格',
                 fontsize=12, y=1.02)
    path = os.path.join(dirname, 'fig_h_derivation.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_residual(plt, dirname, checks):
    """四路角点残差 + 内参残差对照。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3),
                             gridspec_kw={'width_ratios': [1.15, 1]})
    xs = np.arange(len(VIEWS))

    ax = axes[0]
    mean = [checks[v]['mean'] for v in VIEWS]
    mx = [checks[v]['mx'] for v in VIEWS]
    ax.bar(xs, mean, width=0.52, color=BLUE, label='平均残差')
    ax.errorbar(xs, mean, yerr=[[0] * len(xs), [m - a for m, a in zip(mx, mean)]],
                fmt='none', ecolor='#333333', capsize=6, lw=1.4, label='最大残差')
    for x, m, a in zip(xs, mean, mx):
        ax.text(x, m + 0.05, '%.2f' % m, ha='center', fontsize=9.4, weight='bold')
        ax.text(x, a + 0.05, 'max %.1f' % a, ha='center', va='bottom',
                fontsize=8.2, color='#555555')
    ax.axhline(1.0, ls='--', lw=1.2, color=RED, alpha=0.8)
    ax.text(-0.42, 1.04, '1 px', fontsize=8.6, color=RED)
    ax.set_xticks(xs); ax.set_xticklabels([CN[v] for v in VIEWS])
    ax.set_ylabel('棋盘格角点重投影残差 (px)')
    ax.set_title('外参：35 个角点在画布上的对齐误差', fontsize=11)
    ax.set_ylim(0, max(mx) * 1.35)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper left', fontsize=8.6, frameon=False)

    ax = axes[1]
    rows = parse_intrinsic()
    if rows:
        rms = [r['rms'] for r in rows]
        ax.bar(np.arange(len(rows)), rms, width=0.52, color=ORANGE)
        for x, v in enumerate(rms):
            ax.text(x, v + 0.02, '%.2f' % v, ha='center', fontsize=9.4, weight='bold')
        ax.set_xticks(np.arange(len(rows)))
        ax.set_xticklabels([r['view'] for r in rows])
        ax.set_ylim(0, max(rms) * 1.3)
    ax.axhline(1.0, ls='--', lw=1.2, color=RED, alpha=0.8)
    ax.set_ylabel('内参 RMS (px)')
    ax.set_title('对照：四路内参重投影误差', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    path = os.path.join(dirname, 'fig_accuracy.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_nearfar(plt, dirname, checks):
    """近/远判据：最靠近平台的地面必须落在画布中心与棋盘格之间。"""
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    labels = [CN[v] for v in VIEWS]
    vals = [checks[v]['ratio'] for v in VIEWS]
    before = 1.63   # 右视修复前的实测值

    xs = [0, 1, 2, 2.72]
    ax.bar(xs, vals[:3] + [before], width=0.5, color=[BLUE, BLUE, BLUE, RED],
           alpha=0.35, hatch='//', edgecolor=RED, label='右视修复前（错）')
    ax.bar([0, 1, 2], vals[:3], width=0.5, color=BLUE, label='正确方向')
    ax.bar([3.28], vals[3], width=0.5, color=GREEN, label='右视修复后')

    ax.axhspan(0, 1, color=GREEN, alpha=0.08)
    ax.axhline(1.0, ls='--', lw=1.6, color=RED)
    ax.axhline(0.0, lw=1.0, color='#333333')
    ax.text(0.02, 0.60, '比值 > 1：近处地面被接到棋盘格外侧 = 整体转了 180°',
            fontsize=9.2, color=RED, transform=ax.transAxes)
    ax.text(0.02, 0.10, '正常区间 0 < r < 1', fontsize=9.2, color=GREEN,
            transform=ax.transAxes)
    for x, v in zip(xs, vals[:3] + [before]):
        ax.text(x, v + 0.035, '%.2f' % v, ha='center', fontsize=10, weight='bold',
                color=RED if x > 2.5 else '#222222')
    ax.text(3.28, vals[3] + 0.035, '%.2f' % vals[3], ha='center', fontsize=10,
            weight='bold', color=GREEN)
    ax.set_xticks([0, 1, 2, 3.0])
    ax.set_xticklabels(labels)
    ax.set_ylabel('近地点到画布中心 / 板心到画布中心')
    ax.set_ylim(-0.05, 1.85)
    ax.set_title('方向自检：判掉棋盘格 180° 二义性', fontsize=11.5)
    ax.legend(loc='upper left', fontsize=8.6, frameon=False)
    ax.grid(axis='y', alpha=0.25)
    path = os.path.join(dirname, 'fig_orientation.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_scale(plt, dirname, checks):
    """尺度自检：棋盘格在画布上量出来的尺寸 vs 物理尺寸。"""
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    xs = np.arange(len(VIEWS))
    w_err = [(checks[v]['board_w'] - PHYS_W) / PHYS_W * 100 for v in VIEWS]
    h_err = [(checks[v]['board_h'] - PHYS_H) / PHYS_H * 100 for v in VIEWS]
    ax.bar(xs - 0.19, w_err, width=0.36, color=BLUE, label='横向（%.1f mm 真值）' % PHYS_W)
    ax.bar(xs + 0.19, h_err, width=0.36, color=ORANGE, label='纵向（%.1f mm 真值）' % PHYS_H)
    ax.axhline(0, lw=1.0, color='#333333')
    for x, v in zip(xs - 0.19, w_err):
        ax.text(x, v + (0.35 if v >= 0 else -0.55), '%+.1f%%' % v, ha='center', fontsize=8.4)
    for x, v in zip(xs + 0.19, h_err):
        ax.text(x, v + (0.35 if v >= 0 else -0.55), '%+.1f%%' % v, ha='center', fontsize=8.4)
    ax.axhspan(-3, 3, color=GREEN, alpha=0.07)
    ax.text(-0.42, 2.55, '±3% 参考带', fontsize=8.2, color=GREEN)
    ax.set_xticks(xs); ax.set_xticklabels([CN[v] for v in VIEWS])
    ax.set_ylabel('相对误差 (%)')
    ax.set_ylim(-7, 3.4)
    ax.set_title('尺度自检：把 35 个角点投到画布上再量板子外框', fontsize=11.5)
    ax.legend(loc='lower left', fontsize=8.8, frameon=False)
    ax.grid(axis='y', alpha=0.25)
    path = os.path.join(dirname, 'fig_scale_check.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def fig_perf(plt, dirname, perf):
    """实时链路耗时分解。"""
    if not perf:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    labels = ['硬拼接', '羽化融合']
    parts = [('拼接', 1), ('填盲区', 2), ('贴图标', 3)]
    colors = [BLUE, ORANGE, GREEN]
    left = np.zeros(len(perf))
    for (name, idx), color in zip(parts, colors):
        vals = np.array([row[idx] for row in perf])
        ax.barh(np.arange(len(perf)), vals, left=left, height=0.42, color=color, label=name)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 4:
                ax.text(l + v / 2, i, '%.1f' % v, ha='center', va='center',
                        fontsize=8.6, color='white', weight='bold')
        left = left + vals
    for i, row in enumerate(perf):
        ax.text(row[4] + 1.6, i, '合计 %.1f ms  (%.1f fps)' % (row[4], row[5]),
                va='center', fontsize=9.6, weight='bold')
    ax.set_yticks(np.arange(len(perf)))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.75, len(perf) - 0.25)
    ax.set_xlabel('每帧耗时 (ms)   1400 x 1400 画布')
    ax.set_xlim(0, max(r[4] for r in perf) * 1.45)
    ax.set_title('实时链路耗时分解（Intel 本机单线程测量）', fontsize=11.5)
    ax.legend(loc='lower right', fontsize=8.8, frameon=False, ncol=3)
    ax.grid(axis='x', alpha=0.25)
    path = os.path.join(dirname, 'fig_perf.png')
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- 文档
def write_tables(checks, perf, dirname, perf_dir=None):
    # H 矩阵
    path = os.path.join(dirname, 'H_matrices.csv')
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['view', 'h11', 'h12', 'h13', 'h21', 'h22', 'h23', 'h31', 'h32', 'h33'])
        for v in VIEWS:
            H = np.array(checks[v]['H']).reshape(3, 3)
            w.writerow([v] + ['%.6f' % x for x in H.reshape(-1)])

    # H 质量指标
    path = os.path.join(dirname, 'H_quality.csv')
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['view', 'corners', 'residual_mean_px', 'residual_max_px',
                    'near_far_ratio', 'board_w_mm', 'board_h_mm',
                    'board_w_err_pct', 'board_h_err_pct'])
        for v in VIEWS:
            c = checks[v]
            w.writerow([v, 35, '%.3f' % c['mean'], '%.3f' % c['mx'], '%.2f' % c['ratio'],
                        '%.1f' % c['board_w'], '%.1f' % c['board_h'],
                        '%+.1f' % ((c['board_w'] - PHYS_W) / PHYS_W * 100),
                        '%+.1f' % ((c['board_h'] - PHYS_H) / PHYS_H * 100)])

    if perf:
        path = os.path.join(perf_dir or dirname, 'performance.csv')
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['mode', 'stitch_ms', 'fill_ms', 'icon_ms', 'total_ms', 'fps'])
            for row in perf:
                w.writerow(['blend' if row[0] else 'plain', row[1], row[2], row[3],
                            row[4], row[5]])


def write_readme(checks, perf, files):
    H = {v: np.array(checks[v]['H']).reshape(3, 3) for v in VIEWS}
    intr = parse_intrinsic()

    def fmt_h(v):
        m = H[v]
        return ('[[%8.5f, %8.5f, %9.3f],\n'
                '  [%8.5f, %8.5f, %9.3f],\n'
                '  [%8.6f, %8.6f, %9.4f]]' % tuple(m.reshape(-1)))

    L = []
    A = L.append
    A('# 组会汇报素材（1203）\n')
    A('四路鱼眼相机的外参标定与实时鸟瞰图。所有图片均为工程当前实际产出，未做修饰。\n')
    A('---\n')

    A('## 0. 一句话结论\n')
    A('> 200 mm 平台上四路 180° 鱼眼相机，内参重投影 **0.39~0.72 px**，外参单应矩阵对棋盘格角点的'
      '对齐残差 **0.33~0.94 px**（最大 2.2 px），地面尺寸自检误差 **≤5%**；'
      '1400×1400 鸟瞰图盲区已从 12.6% 降到 10.6% 并用地面色填平，实时链路 **15~33 fps**。\n')

    A('## 1. 系统与参数\n')
    A('| 项目 | 取值 | 说明 |')
    A('|---|---|---|')
    A('| 相机 | 4 × 180° 鱼眼 | 前后左右，装于 200×200 mm 打印件四边 |')
    A('| 分辨率 | 1280 × 960 | 标定与运行必须一致 |')
    A('| 平台离地 | 约 460 mm | 标定时的高度 = 运行高度 |')
    A('| 标定板 | 7×5 内角点，格距 32.8 mm | 外框 8×6 格 = 262.4 × 196.8 mm |')
    A('| 鸟瞰画布 | 2300 × 2300 mm → 1400 × 1400 px | **1.643 mm/px**，平台占 122 px |')
    A('| 去畸变 | `-focalscale 1 -sizescale 2` | 源图 2560 × 1920 |')
    A('')

    A('## 2. 内参标定\n')
    A('素材：`01_intrinsic/`\n')
    if intr:
        A('| 相机 | fx | fy | cx | cy | 图像数 | 角点数 | RMS (px) | 平均 (px) | 最大 (px) |')
        A('|---|---|---|---|---|---|---|---|---|---|')
        for r in intr:
            A('| %s | %.2f | %.2f | %.2f | %.2f | %d | %d | **%.3f** | %.3f | %.3f |'
              % (r['view'], r['fx'], r['fy'], r['cx'], r['cy'], r['n_img'], r['n_pt'],
                 r['rms'], r['mean'], r['max']))
        A('')
    A('看什么：\n')
    A('- `fig_rms.png` —— 四路总体水平与单帧散布，1 px 是警戒线。')
    A('- `fig_coverage.png` —— 棋盘格在画面里的覆盖范围（角点铺得越开，畸变系数越可信）。')
    A('- `fig_undistort.png` —— 去畸变前后对比，棋盘格由弯变直，这是最直观的一张。\n')
    A('结论：fx≈fy（差 <1.2%，说明像元是方的），主点偏离中心 8~26 px 属正常装配误差；'
      '四路 RMS 都 <0.75 px。前视 0.719 偏大是因为有一帧（`camera0111`）模糊，'
      '单帧 3.14 px，剔除后重标可降到 0.471 px。\n')

    A('## 3. 外参 H：怎么求的\n')
    A('素材：`02_extrinsic/`（流程见 `fig_pipeline.png`、`fig_h_derivation.png`）\n')
    A('```')
    A(' [输入] 相机原图 1280x960 鱼眼           [输入] 俯拍原图 4080x3060')
    A('            |  undistort.py                     |  prep_overhead.py')
    A('            |  -focalscale 1 -sizescale 2       |  -canvas-mm 2300 --bev 1400')
    A('            v                                  v')
    A('     去畸变图 2560x1920 针孔图          画布 1400x1400 (1.643 mm/px)')
    A('            |                                  |')
    A('            |        +-------------------------+')
    A('            |        |  两边各自检出同一块板的 35 个角点')
    A('            v        v')
    A('        run_extrinsic.py  (cv2.findHomography + RANSAC)')
    A('                     |')
    A('                     v')
    A('            H (3x3, 8 自由度)  ->  camera_<view>_H.npy')
    A('```')
    A('要点：地面是一个平面，所以"相机像素 → 鸟瞰毫米"严格就是一个单应变换，'
      '不是近似。每路用 35 个棋盘角点、70 个方程解 8 个未知数，62 个冗余约束交给 RANSAC。\n')

    A('### 3.1 四路 H 矩阵\n')
    A('素材：`H_matrices.csv`\n')
    A('```')
    for v in VIEWS:
        A('%s:' % CN[v])
        A(fmt_h(v))
    A('```')
    A('四路的第三行都接近 `[0, -0.0011, 1]`，量级一致 —— 这正是"同一个平面、'
      '同样的俯视几何"该有的样子；如果某一路的 h31/h32 或 h22 明显偏离，基本就是标错了。\n')

    A('### 3.2 合理性怎么证（四件事，逐条可复现）\n')
    A('**① 角点对齐残差**（`H_quality.csv`、`fig_accuracy.png`）\n')
    A('| 相机 | 角点 | 平均残差 (px) | 最大残差 (px) |')
    A('|---|---|---|---|')
    for v in VIEWS:
        A('| %s | 35 | **%.3f** | %.3f |' % (CN[v], checks[v]['mean'], checks[v]['mx']))
    A('')
    A('残差 = 把相机图的 35 个角点用 H 投到画布上，与画布图里检出的角点比。'
      '平均都 <1 px，最大 2.2 px，相当于 1.643 mm/px 下 **1.6 mm 的地面定位误差**。\n')
    A('**② 方向自检**（`fig_orientation.png`）—— 这条最容易被忽略，但我们真踩了坑。\n')
    A('图像最下面一行是"离平台最近的地面"，它必须落在**画布中心（平台）与棋盘格中心之间**。'
      '定义 r = |近地点到画布中心| / |板心到画布中心|，正常 0 < r < 1：\n')
    A('| 相机 | 前视 | 后视 | 左视 | 右视 |')
    A('|---|---|---|---|---|')
    A('| r | %.2f | %.2f | %.2f | %.2f |'
      % (checks['front']['ratio'], checks['back']['ratio'],
         checks['left']['ratio'], checks['right']['ratio']))
    A('')
    A('右视最初 r = 1.63（近处地面跑到棋盘格外侧），即整体转了 180°。'
      '原因是棋盘格横竖都是偶数格，180° 旋转后图案完全一样，残差对它不敏感（当时也有 0.74 px）。'
      '修正后 r = 0.39。**这就是为什么"残差小"不足以保证 H 正确。**\n')
    A('**③ 尺度自检**（`fig_scale_check.png`）\n')
    A('把 35 个角点投到画布上后，重新量棋盘格外框，与物理尺寸 196.8 × 131.2 mm 比：\n')
    A('| 相机 | 横向实测 | 纵向实测 | 横向误差 | 纵向误差 |')
    A('|---|---|---|---|---|')
    for v in VIEWS:
        c = checks[v]
        A('| %s | %.1f mm | %.1f mm | %+.1f%% | %+.1f%% |'
          % (CN[v], c['board_w'], c['board_h'],
             (c['board_w'] - PHYS_W) / PHYS_W * 100,
             (c['board_h'] - PHYS_H) / PHYS_H * 100))
    A('')
    A('误差 ≤5%，说明"画布 mm/px × H"这条链路的**绝对尺度是准的**，不是只有形状对。'
      '（纵向误差偏大的一路，板子是纸的、没完全压平。）\n')
    A('**④ 目视**（`ext_front/back/left/right.jpg`）\n')
    A('每张都是"俯拍画布 + 该路相机图按 H 变形后叠上去"：彩色角点必须和画布上的黑白格完全重合，'
      '地面砖缝要跨过接缝连成直线。这四张是给答辩用的直接证据。\n')
    A('> 图里的黑方块是"只保留这一块板"的遮挡区：四块板摆在同一张俯拍图里，'
      '解某一路的 H 时要把另外三块遮掉，否则角点会配错对。不是为了好看。\n')

    A('### 3.3 四条验证汇总\n')
    A('| 验证项 | 手段 | 结果 | 能证明什么 |')
    A('|---|---|---|---|')
    A('| 形状 | 35 个角点对齐残差 | 0.33~0.94 px | H 能把相机图摆正到画布上 |')
    A('| 方向 | 近/远地面判据 | r = 0.39~0.54（<1） | 没有整体转 180° / 镜像 |')
    A('| 尺度 | 板子外框实测 vs 196.8×131.2 mm | 误差 ≤5% | 画布 mm/px 与 H 的绝对尺度对 |')
    A('| 观感 | 四路叠加图 + 砖缝连续性 | 角点重合、砖缝连续 | 四路互相之间也对得上 |')
    A('')
    A('四条缺一不可：只做第 1 条，右视那个 180° 的错就漏过去了（当时残差一样是 0.74 px）。\n')

    A('## 4. 鸟瞰图\n')
    A('素材：`03_bev/`\n')
    A('- `surround.jpg` —— 当前结果（羽化融合 + 盲区填充 + 平台图标）。')
    A('- `bev_before_black.jpg` —— 还没填盲区时的样子（中间一块黑）。')
    A('- `bev_before_fix_right.jpg` —— 右视 H 修正前（右面接缝错位、桌子位置偏移）。\n')
    A('关键数字：')
    A('')
    A('| 指标 | 数值 |')
    A('|---|---|')
    A('| 画布 | 2300 mm / 1400 px，1.643 mm/px |')
    A('| 每路覆盖 | 前 29.6% / 后 29.6% / 左 25.8% / 右 31.5%（占画布面积，相邻有重叠，合计 >100%） |')
    A('| 盲区 | **10.6%**（中央 585×601 px 是平台正下方，物理上拍不到） |')
    A('| 融合方式 | `BlendMask` 羽化，接缝处权重按距离平方比过渡 |')
    A('')
    A('盲区不是标定错误：相机装在平台边缘朝外，正下方本来就看不到。'
      '处理办法是"承认它"——填成地面中位色（不是纯黑）+ 叠平台图标。\n')

    A('## 5. 实时 BEV\n')
    A('素材：`04_realtime/`\n')
    if perf:
        A('| 模式 | 拼接 | 填盲区 | 贴图标 | 合计 | 帧率 |')
        A('|---|---|---|---|---|---|')
        for row in perf:
            A('| %s | %.1f ms | %.1f ms | %.1f ms | **%.1f ms** | **%.1f fps** |'
              % ('羽化融合' if row[0] else '硬拼接', row[1], row[2], row[3], row[4], row[5]))
        A('')
    A('- 四路各自一条采集线程，只保留最新帧，慢相机不阻塞主循环。')
    A('- `bev_last.jpg` 是程序实际输出的最后一帧。')
    A('- 命令行：`python Tools\\bev_realtime.py`（相机 ID 用 `--probe` 现场确认后 `--save-order` 记住）。\n')

    A('## 6. 遇到的问题（汇报重点，建议每个都讲）\n')
    A('**问题 1：去畸变直接崩** —— `cv2.fisheye.initUndistortRectifyMap` 的 size 传成了浮点 '
      '`(2560.0, 1920.0)`，OpenCV 4.5 报 `Can\'t parse \'size\'`。'
      '根因是 `-sizescale` 定义为 float，默认 1 也会触发。加 `int()` 解决。\n')
    A('**问题 2：画布装不下四块板** —— 按 1000 px 画布反推，板子在画布上只有 3.3 px/格，'
      '`findChessboardCorners` 检不出（实测阈值约 10~17 px/格）。'
      '而且不只是"板太小"：板阵横跨 1536 mm，1000 px 画布下最外侧的板会贴到画布边界，'
      '贴边就检不出。最终把画布提到 2300 mm / 1400 px，19.97 px/格。\n')
    A('**问题 3：右视 H 整体转了 180°**（最有价值的一个坑）\n')
    A('- 现象：人在右面从前往后走，鸟瞰图里却从后往前。')
    A('- 干扰项：残差 0.74 px、接缝对得上、板子位置也对 —— 全都"正常"。')
    A('- 根因：7×5 内角点 = 8×6 格，横竖都偶数，180° 对称；相机倒装使角点顺序反转，'
      '`findHomography` 给出转 180° 的解，而残差对此完全不敏感。')
    A('- 解法：引入"近/远判据"（`near_ground_test`），同时算正常解与反转解，取 r<1 的那个；'
      '现在 `run_extrinsic.py` 会自动判并打印警告。')
    A('- 启示：**单靠残差不能证明外参对**，必须有一个独立的物理约束（这里是"近处地面在哪"）。\n')
    A('**问题 4：接缝割裂** —— 二值 mask 硬切 + 相机间亮度差（左路比前路暗 15~18 灰阶）。'
      '用完羽化权重后接缝梯度从 22.7 倍背景降到 0.81 倍（已经看不出接缝）。'
      '代价是耗时从 21 ms 涨到 55 ms。\n')

    A('## 7. 建议的汇报顺序\n')
    A('**5 分钟版**：')
    A('')
    A('1. `fig_pipeline.png` —— 一句话说清整条链路（30 s）')
    A('2. 内参表 + `fig_undistort.png` —— 相机本身准不准（1 min）')
    A('3. `fig_h_derivation.png` —— H 为什么是精确模型（1 min）')
    A('4. `fig_accuracy.png` + `fig_orientation.png` + `fig_scale_check.png` —— 三重验证（1.5 min）')
    A('5. `surround.jpg` + `fig_perf.png` —— 结果和实时性（1 min）')
    A('')
    A('**10 分钟版**：在 3 和 4 之间插"右视 180° 那个坑"的完整故事'
      '（`bev_before_fix_right.jpg` vs `surround.jpg`），这一段最像真实工程。\n')
    A('**可能被问到的问题**：')
    A('')
    A('| 问题 | 回答 |')
    A('|---|---|')
    A('| 为什么不用相机标定工具箱直接出鸟瞰？ | 工具箱出的是相机外参（R,t），'
      '还需要相机高度、俯角才能投到地面；H 直接把"像素→地面毫米"一步到位，且不依赖安装角度测量 |')
    A('| H 的精度受什么限制？ | 角点定位（亚像素，~0.3 px）和板子是否压平；'
      '实测尺度误差 ≤5% |')
    A('| 盲区怎么办？ | 物理上拍不到，填地面色 + 平台图标；'
      '要真补只能加相机或抬高相机 |')
    A('| 为什么用 32.8 mm 的小板？ | 画布尺度由板子定，板子越小画布越小；'
      '1.643 mm/px 下 19.97 px/格，仍远高于检出阈值 |')
    A('')

    A('## 8. 文件清单\n')
    A('| 文件 | 内容 |')
    A('|---|---|')
    for name, desc in files:
        A('| `%s` | %s |' % (name, desc))
    A('')
    A('---\n')
    A('生成脚本：`Tools/make_report_1203.py`（只搬图 + 画汇总图，不重跑标定）。')

    path = os.path.join(OUT, 'README.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    return path


def main():
    checks = load_json(rel('bev_runs', '_h_checks.json'))
    if checks is None:
        print('缺 bev_runs/_h_checks.json，请先跑 H 检查脚本')
        return 1
    perf = load_json(rel('bev_runs', '_perf.json'), [])

    os.makedirs(OUT, exist_ok=True)
    d1 = ensure('01_intrinsic')
    d2 = ensure('02_extrinsic')
    d3 = ensure('03_bev')
    d4 = ensure('04_realtime')

    files = []
    print('[1/4] 内参')
    for src, name, jpg, desc in [
        (rel('calib_report', 'fig_rms.png'), 'fig_rms.png', False,
         '内参 RMS：四路总体水平 + 单帧散布（1 px 警戒线）'),
        (rel('calib_report', 'fig_coverage.png'), 'fig_coverage.png', False,
         '棋盘角点在画面里的覆盖范围（决定畸变系数可信度）'),
        (rel('calib_report', 'fig_undistort.png'), 'fig_undistort.png', False,
         '去畸变前后对比：棋盘格由弯变直（最直观的一张）'),
        (rel('calib_report', 'calib_summary.md'), 'calib_summary.md', False, '内参结果表'),
        (rel('calib_report', 'per_view_error.csv'), 'per_view_error.csv', False,
         '每张图的逐角点误差明细'),
    ]:
        _, r = copy(src, d1, name, as_jpg=jpg)
        if r:
            files.append((r, desc))

    print('[2/4] 外参')
    for src, name, jpg, desc in [
        (rel('ExtrinsicCalibration', 'raw', 'overhead.jpg'), 'overhead_raw.jpg', True,
         '俯拍原图（4080x3060，板当尺子标定 mm/px）'),
        (rel('ExtrinsicCalibration', 'work', 'img_dst.jpg'), 'canvas_dst.jpg', True,
         '裁出的鸟瞰画布 2300 mm / 1400 px'),
        (rel('ExtrinsicCalibration', 'work', 'boards_preview.png'), 'boards_preview.jpg', True,
         '四块板的方位与编号（1 前 / 2 左 / 3 后 / 4 右）'),
    ]:
        _, r = copy(src, d2, name, as_jpg=jpg)
        if r:
            files.append((r, desc))
    for v in VIEWS:
        _, r = copy(rel('calib_report', 'ext_%s.png' % v), d2,
                    'ext_%s.jpg' % v, as_jpg=True)
        if r:
            files.append((r, '%s：相机图按 H 变形后叠在俯拍画布上（角点重合）' % CN[v]))

    print('[3/4] 鸟瞰图')
    for src, name, desc in [
        (rel('SurroundBirdEyeView', 'surround.jpg'), 'surround.jpg', '当前鸟瞰图（最终结果）'),
        (rel('bev_runs', 'before_black.jpg'), 'bev_before_black.jpg', '填盲区之前：中间一块纯黑'),
        (rel('bev_runs', 'before_fix_right.jpg'), 'bev_before_fix_right.jpg',
         '右视 H 修正前（右面接缝错位、桌子位置偏移）'),
    ]:
        _, r = copy(src, d3, name, as_jpg=False)
        if r:
            files.append((r, desc))

    print('[4/4] 实时')
    _, r = copy(rel('bev_runs', 'bev_last.jpg'), d4, 'bev_last.jpg')
    if r:
        files.append((r, '实时程序输出的最后一帧'))

    plt = setup_mpl()
    print('  画图...')
    made = [
        fig_pipeline(plt, d2), fig_new_derivation(plt, d2),
        fig_residual(plt, d2, checks), fig_nearfar(plt, d2, checks),
        fig_scale(plt, d2, checks), fig_perf(plt, d4, perf),
    ]
    desc = {
        'fig_pipeline.png': '整条标定/出图链路（汇报第一张）',
        'fig_h_derivation.png': 'H 的数学来源：35 对点解 8 个未知数',
        'fig_accuracy.png': '外参角点残差 vs 内参 RMS',
        'fig_orientation.png': '近/远判据：判掉 180° 二义性',
        'fig_scale_check.png': '尺度自检：板子外框实测 vs 真值',
        'fig_perf.png': '实时链路耗时分解',
    }
    for p in made:
        if p:
            files.append((os.path.relpath(p, OUT).replace('\\', '/'), desc[os.path.basename(p)]))

    write_tables(checks, perf, d2, d4)
    for name, sub, d in [('H_matrices.csv', d2, '四路 H 矩阵（3x3）'),
                         ('H_quality.csv', d2, '四路 H 的残差/方向/尺度指标'),
                         ('performance.csv', d4, '实时耗时分解')]:
        p = os.path.join(sub, name)
        if os.path.exists(p):
            files.append((os.path.relpath(p, OUT).replace('\\', '/'), d))

    files.sort(key=lambda x: x[0])

    write_readme(checks, perf, files)
    print('完成 -> %s' % OUT)
    print('共 %d 个素材文件' % len(files))
    return 0


if __name__ == '__main__':
    sys.exit(main())
