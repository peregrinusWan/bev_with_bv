#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把一张"高处俯拍图"加工成 extrinsicCalib.py 需要的标准画布。

为什么需要这一步
----------------
H 的输出画布必须**正好**是 BEV_WIDTH x BEV_HEIGHT（默认 1000x1000），
否则运行时的图幅对不上。而画布的物理边长 = 1000 x mm_per_px，
它决定了你的棋盘格在画布里每格多少像素（检不出来 / 太小都算不出 H）。

本脚本用"棋盘格已知格长"当尺子，自动算出俯拍图的 mm/px，
再裁出正好 --canvas-mm 米见方的区域并缩放到 1000x1000，
所以输出图的 mm/px 恒等于 canvas_mm / 1000，不受拍摄高度影响。

用法
----
    # 1. 生成标准画布
    python Tools\\prep_overhead.py --image overhead.jpg --canvas-mm 1500

    # 2. 四块板都在图里时，直接切成 4 张各含一块板的图
    python Tools\\prep_overhead.py --image overhead.jpg --canvas-mm 1500 --split

输出
----
    img_dst_1000.jpg      标准俯拍图（1000x1000）
    img_dst_1000_1..4.jpg 每个只保留一块板（--split）
    boards_preview.png    给板子编号的预览图，用来判断哪块对应哪个相机
"""
import argparse
import os
import sys

import cv2
import numpy as np


def find_boards(gray, bw, bh, max_board=8):
    """反复检测并抹掉已找到的板，把所有棋盘格都找出来。"""
    boards, work = [], gray.copy()
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for _ in range(max_board):
        ok, pts = cv2.findChessboardCorners(work, (bw, bh), flags)
        if not ok:
            break
        pts = cv2.cornerSubPix(
            work, pts, (5, 5), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        pts = pts.reshape(-1, 2)
        boards.append(pts)
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        pad = int(max(w, h) * 0.25) + 10
        cv2.rectangle(work, (x - pad, y - pad), (x + w + pad, y + h + pad), 0, -1)
    return boards


def main():
    ap = argparse.ArgumentParser(description='俯拍图 -> 标准 BEV 画布')
    ap.add_argument('--image', required=True, help='原始俯拍图')
    ap.add_argument('--bw', type=int, default=7, help='内角点列数')
    ap.add_argument('--bh', type=int, default=5, help='内角点行数')
    ap.add_argument('--square', type=float, default=32.8, help='格子边长 mm')
    ap.add_argument('--canvas-mm', type=float, default=1500.0,
                    help='画布物理边长 mm（1000 px 覆盖多少毫米）')
    ap.add_argument('--bev', type=int, default=1000, help='输出边长像素')
    ap.add_argument('--center', default='', help='裁剪中心 x,y（默认图片中心）')
    ap.add_argument('--split', action='store_true', help='按每块板切出多张图')
    ap.add_argument('--out', default='', help='输出文件名前缀')
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit('读不到图片: %s' % args.image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    boards = find_boards(gray, args.bw, args.bh)
    if not boards:
        raise SystemExit('没检测到 %dx%d 的棋盘格。请确认 --bw/--bh 与板子一致，'
                         '且板子在原图里够大够清晰' % (args.bw, args.bh))

    # 用相邻两角点间距 = 一个格子，换算 mm/px
    sq = [np.linalg.norm(b[0] - b[1]) for b in boards]
    square_px = float(np.mean(sq))
    mm_per_px = args.square / square_px
    side = args.canvas_mm / mm_per_px

    if args.center:
        cx, cy = [float(v) for v in args.center.replace('，', ',').split(',')]
    else:
        cx, cy = w / 2.0, h / 2.0

    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    crop = img[y0c:y1c, x0c:x1c]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r,
                                  cv2.BORDER_CONSTANT, value=(0, 0, 0))
    out = cv2.resize(crop, (args.bev, args.bev), interpolation=cv2.INTER_AREA)

    base = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.image)),
        'img_dst_%d' % args.bev)
    full_path = base + '.jpg'
    cv2.imwrite(full_path, out)

    print('检测到 %d 块棋盘格（%dx%d 内角点）' % (len(boards), args.bw, args.bh))
    print('原图 %dx%d，棋盘格 %.2f px/格 -> %.4f mm/px' % (w, h, square_px, mm_per_px))
    print('裁剪窗口 x[%d,%d) y[%d,%d)，边长 %.0f px (%.0f mm)'
          % (x0, x1, y0, y1, side, args.canvas_mm))
    print('输出: %s  %dx%d  %.3f mm/px  %.2f px/格'
          % (full_path, args.bev, args.bev,
             args.canvas_mm / args.bev, args.square / (args.canvas_mm / args.bev)))
    if abs(side - round(side)) > 0.5:
        print('  提示: 裁剪边长含小数，已取整，实际 mm/px 可能有千分之几误差（可忽略）')

    if not args.split:
        return

    k = args.bev / side
    kx, ky = k, k

    def to_out(pts):
        p = pts.copy().astype(np.float64)
        p[:, 0] = (p[:, 0] - x0) * kx
        p[:, 1] = (p[:, 1] - y0) * ky
        return p

    prev = out.copy()
    for i, b in enumerate(boards, 1):
        m = out.copy()
        for j, other in enumerate(boards):
            if i - 1 == j:
                continue
            p = to_out(other)
            x, y, ww, hh = cv2.boundingRect(p.astype(np.int32))
            pad = int(max(ww, hh) * 0.3) + 12
            cv2.rectangle(m, (x - pad, y - pad), (x + ww + pad, y + hh + pad),
                          (0, 0, 0), -1)
        p = to_out(b)
        ctr = tuple(np.mean(p, axis=0).astype(int))
        fn = '%s_%d.jpg' % (base, i)
        cv2.imwrite(fn, m)
        cv2.circle(prev, ctr, 22, (0, 0, 255), -1)
        cv2.putText(prev, str(i), (ctr[0] - 12, ctr[1] + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        print('  板 %d 中心 (%.0f, %.0f) px -> %s' % (i, ctr[0], ctr[1], fn))

    pv = os.path.join(os.path.dirname(base), 'boards_preview.png')
    cv2.imwrite(pv, prev)
    print('编号预览: %s' % pv)


if __name__ == '__main__':
    main()
