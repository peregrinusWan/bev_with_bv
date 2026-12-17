#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch (headless) extrinsic calibration for the four cameras.

It reuses the project's own ``ExtrinsicCalibration/extrinsicCalib.py``
(corner detection, ``cv2.findHomography`` + RANSAC) but drops the three
interactive windows, so all four views can be solved in one go and the
result is written straight into ``SurroundBirdEyeView/data/<view>/``.

Example
-------
python Tools/run_extrinsic.py \
    --src "ExtrinsicCalibration/work/front/img_src_undist.jpg" \
    --dst "ExtrinsicCalibration/work/front/img_dst.jpg" \
    --out "SurroundBirdEyeView/data/front/camera_front_H.npy" --bw 7 --bh 5
"""

import argparse
import importlib.util
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXTRINSIC_PY = os.path.join(ROOT, 'ExtrinsicCalibration', 'extrinsicCalib.py')


def load_extrinsic_module(argv):
    """Import extrinsicCalib.py with our own argv (it parses at import time)."""
    saved = sys.argv
    sys.argv = [saved[0]] + argv
    try:
        spec = importlib.util.spec_from_file_location('extrinsicCalib', EXTRINSIC_PY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved
    return module


def main():
    parser = argparse.ArgumentParser(description='Headless extrinsic calibration')
    parser.add_argument('--src', required=True, help='undistorted camera image')
    parser.add_argument('--dst', required=True, help='bird-eye reference image')
    parser.add_argument('--out', required=True, help='output .npy for H')
    parser.add_argument('--preview', default=None, help='optional check image')
    parser.add_argument('--bw', type=int, default=7, help='inner corners along width')
    parser.add_argument('--bh', type=int, default=5, help='inner corners along height')
    parser.add_argument('--subpix-src', type=int, default=3)
    parser.add_argument('--subpix-dst', type=int, default=3)
    args = parser.parse_args()

    module = load_extrinsic_module([
        '-bw', str(args.bw), '-bh', str(args.bh),
        '-subpix_s', str(args.subpix_src), '-subpix_d', str(args.subpix_dst),
    ])

    src = cv2.imread(args.src)
    dst = cv2.imread(args.dst)
    if src is None:
        raise SystemExit('cannot read --src: %s' % args.src)
    if dst is None:
        raise SystemExit('cannot read --dst: %s' % args.dst)
    print('src %s  %dx%d' % (args.src, src.shape[1], src.shape[0]))
    print('dst %s  %dx%d' % (args.dst, dst.shape[1], dst.shape[0]))

    calibrator = module.ExCalibrator()
    homography = calibrator(src, dst)          # same code path as the GUI tool

    src_pts = calibrator.src_corners_total.reshape(-1, 2).astype(np.float32)
    dst_pts = calibrator.dst_corners_total.reshape(-1, 2).astype(np.float32)

    # ---- 消除棋盘格的 180° 二义性 -------------------------------------------
    # 一块"横竖格数都是偶数"的棋盘格（比如 8x6 格 = 7x5 内角点）旋转 180° 后
    # 长得一模一样。相机要是倒着装（画面整体转 180°），findChessboardCorners
    # 返回的角点顺序会跟着反过来，findHomography 就会拟合出一个整体转了 180°
    # 的解——残差依然很小，看不出来，但鸟瞰图里前后是反的。
    # 判据：图像最下面一行是"离平台最近的地面"，它必须落在【画布中心(平台) 与
    # 棋盘格中心】之间；若落到棋盘格外侧，说明这一路是 180° 反的。
    flipped = cv2.findHomography(src_pts, dst_pts[::-1], cv2.RANSAC)[0]
    h, w = src.shape[:2]
    near = np.array([[[w / 2.0, h - 1.0]]], np.float32)
    board_c = dst_pts.mean(axis=0)
    canvas_c = np.array([dst.shape[1] / 2.0, dst.shape[0] / 2.0])

    def near_ratio(Hm):
        p = cv2.perspectiveTransform(near, Hm).reshape(2)
        denom = np.linalg.norm(board_c - canvas_c)
        return np.linalg.norm(p - canvas_c) / denom if denom > 1 else float('inf')

    r_ok, r_rev = near_ratio(homography), near_ratio(flipped)
    print('near-ground test: normal %.2f   reversed %.2f   (need 0 < r < 1)'
          % (r_ok, r_rev))
    if r_ok >= 1.0 > r_rev:
        print('!! normal solution puts the nearest ground OUTSIDE the board')
        print('!! -> this camera is mounted upside down; using the reversed solution')
        homography = flipped
        src_pts, dst_pts = src_pts, dst_pts[::-1]
    elif r_ok >= 1.0 and r_rev >= 1.0:
        print('!! warning: neither solution looks sane, check the board placement')

    proj = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), homography).reshape(-1, 2)
    err = np.linalg.norm(proj - dst_pts, axis=1)

    print('homography:')
    for row in homography:
        print('   [%12.6f %12.6f %12.4f]' % tuple(row))
    print('corner alignment: mean %.3f px  median %.3f px  max %.3f px  (n=%d)'
          % (err.mean(), np.median(err), err.max(), err.size))

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    np.save(args.out, homography)
    print('saved -> %s' % args.out)

    if args.preview:
        h, w = dst.shape[:2]
        warped = cv2.warpPerspective(src, homography, (w, h))
        mask = cv2.cvtColor(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY),
                            cv2.COLOR_GRAY2BGR) > 0
        blend = dst.copy()
        blend[mask[:, :, 0]] = cv2.addWeighted(dst, 0.45, warped, 0.55, 0)[mask[:, :, 0]]
        cv2.drawChessboardCorners(blend, (args.bw, args.bh), dst_pts.reshape(-1, 1, 2), True)
        cv2.imwrite(args.preview, blend)
        print('preview -> %s' % args.preview)


if __name__ == '__main__':
    main()
