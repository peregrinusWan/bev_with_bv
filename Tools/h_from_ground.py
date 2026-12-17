#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
方案 B：没有俯拍图（无人机/吊臂）时，直接用"平放在地面的棋盘格"算出外参 H。

原理：棋盘格贴在车辆坐标系的地面上，它的棋盘平面 == 地面平面。于是
    棋盘平面 --(4 点以上 DLT)--> 去畸变图像
    棋盘平面 --(相似变换)--> 鸟瞰图画布
两者复合，就得到 图像 --> 鸟瞰图 的单应矩阵 H，与方案 A 的输出完全等价。

坐标约定（与 surroundBEV.py 一致，已实测验证）：
    车辆中心 = 鸟瞰图正中心 (BEV_W/2, BEV_H/2)
    +x = 车头方向 = 鸟瞰图"向上"（v 减小）
    +y = 车辆左侧 = 鸟瞰图"向左"（u 减小）
    单位 mm；鸟瞰图比例 mm/px 由 --mm-per-px 指定（默认 10，即 1 px = 1 cm）

用法（棋盘格平放在地面、与车身轴线平行对齐，量出棋盘"内角点阵"中心的位置）：
    python Tools/h_from_ground.py --camera front --image raw_front.jpg \
        --k camera_front_K.npy --d camera_front_D.npy \
        --bw 7 --bh 6 --square 100 \
        --board-x 2500 --board-y 0 --board-yaw 0 \
        --out SurroundBirdEyeView/data/front/camera_front_H.npy

    --image 若已经是 Tools/undistort.py 去畸变后的图，就省略 --k/--d，并保证
    它的尺寸与运行时的 FRAME_WIDTH*SIZE_SCALE × FRAME_HEIGHT*SIZE_SCALE 一致。
"""

import argparse
import os
import sys

import cv2
import numpy as np

FIND_FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
              cv2.CALIB_CB_FAST_CHECK)


def find_corners(gray, bw, bh):
    ok, corners = cv2.findChessboardCorners(gray, (bw, bh), FIND_FLAGS)
    if not ok:
        # 关掉 FAST_CHECK 再试一次，暗光/低对比时更快检出的模式反而会漏
        ok, corners = cv2.findChessboardCorners(
            gray, (bw, bh),
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return corners.reshape(-1, 2)


def board_object_points(bw, bh, square):
    """内角点的板面坐标（mm），以角点阵中心为原点，+x 沿长边、+y 沿短边。"""
    pts = []
    for j in range(bh):
        for i in range(bw):
            pts.append([(i - (bw - 1) / 2.0) * square,
                        ((bh - 1) / 2.0 - j) * square])
    return np.asarray(pts, np.float64)


def board_to_bev_matrix(center_x, center_y, yaw_deg, mm_per_px,
                        bev_w, bev_h, square):
    """棋盘板面(mm) -> 鸟瞰图像素 的仿射矩阵。

    板面点 (bx,by) 先绕 z 轴转 yaw、平移到车辆坐标 (vx,vy)，再映射到像素：
        u = bev_w/2 - vy/mm_per_px
        v = bev_h/2 - vx/mm_per_px
    """
    th = np.deg2rad(yaw_deg)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, -s], [s, c]], np.float64)
    aff = np.zeros((3, 3), np.float64)
    # 板面 -> 车辆 (mm)
    aff[0:2, 0:2] = rot
    aff[0:2, 2] = [center_x, center_y]
    aff[2, 2] = 1.0
    # 车辆 (mm) -> 像素：u = bev_w/2 - vy/k, v = bev_h/2 - vx/k
    mm2px = np.array([[0.0, -1.0 / mm_per_px, bev_w / 2.0],
                      [-1.0 / mm_per_px, 0.0, bev_h / 2.0],
                      [0.0, 0.0, 1.0]], np.float64)
    H = mm2px @ aff
    H /= H[2, 2]
    return H, square / mm_per_px


def undistort_image(img, K, D, width, height, focal_scale, size_scale):
    """与 Tools/undistort.py 完全一致的相机矩阵构造方式。"""
    cam_dst = np.array(K, np.float64, copy=True)
    cam_dst[0, 0] *= focal_scale
    cam_dst[1, 1] *= focal_scale
    cam_dst[0, 2] = width / 2.0 * size_scale
    cam_dst[1, 2] = height / 2.0 * size_scale
    size = (int(width * size_scale), int(height * size_scale))
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        np.array(K, np.float64), np.array(D, np.float64), np.eye(3),
        cam_dst, size, cv2.CV_16SC2)
    return cv2.remap(img, map1, map2, cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser(
        description='方案 B：由地面棋盘格直接解算外参单应矩阵 H')
    ap.add_argument('--camera', required=True,
                    help='front / back / left / right')
    ap.add_argument('--image', required=True, help='棋盘格照片（原始鱼眼或已去畸变）')
    ap.add_argument('--k', default=None, help='内参 K 的 .npy；给了就自动去畸变')
    ap.add_argument('--d', default=None, help='畸变系数 D 的 .npy')
    ap.add_argument('--width', type=int, default=1280, help='相机原始宽度（去畸变用）')
    ap.add_argument('--height', type=int, default=1024, help='相机原始高度（去畸变用）')
    ap.add_argument('--focal-scale', type=float, default=1.0,
                    help='必须与运行时的 FOCAL_SCALE 一致')
    ap.add_argument('--size-scale', type=float, default=2.0,
                    help='必须与运行时的 SIZE_SCALE 一致')
    ap.add_argument('--bw', type=int, default=7, help='棋盘格内角点列数')
    ap.add_argument('--bh', type=int, default=6, help='棋盘格内角点行数')
    ap.add_argument('--square', type=float, default=100.0, help='棋盘格方格边长 (mm)')
    ap.add_argument('--board-x', type=float, required=True,
                    help='棋盘格内角点阵中心相对车辆中心的纵向距离 (mm)，车头为正')
    ap.add_argument('--board-y', type=float, default=0.0,
                    help='横向偏移 (mm)，车辆左侧为正')
    ap.add_argument('--board-yaw', type=float, default=0.0,
                    help='棋盘格长边相对车身轴线的旋转角 (度)，逆时针为正')
    ap.add_argument('--mm-per-px', type=float, default=10.0,
                    help='鸟瞰图比例 mm/px（默认 10，与 -scale -size 的默认标定一致）')
    ap.add_argument('--bev-width', type=int, default=1000)
    ap.add_argument('--bev-height', type=int, default=1000)
    ap.add_argument('--out', default=None, help='输出的 .npy 路径')
    ap.add_argument('--preview', default=None, help='保存一张变换后的预览图')
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    img = cv2.imread(args.image)
    if img is None:
        print('[h] 读不到图片：' + args.image)
        return 1

    if args.k:
        K = np.load(args.k)
        D = np.load(args.d) if args.d else np.zeros((4, 1))
        img = undistort_image(img, K, D, args.width, args.height,
                              args.focal_scale, args.size_scale)
        print('[h] 已去畸变 -> {}x{}  (fs={}, ss={})'.format(
            img.shape[1], img.shape[0], args.focal_scale, args.size_scale))
    else:
        expect = (int(args.width * args.size_scale),
                  int(args.height * args.size_scale))
        if img.shape[1::-1] != expect:
            print('[h] 警告：图片尺寸 {}x{} 与运行时期望的 {}x{} 不一致，'
                  '算出的 H 会对不上'.format(img.shape[1], img.shape[0],
                                            expect[0], expect[1]))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = find_corners(gray, args.bw, args.bh)
    if pts is None:
        print('[h] 没检测到 {}x{} 内角点。请确认棋盘格在画面中完整、'
              '数目正确，并试试 --bw/--bh 交换'.format(args.bw, args.bh))
        return 1
    print('[h] 检测到 {} 个内角点'.format(len(pts)))

    obj = board_object_points(args.bw, args.bh, args.square)
    H_board2img, inliers = cv2.findHomography(obj, pts, cv2.RANSAC, 3.0)
    if H_board2img is None:
        print('[h] 单应矩阵求解失败')
        return 1
    if inliers is not None and int(inliers.sum()) < len(pts):
        print('[h] 警告：{} 个角点被判为外点'.format(len(pts) - int(inliers.sum())))

    H_board2bev, square_px = board_to_bev_matrix(
        args.board_x, args.board_y, args.board_yaw, args.mm_per_px,
        args.bev_width, args.bev_height, args.square)

    H = H_board2bev @ np.linalg.inv(H_board2img)
    H /= H[2, 2]

    # ---- 自检：把检测到的角点投到鸟瞰图，看是否落在应有的位置 ----
    proj = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    expect = cv2.perspectiveTransform(
        obj.reshape(-1, 1, 2), H_board2bev).reshape(-1, 2)
    err = np.linalg.norm(proj - expect, axis=1)
    print('[h] 棋盘格在鸟瞰图中的理论边长 {:.2f} px，'
          '角点重投影误差 mean={:.2f} px max={:.2f} px'.format(
              square_px, err.mean(), err.max()))
    if err.mean() > 2.0:
        print('[h] 警告：误差偏大，检查 --board-x/--board-y/--board-yaw 与'
              '内参是否配套')

    print('[h] H =')
    for row in H:
        print('      [{: .6f} {: .6f} {: .6f}]'.format(*row))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.save(args.out, H)
        print('[h] 已保存 ' + args.out)
    else:
        default = 'camera_{}_H.npy'.format(args.camera)
        np.save(default, H)
        print('[h] 已保存 ' + os.path.abspath(default))

    if args.preview:
        warped = cv2.warpPerspective(img, H,
                                     (args.bev_width, args.bev_height))
        cv2.imwrite(args.preview, warped)
        print('[h] 预览图 ' + args.preview)
    return 0


if __name__ == '__main__':
    sys.exit(main())
