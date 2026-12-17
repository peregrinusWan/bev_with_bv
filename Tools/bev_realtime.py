#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实时环视鸟瞰图（Real-time Surround Bird's Eye View）

工程里只提供了 BevGenerator 这个类，没有可执行的实时脚本；本文件把它包成
"四路相机 -> 拼接 -> 显示" 的实时程序，采集、显示、存图一条龙。

相机按 front / back / left / right 的顺序传参，与
SurroundBirdEyeView/data/{front,back,left,right}/ 下的标定文件一一对应。

常用命令：
    # 1) 四路 USB 相机实时拼接（默认 0 1 2 3 号相机）
    python Tools/bev_realtime.py

    # 2) 指定相机 ID / 分辨率 / 显示参数（必须与标定时一致！）
    python Tools/bev_realtime.py --ids 0 1 2 3 --width 1280 --height 1024 \
        --bev-width 1000 --bev-height 1000 --car-width 250 --car-height 400

    # 3) 没有相机时，用工程自带示例图跑通流程 / 测帧率
    python Tools/bev_realtime.py --no-camera

    # 4) 无窗口自检（CI、远程桌面、只想要帧率数字）
    python Tools/bev_realtime.py --no-camera --headless --frames 30

    # 5) 相机识别：逐个打开 id 0..max-id，看哪一路是前/后/左/右
    python Tools/bev_realtime.py --probe

运行窗口内的快捷键：
    q / ESC  退出
    s        保存当前鸟瞰图到 --save-dir
    v        显示/隐藏四路原始画面
    b        切换 融合拼接(blend) 开/关（重建一次，约 1 秒）
    SPACE    暂停/继续刷新
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM_NAMES = ('front', 'back', 'left', 'right')
COLORS = {'front': (0, 255, 0), 'back': (0, 128, 255),
          'left': (255, 128, 0), 'right': (255, 0, 255)}

# 相机后端：auto = 先 DirectShow（MJPG 多路最稳），失败再交给 OpenCV 自己挑
BACKENDS = {
    'auto': (cv2.CAP_DSHOW, cv2.CAP_ANY),
    'dshow': (cv2.CAP_DSHOW,),
    'msmf': (cv2.CAP_MSMF,),
}


def import_bev_module():
    """导入 surroundBEV。它在 import 时就会解析 sys.argv，必须先屏蔽本脚本自己的参数。"""
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        if os.path.join(ROOT, 'SurroundBirdEyeView') not in sys.path:
            sys.path.insert(0, os.path.join(ROOT, 'SurroundBirdEyeView'))
        import surroundBEV  # noqa: E402
    finally:
        sys.argv = saved
    return surroundBEV


class CameraStream(threading.Thread):
    """一路相机的后台取流线程：永远保留最新一帧，主循环不会被慢相机阻塞。"""

    def __init__(self, name, index, width, height, fps, fallback=None,
                 backends=None, cap=None):
        super().__init__(daemon=True)
        self.name = name
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.fallback_path = fallback
        self.backends = tuple(backends) if backends else BACKENDS['auto']
        self.backend_name = ''
        self._cap0 = cap            # 探针阶段已经打开好的 cap，直接接手，不再重开
        self.frame = None
        self.real_camera = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._fails = 0

    # ---- 打开相机 -------------------------------------------------------
    def _open(self):
        for backend in self.backends:
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                # 高分辨率 USB 相机务必用 MJPG，否则带宽不够会掉到 5fps
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                try:
                    self.backend_name = cap.getBackendName()
                except Exception:
                    self.backend_name = ''
                return cap
            cap.release()
        return None

    def _fallback_frame(self):
        if self.fallback_path and os.path.exists(self.fallback_path):
            img = cv2.imread(self.fallback_path)
            if img is not None:
                if img.shape[1::-1] != (self.width, self.height):
                    img = cv2.resize(img, (self.width, self.height))
                return img
        img = np.full((self.height, self.width, 3), 40, np.uint8)
        cv2.putText(img, '{} camera {} offline'.format(self.name, self.index),
                    (20, self.height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255), 2)
        return img

    # ---- 线程主体 -------------------------------------------------------
    def run(self):
        cap = self._cap0
        self._cap0 = None
        if cap is None:
            cap = None if self.index < 0 else self._open()
        if cap is None:
            self.frame = self._fallback_frame()
            print('[bev] {}: 相机 {} 打开失败，使用静态图片占位'.format(self.name, self.index))
            return

        self.real_camera = True
        print('[bev] {}: 相机 {} 已打开 {}x{} {}'.format(
            self.name, self.index,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self.backend_name))

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                self._fails += 1
                if self._fails > 60:
                    print('[bev] {}: 连续读取失败，切换为静态图片'.format(self.name))
                    with self._lock:
                        self.frame = self._fallback_frame()
                    break
                time.sleep(0.005)
                continue
            self._fails = 0
            with self._lock:
                self.frame = frame
        cap.release()

    def latest(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self._stop.set()


def check_calibration_files(sb, names=CAM_NAMES):
    """检查 data/<name>/camera_<name>_{K,D,H}.npy 是否齐全，返回缺失列表。"""
    base = os.path.join(ROOT, 'SurroundBirdEyeView', 'data')
    missing = []
    for name in names:
        for tag in ('K', 'D', 'H'):
            path = os.path.join(base, name, 'camera_{}_{}.npy'.format(name, tag))
            if not os.path.exists(path):
                missing.append(path)
    return missing


def finish_to_size(frame, width, height):
    if frame.shape[1::-1] == (width, height):
        return frame, False
    return cv2.resize(frame, (width, height)), True


def load_order(path):
    """读 front/back/left/right -> 相机 ID 的映射文件。"""
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        order = {}
        for name in CAM_NAMES:
            if name in data:
                order[name] = int(data[name])
        return order
    except Exception:
        return {}


def resolve_ids(args):
    """优先级：--id-front/back/left/right > --order-file > --ids 的位置顺序。"""
    order = load_order(args.order_file)
    explicit = {'front': args.id_front, 'back': args.id_back,
                'left': args.id_left, 'right': args.id_right}
    ids, source = [], []
    for i, name in enumerate(CAM_NAMES):
        if explicit[name] is not None:
            ids.append(explicit[name]); source.append('命令行')
        elif name in order:
            ids.append(order[name]); source.append('映射文件')
        else:
            ids.append(args.ids[i]); source.append('--ids 位置')
    return ids, source


def _probe_try_open(idx, width, height, fps, backends):
    """顺序试开一路相机，只有真正读到一帧才算成功。

    返回 (cap, 后端名或失败原因, (w, h))；失败时 cap 为 None。
    """
    reason = '设备不存在，或被别的程序独占（USB 相机是独占的）'
    for api in backends:
        cap = cv2.VideoCapture(idx, api)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None:
            try:
                name = cap.getBackendName()
            except Exception:
                name = '?'
            return cap, name, frame.shape[1::-1]
        cap.release()
        reason = '能打开但读不到画面（分辨率/格式不支持，或 USB 带宽不够）'
    return None, reason, None


def probe_cameras(ids_to_scan, width, height, fps, save_dir, backends=None):
    """逐个 id 试开相机，只把真正打开的并排显示，用于确认"几号相机是哪个方向"。

    刻意"一次只开一路"：8 路同时抢 DirectShow 时，真实相机很容易被挤掉，
    表现就是 id0-7 全是 no signal / offline，而单独跑时四路都正常。
    """
    backends = tuple(backends) if backends else BACKENDS['auto']
    ids = list(ids_to_scan)
    print('[probe] 逐个探测 id {}（一次只开一路，{}x{} MJPG）'.format(
        ids, width, height))

    streams = []
    for idx in ids:
        cap, info, size = _probe_try_open(idx, width, height, fps, backends)
        if cap is None:
            print('[probe]   id={:<2d} 失败：{}'.format(idx, info))
            continue
        print('[probe]   id={:<2d} 打开成功：{} {}x{}'.format(
            idx, info, size[0], size[1]))
        cam = CameraStream('id{}'.format(idx), idx, width, height, fps, cap=cap)
        streams.append(cam)

    if not streams:
        print('[probe] 一个相机都没打开，按顺序排查：')
        print('         1) 先关掉正在跑的 bev_realtime.py / 相机软件 —— USB 相机是独占的，')
        print('            同一路被别的进程占着，这里就只剩"打不开"；')
        print('         2) 设备管理器 -> 照相机：确认相机在、没有黄色感叹号、隐私开关没关；')
        print('         3) 换后端试：--backend msmf（默认先 DSHOW 再 ANY）；')
        print('         4) 换 USB 口、绕开 Hub：四路 1280x960 MJPG 建议分到不同控制器。')
        return 1

    for cam in streams:
        cam.start()
    deadline = time.time() + 6.0
    while time.time() < deadline and any(c.frame is None for c in streams):
        time.sleep(0.05)

    ok_ids = [c.index for c in streams if c.real_camera]
    print('[probe] 可用相机: {}（共 {} 路）'.format(ok_ids, len(streams)))

    tile_w, tile_h = 460, 345
    cols = 2 if len(streams) <= 4 else 3
    rows = (len(streams) + cols - 1) // cols
    sheet = None
    try:
        while True:
            tiles = []
            for cam in streams:
                frame = cam.latest()
                if frame is None:
                    frame = np.full((tile_h, tile_w, 3), 30, np.uint8)
                    cv2.putText(frame, 'id {}  no signal'.format(cam.index),
                                (18, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 0, 255), 2)
                    real_size = (0, 0)
                else:
                    real_size = frame.shape[1::-1]
                    frame = cv2.resize(frame, (tile_w, tile_h))
                alive = cam.real_camera
                color = (0, 255, 0) if alive else (0, 0, 255)
                cv2.rectangle(frame, (0, 0), (tile_w - 1, tile_h - 1), color, 2)
                cv2.putText(frame, 'id={}'.format(cam.index), (14, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6)
                cv2.putText(frame, 'id={}'.format(cam.index), (14, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                cv2.putText(frame, '{} {}x{}'.format(
                    cam.backend_name, real_size[0], real_size[1]),
                    (14, tile_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
                tiles.append(frame)
            while len(tiles) < rows * cols:
                tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
            sheet_rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
            sheet = np.vstack(sheet_rows)
            # 底部单独留一条提示栏，避免和每个格子的分辨率文字叠在一起
            sheet = np.vstack([sheet, np.zeros((38, sheet.shape[1], 3), np.uint8)])
            cv2.putText(sheet, 'q:quit   s:save   (cover a lens to tell them apart)',
                        (12, sheet.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.namedWindow('probe', flags=cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.imshow('probe', sheet)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord('q')):
                break
            if key == ord('s') and sheet is not None:
                os.makedirs(save_dir, exist_ok=True)
                path = os.path.join(save_dir, 'camera_probe.jpg')
                cv2.imwrite(path, sheet)
                print('[probe] 已保存 ' + path)
    finally:
        for cam in streams:
            cam.stop()
        cv2.destroyAllWindows()
    print('[probe] 确认后这样跑：python Tools\\\\bev_realtime.py '
          '--id-front A --id-back B --id-left C --id-right D')
    return 0


def main():
    ap = argparse.ArgumentParser(
        description='Real-time surround-view BEV from four fisheye cameras')
    ap.add_argument('--ids', nargs=4, type=int, default=[0, 1, 2, 3],
                    help='四路相机 ID，顺序为 front back left right（默认 0 1 2 3）')
    ap.add_argument('--id-front', type=int, default=None, help='前视相机 ID')
    ap.add_argument('--id-back', type=int, default=None, help='后视相机 ID')
    ap.add_argument('--id-left', type=int, default=None, help='左视相机 ID')
    ap.add_argument('--id-right', type=int, default=None, help='右视相机 ID')
    ap.add_argument('--order-file', default=os.path.join(ROOT, 'Tools', 'camera_order.json'),
                    help='相机 ID 映射文件，默认 Tools/camera_order.json')
    ap.add_argument('--save-order', action='store_true',
                    help='把当前的 front/back/left/right ID 映射写进 --order-file')
    ap.add_argument('--probe', action='store_true',
                    help='相机识别模式：把 0..--max-id 全部打开并排显示，看哪一路是哪一路')
    ap.add_argument('--max-id', type=int, default=7, help='--probe 扫描到的最大 ID')
    ap.add_argument('--backend', choices=sorted(BACKENDS), default='auto',
                    help='相机后端：auto=先 DSHOW 再 ANY，dshow=只用 DirectShow，'
                         'msmf=只用 Media Foundation')
    ap.add_argument('--width', type=int, default=None,
                    help='相机原始宽度（默认取 surroundBEV.py 里的 -fw）')
    ap.add_argument('--height', type=int, default=None,
                    help='相机原始高度（默认取 surroundBEV.py 里的 -fh）')
    ap.add_argument('--fps', type=int, default=30, help='相机采集帧率')
    ap.add_argument('--bev-width', type=int, default=None, help='鸟瞰图宽度（默认取 -bw）')
    ap.add_argument('--bev-height', type=int, default=None, help='鸟瞰图高度（默认取 -bh）')
    ap.add_argument('--car-width', type=int, default=None, help='车辆/平台图宽度（默认取 -cw）')
    ap.add_argument('--car-height', type=int, default=None, help='车辆/平台图高度（默认取 -ch）')
    ap.add_argument('--focal-scale', type=float, default=None,
                    help='去畸变焦距缩放（默认取 -fs，必须与 H 标定时一致）')
    ap.add_argument('--size-scale', type=float, default=None,
                    help='去畸变画幅缩放（默认取 -ss，必须与 H 标定时一致）')
    ap.add_argument('--blend', action='store_true', help='启用融合拼接（接缝更平滑，稍慢）')
    ap.add_argument('--balance', action='store_true', help='启用亮度/色彩平衡')
    ap.add_argument('--car-image', default=None,
                    help='车辆俯视图，默认 SurroundBirdEyeView/data/car.jpg')
    ap.add_argument('--no-car', action='store_true', help='不叠加车辆图片')
    ap.add_argument('--no-fill', action='store_true',
                    help='不填充盲区（默认会把看不见的地面涂成地面色，避免出现纯黑）')
    ap.add_argument('--no-camera', action='store_true', help='不打开相机，用示例图片跑')
    ap.add_argument('--images', nargs=4, default=None,
                    metavar=('FRONT', 'BACK', 'LEFT', 'RIGHT'),
                    help='--no-camera 时使用的四张图')
    ap.add_argument('--save-dir', default=os.path.join(ROOT, 'bev_runs'),
                    help='按 s 保存鸟瞰图的目录')
    ap.add_argument('--headless', action='store_true', help='不开窗口（自检/测帧率）')
    ap.add_argument('--frames', type=int, default=0,
                    help='headless 模式下跑多少帧后退出，0 表示无限')
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    if args.probe:
        return probe_cameras(range(0, args.max_id + 1),
                             args.width or 1280, args.height or 960,
                             args.fps, args.save_dir,
                             backends=BACKENDS[args.backend])

    sb = import_bev_module()

    # ---- 未显式指定的参数一律沿用 surroundBEV.py 的默认值（保证只改一处）----
    if args.width is None:
        args.width = sb.FRAME_WIDTH
    if args.height is None:
        args.height = sb.FRAME_HEIGHT
    if args.bev_width is None:
        args.bev_width = sb.BEV_WIDTH
    if args.bev_height is None:
        args.bev_height = sb.BEV_HEIGHT
    if args.car_width is None:
        args.car_width = sb.CAR_WIDTH
    if args.car_height is None:
        args.car_height = sb.CAR_HEIGHT
    if args.focal_scale is None:
        args.focal_scale = sb.FOCAL_SCALE
    if args.size_scale is None:
        args.size_scale = sb.SIZE_SCALE

    # ---- 把参数灌进 surroundBEV 的全局 args（BevGenerator 初始化时才会读取）----
    sb.args.FRAME_WIDTH = args.width
    sb.args.FRAME_HEIGHT = args.height
    sb.args.BEV_WIDTH = args.bev_width
    sb.args.BEV_HEIGHT = args.bev_height
    sb.args.CAR_WIDTH = args.car_width
    sb.args.CAR_HEIGHT = args.car_height
    sb.args.FOCAL_SCALE = args.focal_scale
    sb.args.SIZE_SCALE = args.size_scale
    sb.args.BLEND_FLAG = bool(args.blend)
    sb.args.BALANCE_FLAG = bool(args.balance)

    missing = check_calibration_files(sb)
    if missing:
        print('[bev] 警告：以下标定文件缺失，程序会在加载时崩溃：')
        for path in missing:
            print('       ' + os.path.relpath(path, ROOT))
        print('[bev] 请先按 README 完成内参/外参标定，或把文件放进 '
              'SurroundBirdEyeView/data/<front|back|left|right>/')
        return 1

    # ---- 相机 ID 映射 ----
    cam_ids, id_source = resolve_ids(args)
    print('[bev] 相机映射（可用 --probe 确认）:')
    for name, idx, src in zip(CAM_NAMES, cam_ids, id_source):
        print('       {:<5s} <- 相机 {}   ({})'.format(name, idx, src))
    if args.save_order:
        data = dict(zip(CAM_NAMES, cam_ids))
        with open(args.order_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print('[bev] 映射已写入 ' + os.path.relpath(args.order_file, ROOT))

    for name in CAM_NAMES:
        k = np.load(os.path.join(ROOT, 'SurroundBirdEyeView', 'data', name,
                                 'camera_{}_K.npy'.format(name)))
        d = np.load(os.path.join(ROOT, 'SurroundBirdEyeView', 'data', name,
                                 'camera_{}_D.npy'.format(name)))
        print('[bev] {:<5s} f=({:.1f},{:.1f}) c=({:.1f},{:.1f})  D={}'.format(
            name, k[0, 0], k[1, 1], k[0, 2], k[1, 2],
            np.array2string(np.ravel(d), precision=4, suppress_small=True)))

    # ---- 车辆图片 ----
    car = None
    if not args.no_car:
        car_path = args.car_image or os.path.join(
            ROOT, 'SurroundBirdEyeView', 'data', 'car.jpg')
        if os.path.exists(car_path):
            car = cv2.imread(car_path)
            if car is not None:
                car = sb.padding(car, args.bev_width, args.bev_height)
        else:
            print('[bev] 车辆图片不存在，跳过：' + car_path)

    # ---- 生成器 ----
    t0 = time.time()
    bev = sb.BevGenerator(blend=args.blend, balance=args.balance)
    print('[bev] BevGenerator 初始化 {:.2f}s  (blend={}, balance={})'.format(
        time.time() - t0, args.blend, args.balance))

    # ---- 取流 ----
    sample = [os.path.join(ROOT, 'SurroundBirdEyeView', 'data', n, n + '.jpg')
              for n in CAM_NAMES]
    images = args.images if args.images else sample
    cams = {}
    for i, name in enumerate(CAM_NAMES):
        idx = -1 if args.no_camera else cam_ids[i]
        cam = CameraStream(name, idx, args.width, args.height, args.fps,
                           fallback=images[i], backends=BACKENDS[args.backend])
        cams[name] = cam
        cam.start()

    deadline = time.time() + 5.0
    while time.time() < deadline and any(c.frame is None for c in cams.values()):
        time.sleep(0.02)
    for name, cam in cams.items():
        if cam.frame is None:
            print('[bev] {}: 5 秒内无画面，使用静态图片'.format(name))
            with cam._lock:
                cam.frame = cam._fallback_frame()

    # ---- 主循环 ----
    os.makedirs(args.save_dir, exist_ok=True)
    show_raw = False
    paused = False
    frames = 0
    fps_t = time.time()
    fps = 0.0
    last = None
    warned_size = False
    cov_cache = [None]
    fill_color = [None]

    try:
        while True:
            raw = []
            for name in CAM_NAMES:
                frame = cams[name].latest()
                frame, resized = finish_to_size(frame, args.width, args.height)
                if resized and not warned_size:
                    print('[bev] 警告：{} 画面尺寸与 --width/--height 不一致，已缩放。'
                          '内参不会随之改变，鸟瞰图会不准'.format(name))
                    warned_size = True
                raw.append(frame)

            if last is None or not paused:
                t = time.time()
                last = bev(raw[0], raw[1], raw[2], raw[3])
                if not args.no_fill:
                    if cov_cache[0] is None:
                        cov_cache[0] = sb.coverage_mask(bev, list(raw))
                        hole = (~cov_cache[0]).astype(np.uint8)
                        ring = cv2.dilate(hole, np.ones((81, 81), np.uint8)).astype(bool) \
                            & cov_cache[0]
                        if ring.any():
                            fill_color[0] = np.median(
                                last[ring].reshape(-1, 3), axis=0).astype(int).tolist()
                        else:
                            fill_color[0] = (150, 150, 150)
                        print('[bev] 盲区 {:.1f}%，填充色 BGR={}'.format(
                            100.0 * (~cov_cache[0]).sum() / cov_cache[0].size, fill_color[0]))
                    last = sb.fill_unknown(last, cov_cache[0], mode='color',
                                           color=fill_color[0])
                    last = sb.overlay_icon(last, car)
                cost = (time.time() - t) * 1000.0
                cost_sum[0] += cost
                cost_n[0] += 1
                frames += 1
                if time.time() - fps_t >= 1.0:
                    fps = frames / (time.time() - fps_t)
                    frames = 0
                    fps_t = time.time()

            if not args.headless:
                disp = last.copy()
                cv2.putText(disp, 'BEV {:.1f} fps  blend={} balance={}'.format(
                    fps, int(args.blend), int(args.balance)),
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(disp, 'q:quit  s:save  v:raw  b:blend  SPACE:pause',
                            (10, args.bev_height - 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 255), 2)
                cv2.imshow('BEV', disp)

                if show_raw:
                    w, h = 320, 256
                    tiles = []
                    for name, frame in zip(CAM_NAMES, raw):
                        tile = cv2.resize(frame, (w, h))
                        cv2.putText(tile, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, COLORS[name], 2)
                        tiles.append(tile)
                    cv2.imshow('raw (front|back|left|right)',
                               np.hstack(tiles))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord('s') and last is not None:
                    path = os.path.join(args.save_dir, 'bev_{}.jpg'.format(
                        datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]))
                    cv2.imwrite(path, last)
                    print('[bev] 已保存 ' + path)
                elif key == ord('v'):
                    show_raw = not show_raw
                    if not show_raw:
                        cv2.destroyWindow('raw (front|back|left|right)')
                elif key == ord('b'):
                    args.blend = not args.blend
                    sb.args.BLEND_FLAG = bool(args.blend)
                    print('[bev] 重建拼接器，blend={} ...'.format(args.blend))
                    t0 = time.time()
                    bev = sb.BevGenerator(blend=args.blend, balance=args.balance)
                    print('[bev] 完成 {:.2f}s'.format(time.time() - t0))
                elif key == 32:
                    paused = not paused
            # headless 模式：跑够帧数就退出
            if args.headless and last is not None:
                headless_frames[0] += 1
                if args.frames and headless_frames[0] >= args.frames:
                    break
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        for cam in cams.values():
            cam.stop()
        if not args.headless:
            cv2.destroyAllWindows()

    if last is not None:
        if cost_n[0]:
            print('[bev] 平均耗时 {:.2f} ms/帧 (~{:.1f} fps, 共 {} 帧)'.format(
                cost_sum[0] / cost_n[0], 1000.0 / (cost_sum[0] / cost_n[0]),
                cost_n[0]))
        path = os.path.join(args.save_dir, 'bev_last.jpg')
        cv2.imwrite(path, last)
        print('[bev] 结束，最后一帧已保存 ' + path)
    return 0


headless_frames = [0]
cost_sum = [0.0]
cost_n = [0]


if __name__ == '__main__':
    sys.exit(main())
