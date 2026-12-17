两个脚本都已跑通。下面是完整答案。

---

# 先说结论

这个工程贡献的是**算法类**（`BevGenerator`）和**三段式标定流程**，但**没有可直接运行的实时程序**，也没有一键演示脚本。我按你的需求补了两个工具：

| 文件 | 作用 |
|---|---|
| `Tools/bev_realtime.py` | 实时读取四路相机，完成拼接并以窗口显示，带快捷键与帧率统计；没有相机时可用示例图片跑通 |
| `Tools/h_from_ground.py` | 备用方案：没有无人机俯拍图时，用地面棋盘格直接解算外参 H |

标定本身用的是工程原有的 `Tools/collect.py` + `IntrinsicCalibration` + `ExtrinsicCalibration`。

## 0. 环境（必须先解决）

系统默认的 `python` 是 `D:\conda\python.exe` 3.13.5，**没装 opencv**，直接运行会报 `ModuleNotFoundError: cv2`。工程已有的运行时是 conda 环境 `bev_dev`（cpython-310，opencv 4.5.5）：

```powershell
conda activate bev_dev
# 或者每次都用全路径
D:\conda_envs\bev_dev\python.exe ...
```

下文命令都在仓库根目录 `D:\.research_project\Bev_dev\CameraCalibration-master` 下执行。

## 1. 内参标定（前后左右各做一次）

**为什么必须做**：鱼眼畸变很重，只有先把它掰成针孔图像，外参才能用"单应矩阵"这种简单的平面映射来描述。工程里这两步是强绑定的。

### 1.1 采集（用你指定的 collect.py）

```powershell
mkdir .\IntrinsicCalibration\data_front
python Tools\collect.py -type image -id 0 -path .\IntrinsicCalibration\data_front -name intri
```

- `-path` 目录**必须先存在**，否则直接抛 `save path not exist`。
- 操作：`SPACE` 抓拍，`Y` 确认保存，`N` 丢弃，`ESC` 退出；文件名为 `camera0_intri0.jpg`、`camera0_intri1.jpg`……
- `-id` 就是 OpenCV 相机序号。四路相机谁是谁得自己确认：一路一路试 `-id 0/1/2/3`，看画面朝向，记下 front=?, back=?, left=?, right=?。
- 采集质量决定一切：棋盘格要**扫遍整个画面**，近、中、远都要有，四角都要覆盖到，倾斜 20°~45°，拍 20~30 张。鱼眼边缘的像素最需要样本，只拍正中间的话，边缘会严重欠拟合。

### 1.2 标定

```powershell
python IntrinsicCalibration\intrinsicCalib.py -input image -type fisheye ^
  -path .\IntrinsicCalibration\data_front -image camera0_intri ^
  -num 10 -bw 7 -bh 6 -size 100 -fw 1280 -fh 1024
```

- `-image` 是**文件名子串**匹配（源码里用 `NAME in filename`），所以填 `camera0_intri` 就能匹配上所有 `camera0_intri*.jpg`。
- `-bw/-bh` 是**内角点数**（列×行），不是方格数。你那块板看图是 7×5 内角点，注意别填成 8×6。
- `-size` 是方格实际边长(mm)，对 K 本身几乎没影响，但填准一些没坏处。
- `-num` 是最少有效帧数，`auto` 模式会自动从 `-path` 里挑合格的帧。
- `-fw/-fh` 要等于相机实际输出分辨率，**并且要和实时运行时一致**。

### 1.3 结果大概什么样

我用工程自带的样例数据实跑的结果（1280×1024）：

```
K = [[349.5,   0.0, 604.2],
     [  0.0, 347.7, 531.0],
     [  0.0,   0.0,   1.0]]
D = [-0.0358, 0.0064, -0.0045, 0.0004]
RMS reprojection error = 0.044 px
```

判读标准：

- `fx ≈ fy`（差 2% 以内正常，差太多说明采集有问题）。
- `cx ≈ 宽度/2`、`cy ≈ 高度/2`（样例里 cy=531 而 1024/2=512，偏 19 px 属正常装配/裁切偏差）。
- **重投影误差 < 0.5 px 算合格，> 1 px 必须重拍**。这是唯一靠谱的验收指标。
- 180° 鱼眼 `fx` 会明显小于 `W/2`（样例 349 vs 640），这是正常的——鱼眼就是"焦距短、视野大"。

### 1.4 产物放哪

`main()` 只把两个小文件存到**当前工作目录**，且用数字 ID 命名：

```
camera_1_K.npy   ->  (3,3) float64
camera_1_D.npy   ->  (4,1) float64
```

`-id` 是整数类型，不能直接写成 `front`，所以**必须手动重命名并搬走**（四路各来一遍，共 8 个文件）：

```
SurroundBirdEyeView\data\front\camera_front_K.npy
SurroundBirdEyeView\data\front\camera_front_D.npy
SurroundBirdEyeView\data\back\camera_back_K.npy
SurroundBirdEyeView\data\back\camera_back_D.npy
SurroundBirdEyeView\data\left\camera_left_K.npy      ...
SurroundBirdEyeView\data\right\camera_right_K.npy    ...
```

文件名规则是 `Camera` 类里写死的 `data/{name}/camera_{name}_{K|D|H}.npy`，一个字都不能错。

## 2. 外参标定（四路一次性拍完）

外参这一步，工程的做法是：在**一张从正上方拍的照片**和**一路相机的去畸变图**之间，用同一块棋盘格建立单应关系；因为棋盘格落在地面平面上，所以这个单应关系就等价于"图像→鸟瞰图"的映射。

### 2.1 布置现场

1. 车停正，四个相机各自能看到的**前、后、左、右地面**上，各放一块棋盘格（离车 2~3 m，尽量放在该相机画面的**中心偏下**位置，避开鱼眼最边缘）。
2. 棋盘格平贴地面，四角压实别翘边。
3. 找无人机（或者吊臂/长杆/脚手架）在**车正上方**垂直向下拍一张：车身在画面正中，四块板全部完整入镜。分辨率随意，后面统一到 1000×1000。

### 2.2 生成"源图"（关键，也最容易错）

源图必须是**用运行时相同的 `fs/ss` 去畸变后的图**，因为 H 的作用域就是这个尺寸的图像。运行时默认 `FOCAL_SCALE=1`、`SIZE_SCALE=2`，所以源图是 2560×2048：

```powershell
python Tools\undistort.py -width 1280 -height 1024 -focalscale 1 -sizescale 2 ^
  -path_read .\ExtrinsicCalibration\data_front ^
  -path_save .\ExtrinsicCalibration\data_front ^
  -path_k SurroundBirdEyeView\data\front\camera_front_K.npy ^
  -path_d SurroundBirdEyeView\data\front\camera_front_D.npy
```

用相机拍一张能同时看到棋盘格的地面照放进 `path_read`，跑完就得到 2560×2048 的去畸变图。四路各做一次。

顺带可以验证一下：去畸变后棋盘格应该是**正方形**、地面的直线应该是**直线**，这两点不对说明内参有问题。

### 2.3 准备一对图

- `img_src_front.jpg`：上面去畸变得到的 2560×2048 图。
- `img_dst_front.jpg`：俯拍图缩放到 1000×1000，然后**用图片工具把另外三块板涂掉**，只留 front 对应的那块（工程 README 里说的"涂抹"就是指这个）。

### 2.4 求解 H

```powershell
python ExtrinsicCalibration\extrinsicCalib.py ^
  -path .\ExtrinsicCalibration\data_front ^
  -src img_src_front -dst img_dst_front ^
  -bw 7 -bh 6 -center True -scale True -size 10
```

- `-center True`：弹出窗口后**按住左键拉一个框把车身框住**，按 `y` 确认，程序整体平移俯拍图，让车中心落到画布中心。**这一步是四路能拼上的前提**。
- `-scale True`：程序量出俯拍图里棋盘格方格的像素边长，整体缩放到 `-size` 像素（默认 10），四路用同一比例，鸟瞰图才是统一尺度。缩放后 `-size 10` + 方格 100 mm，就等价于 **1 px = 1 cm**，1000×1000 覆盖 10 m×10 m。

我在样例数据上复算的结果（可直接拿来对照量级）：

```
H = [[ 0.0683, -0.5758, 414.7],
     [ 0.00089, -0.7561, 632.2],
     [ -8.2e-07, -1.15e-03, 1.0]]
角点平均对齐误差 0.29 px（42 个角点）
```

判读标准：`H[2,2]≈1`、第三行前两个元素接近 0、左上 2×2 的量级在 0.06/0.57 附近；**角点对齐误差 1 px 以内算好，3 px 以上说明俯拍图角度偏了或者板放歪了**。

产物同样是 CWD 里的 `camera_1_H.npy`（3,3），**手动改名**：

```
SurroundBirdEyeView\data\front\camera_front_H.npy
SurroundBirdEyeView\data\back\camera_back_H.npy
SurroundBirdEyeView\data\left\camera_left_H.npy
SurroundBirdEyeView\data\right\camera_right_H.npy
```

### 2.5 一致性清单（翻车基本都在这里）

H 的定义域是"2560×2048 的去畸变图"，值域是"1000×1000 画布"。下面五组参数，**标定和运行时必须完全一致**，改一个就要重标：

| 参数 | 标定时 | 运行时 |
|---|---|---|
| 相机分辨率 | `-fw 1280 -fh 1024` | `FRAME_WIDTH/HEIGHT` |
| 去畸变焦距缩放 | `-focalscale 1` | `FOCAL_SCALE=1` |
| 去畸变画幅缩放 | `-sizescale 2` | `SIZE_SCALE=2` |
| 鸟瞰图画布 | 1000×1000 | `BEV_WIDTH/HEIGHT` |
| 地面比例 | `-size 10`（1px=1cm） | 由 H 自带 |

## 3. 方案 B：借不到无人机怎么办

`Tools/h_from_ground.py` 用纯几何的办法绕开俯拍图：棋盘格就铺在地面上，它的平面**就是**地面平面，于是

```
地面棋盘格 --(角点 DLT)--> 去畸变图像
地面棋盘格 --(相似变换)--> 鸟瞰图像素
两者复合 => 图像->鸟瞰图 的 H
```

只需要量两个数，不需要知道相机外参、也不需要 K：

1. 棋盘格**内角点阵中心**到车中心的纵向距离 `--board-x`（车头方向为正，车后为负）；
2. 横向偏移 `--board-y`（车辆左侧为正）；
3. 板的长边与车身轴线对齐 → `--board-yaw 0`。

```powershell
python Tools\h_from_ground.py --camera front ^
  --image .\ExtrinsicCalibration\data_front\raw_front.jpg ^
  --k SurroundBirdEyeView\data\front\camera_front_K.npy ^
  --d SurroundBirdEyeView\data\front\camera_front_D.npy ^
  --bw 7 --bh 6 --square 100 ^
  --board-x 2500 --board-y 0 --board-yaw 0 ^
  --out SurroundBirdEyeView\data\front\camera_front_H.npy ^
  --preview preview_front.jpg
```

脚本会自动去畸变、检测角点、输出重投影误差；我用工程自带数据做了往返验证，重算出的 H 与工程自带 H 在 42 个角点上**平均偏差 0.42 px**，数学是对的。

坐标约定（已实测确认，和 `surroundBEV.py` 一致）：**车头朝上（v 减小），车辆左侧朝左（u 减小），车中心在画布正中**。

## 4. 目录最终长什么样

```
CameraCalibration-master\
├─ SurroundBirdEyeView\
│  ├─ surroundBEV.py
│  └─ data\
│     ├─ car.jpg
│     ├─ front\  camera_front_K.npy  camera_front_D.npy  camera_front_H.npy  front.jpg
│     ├─ back\   camera_back_K.npy   camera_back_D.npy   camera_back_H.npy   back.jpg
│     ├─ left\   camera_left_K.npy   camera_left_D.npy   camera_left_H.npy   left.jpg
│     └─ right\  camera_right_K.npy  camera_right_D.npy  camera_right_H.npy  right.jpg
├─ IntrinsicCalibration\   ExtrinsicCalibration\   Tools\
```

`data/{name}/{name}.jpg` 是给"只用图片演示"的 `main()` 用的，放一张该相机的静态图即可。

## 5. 展示鸟瞰图

`main.py` 会先跑两段标定再出图，没有相机就崩，所以直接调模块：

```powershell
cd SurroundBirdEyeView
python surroundBEV.py
```

注意**必须 `cd` 进去**：`main()` 里读的是 `./data/front/front.jpg` 这种相对路径，在根目录跑会找不到文件。窗口出来按任意键关闭，同时在该目录下写出 `surround.jpg`。

四路图片按 front→back→left→right 的顺序拼接，`Mask` 按固定几何切出四块扇形区域，`blend=True` 时改用逐像素距离加权融合，接缝会平滑很多。

我用工程自带样例跑出来的效果（`blend=True`）：

![示例鸟瞰图](bev_runs/bev_last.jpg)

车在正中间，四周是拼接出来的地面，黄色箭头朝上即车头方向。远端那种**放射状拉伸**是这类纯单应方法的正常现象：一片像素被硬拉到了相机根本看不到的地面区域。真实数据里有效地面区域内是清楚的，只有边角会这样。

## 6. 实时运行

工程没有现成的实时脚本，用我补的这个：

```powershell
python Tools\bev_realtime.py --ids 0 1 2 3
```

参数顺序固定为 **front back left right**，`--ids` 填对应的相机序号。完整参数（分辨率、画布尺寸、车辆图、fs/ss）都要与标定一致：

```powershell
python Tools\bev_realtime.py --ids 2 0 3 1 --width 1280 --height 1024 ^
  --bev-width 1000 --bev-height 1000 --car-width 250 --car-height 400 ^
  --focal-scale 1 --size-scale 2 --blend
```

窗口里的操作：

| 键 | 作用 |
|---|---|
| `q` / `ESC` | 退出 |
| `s` | 保存当前鸟瞰图到 `bev_runs\` |
| `v` | 显示/隐藏四路原始画面（用来核对有没有接反） |
| `b` | 切换融合拼接开关（重建约 0.7 s） |
| `SPACE` | 暂停/继续 |

上车前的操作顺序建议这样：

1. **先不接相机**，验证整条链路和标定文件：`python Tools\bev_realtime.py --no-camera`，能看到完整鸟瞰图说明 K/D/H 都对。
2. **一路一路接**，用 `v` 确认 `front/back/left/right` 没接反。接反了鸟瞰图会出现"车头方向是后视画面"的诡异效果。
3. 全部接上后看帧率叠加值。四路 USB 相机同时开 1280×1024 很吃带宽，脚本已经强制 MJPG + `BUFFERSIZE=1`；如果某一路掉帧，把它插到另一个 USB 控制器（不同根集线器）上，或降到 1280×720（**降分辨率必须重标内参和 H**）。

实测性能（1000×1000，本机，不含相机 I/O）：

| 模式 | 单帧耗时 | 等效帧率 |
|---|---|---|
| 硬切拼接 | 11.8 ms | ~85 fps |
| 融合拼接 | 26.4 ms | ~38 fps |
| 融合 + 亮度/色彩平衡 | 54.5 ms | ~18 fps |

瓶颈在 `BlendMask` 的逐像素加权和 `color_balance`，都不走向量化。所以默认用 `--blend` 就好，`--balance` 只在四路曝光差得离谱时才开。

## 7. 几个必踩的坑

1. **用错解释器**：系统 python 没有 cv2，报 `No module named cv2` 就是这个原因。
2. **采集目录没建**：`collect.py` 直接抛 `save path not exist`。
3. **npy 存到了当前目录**：两个标定脚本都是 `np.save` 到 CWD，不是 `data/`，也不带相机名，必须手搬手改。
4. **`-bw/-bh` 填成方格数**：是内角点数。7×5 的板填 `-bw 7 -bh 5`。
5. **分辨率/缩放不一致**：标定用 1280×1024 + ss=2，运行改成别的，H 立刻失效，表现为鸟瞰图整体缩放错、接缝错位。
6. **四路 `-center` 点得不一样**：每个相机各自点车中心，点位差几十像素，四路拼起来就会重影。
7. **棋盘格只拍画面中间**：鱼眼边缘欠拟合，去畸变后边缘仍然弯，鸟瞰图远端会扭。

要不要我把这套流程也写进 `Tools/README.md`，方便以后换车复用？