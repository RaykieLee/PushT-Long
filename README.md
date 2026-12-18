# INTACT-JEPA 连续推积木

[观看 43 秒演示](./PushT-Long.mp4)

先看第一组中模型如何从左下角推动积木并转向。第二组只把左上方圆柱向右移了 32 个仿真单位。绿色虚线分别表示蓝色推杆与深色积木要达到的姿态，橙色圆柱会阻挡两者。白色小点是当前阶段重新观察的位置。

## 启动

解压到可写文件夹，使用 64 位 Python 3.11 或 3.12。内含原始运行记录，回放无需权重。首次使用 --run 时从 Hugging Face 下载约 310 MB 的官方压缩包，校验 SHA-256 后仅保留约 80 MB 的 PushT 权重。也可提前将原演示包中的 weights_epoch_1.pt 放到项目根目录。首次启动在当前目录创建 .jepa-venv 并联网安装依赖，请留出约 3 GB 空间。之后推理和播放都在本地进行。

- Windows 双击 start.bat 播放已记录的轨迹。要按当前配置重新推理，在解压目录的 PowerShell 执行下方第一条命令。
- Linux 桌面使用 sh start.sh 播放，使用 sh start.sh --run 重新推理。
- 按 1 或 2 选组，空格暂停，方向键前后移动半秒，R 重播，Esc 关闭。左右两边各自达标后进入下一目标，某边若超时会停在最终位置。
- Linux Python 3.12 CPU 上已测试模型推理与逐帧渲染。Windows 启动脚本和桌面键盘交互尚未实机验证。

```powershell
.\start.bat --run
```

不需要显示器时，运行 python setup_demo.py --run --test 完成四次全新推理和结果检查。仅 --test 会检查已有记录。--run 会覆盖对应的 .json.out 结果文件。另装 ffmpeg 后可用虚拟环境中的 Python 运行 compare.py 导出视频。

## 改动环境

| 对比 | 左侧配置 | 右侧配置 |
|---|---|---|
| 从角落推回中央 | 4949.json | o3.json |
| 只移动一根圆柱 | B.json | C.json |

每个配置中 posts 数组的每一项为 [圆心 x, 圆心 y, 半径]。场地为 512 × 512，原点在左上角，向右和向下为正方向。建议先把 C.json 的第一根柱子横坐标从 74 改成 58，再带 --run 启动。保持各柱子、起点和目标姿态互不重叠。修改布局后 compare.py 的标题仍描述原始实验，另行导出时请同步改标题。

case.start 和 case.goals 的字段顺序为推杆 x、y，积木参考点 x、y，积木角度（弧度），推杆 x、y 速度。目标图只使用前五项。成对比较时左右起点和七个目标须相同。用 limit 可在顶层设置每段的步数上限，取 5 的正整数倍，默认 60。单独运行一个配置可在已配置的虚拟环境执行 python long_run.py B.json。

## 实验方法和限制

起点及七个目标取自 LeWM PushT 演示数据中第 4949 和 3838 号片段（编号从 0 开始），沿原片段时间轴等间距取样。每段目标由外部程序按顺序提供。模型每次只接收当前画面、本段目标画面与之前五次动作，开局动作历史为零。它不读取专家动作和后续目标。每次用 Direct 模式预测 25 步，执行前 5 步或到达本段目标即重新观察。到达条件为积木与推杆联合位置误差小于 20 个仿真单位，积木角度误差小于 20 度。各段沿用同一物理场景、速度与动作历史。超时即结束整局。

积木与圆柱之间的碰撞由 Pymunk 计算。原推杆是运动学物体，因此每 0.01 秒额外将越界或穿入圆柱的推杆位置约束在边界外。两张模型输入图都画有圆柱。可视化按真实仿真状态重新绘制，未将预测向量解码成视频。每个控制步对应 10 个物理子步。输出中 passed 是累计达标步数，decisions 记录推理时刻，actions 是模型给出的指令，trace 是物理子步轨迹，blocked 为推杆受圆柱约束的子步编号。样例经过筛选，不适合估计通用避障成功率。

## 来源

- [浙大团队 INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9)，保留原始 jepa.py 与 module.py。
- [官方 INTACT 权重](https://huggingface.co/INTACT-JEPA/INTACT/blob/51a7ad90193c69b8e247a1cf434d90d4a416ae1f/INTACT/MANIFEST.json)，PushT E1 单任务 seed 0。engine.py 在本地验证 SHA-256 后加载。没有再训练。
- [LeWM PushT](https://huggingface.co/datasets/quentinll/lewm-pusht) 的[数值转换版](https://huggingface.co/datasets/JU9999/lewm_pusht_64px/tree/dc1f324f06d15c3108217e07c5d9779c136c6751)，使用状态及动作标准化统计。
- [stable-worldmodel 0.1.0](https://pypi.org/project/stable-worldmodel/0.1.0/) 的 PushT 模块和相关辅助函数。字体为 Noto Sans CJK SC 子集。授权说明见 licenses 目录。
