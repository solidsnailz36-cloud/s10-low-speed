# 山猫 S10 低速控制 V1

> **尚未完成实体山猫S10真机部署与实测，所有定量结论均基于仿真与C++部署接口实测，最终实机表现以官方真机验收为准。**

**[公开仓库 · V1.0.0](https://github.com/solidsnailz36-cloud/s10-low-speed/tree/v1.0.0)**

> **发布前待负责人确认原厂张量再分发授权及第三方资产声明。** Default 采用官方默认 MuJoCo 模型，内部压力测试使用项目自设工况和门限。试装时另复制一份 SDK，仅替换试装副本的策略，评测副本保留原厂权重。

三次独立试验分别设置 linear_x、linear_y、angular_yaw 为 +0.05，其余两轴为零。使用官方 SDK 默认 S10.xml 与本项目 eval_suite，在 4–10 s 取相对窗口起始航向的均速。

|指令|原厂主轴|V1 主轴|V1 ΔYaw|整机力矩平方积分比|
|---|---:|---:|---:|---:|
|X (m/s)|0.01190|0.04986|−0.34°|0.3170|
|Y (m/s)|0.00024|0.04362|+3.42°|0.7985|
|Yaw (rad/s)|−0.00427|0.04678|+16.08°|0.7739|

三项主轴均与指令同向。横移时平均偏航速度 +0.00994 rad/s，四轮带载横向滑移累计 0.240 m，累计量按轮相加。真机需逐轮观察拖地、测偏航和起动时间，同障碍复测越障，同步对比步态平顺性、美观程度以及各关节同工况温度曲线。HardFloor 横移单关节 RMS 峰值从 5.602 升至 5.913 N·m，整机指标无法替代逐关节温度。

项目共记录 28 行配对仿真，含 3 行 RealStrict 重复，21 行低速的整机积分比为 0.3072–0.8445，另 7 行保护项逐帧最大差为零。赛道 0.6 和 0.8 m/s 均记录入口坡至首个平台，结论限于该段。Default 使用官方默认模型，STEER 是缩放输入。ZeroCOM、HardFloor、RealStrict、O/S/M/K、斜坡及扫速均为自建测试。O 36/36、S 17/18、M 12/12、K 56/60。冷起步一次抬轮次数不足，脉冲后四次恢复误差超自设门限。极端软接触参数尚未经实机标定，横移和转向的接触、滑移风险待测。

[云深处开源悬赏 1 原帖](https://developer.deeprobotics.cn/community/t/336)

[技术说明](s10_low_speed/README.md) · [策略](policy/policy.onnx) · [仿真结果](eval_results/final_summary_tables.md) · [上游说明](README_UPSTREAM.md)

## 复核定版

在 Linux x86_64 的公开仓根目录用 Bash 执行。准备 Python 3.11、venv、Git、g++（C++17）、FFmpeg、DejaVu 字体和可用的 EGL 驱动。SDK 自带 Eigen 和 x86 ONNX Runtime。首次使用空的 .s10-review 目录。

```bash
set -eu
ROOT=$(pwd)
W=$ROOT/.s10-review
mkdir "$W"
python3.11 -m venv "$W/venv"
source "$W/venv/bin/activate"
python -m pip install -r s10_low_speed/requirements.txt
SDK=$W/sdk_deploy
git clone https://github.com/DeepRoboticsLab/sdk_deploy.git "$SDK"
git -C "$SDK" checkout --detach aebe93a7db39ecfec01af40ba269b8456b733d94
D=$SDK/src/S10_sdk_deploy
MJ=$D/S10_description/s10_mjcf/mjcf
XML=$MJ/S10.xml
for f in S10.xml S10_track.xml scene.xml track_overlay.xml; do test -s "$MJ/$f"; done
test -s "$D/policy/policy.onnx"
test -s "$D/third_party/onnxruntime/x86/lib/libonnxruntime.so"
test -s "$D/third_party/eigen/Eigen/Core"
E=$W/eval_suite
mkdir "$E"
cp s10_low_speed/eval_suite/{run_eval.py,runner.cpp} "$E/"
printf '%s  %s\n' '3607e40df16a42b7153cb8e4872df9d035c658ef3b02ab767fd3ac5768547c8a' policy/policy.onnx | sha256sum -c -
P=$ROOT/policy/policy.onnx
cd s10_low_speed
PYTHONPATH="$E" python -c 'import run_eval as r; r.Policy(r.SDK / "policy/policy.onnx")'
python model.py --extract-from "$D/policy/policy.onnx" --official-npz "$E/official_actor_weights.npz"
python eval_suite_ext.py --policy "$P" --eval-suite "$E" --output-dir "$W/single" --case A/physical_y
python eval_suite_ext.py --policy "$P" --eval-suite "$E" --output-dir "$W/results"
MUJOCO_GL=egl python render_compare.py --eval-suite "$E" --policy "$P" --output-dir "$W/media"
```

保持 SDK 中的原厂权重用于对照。检查 single/single.json 和 results/final_official_23plus5.json 中 A/physical_y 的 student.initial_body_mean_vx_vy_wz，参考值为 [−0.00168, 0.04362, 0.00994]。results 下另有 latency、stress、ramp、sweep、transitions 的 JSON。跨平台数值及运行耗时可能变化。录屏为可选末步。

## 从头训练与导出

沿用前一节的 Bash 会话和 s10_low_speed 工作目录。smoke 会做一次更新。完整训练以 6142 为种子，先做四轮 P3.5，再做三轮 P3.6。已有同格式初值时在完整命令追加 `--init-ckpt <P3.5学生文件>`。

```bash
python train_dagger.py --official-npz "$E/official_actor_weights.npz" --mujoco-xml "$XML" --output-dir "$W/smoke" --smoke
python train_dagger.py --official-npz "$E/official_actor_weights.npz" --mujoco-xml "$XML" --output-dir "$W/run" --seed 6142 --select
python model.py --official-npz "$E/official_actor_weights.npz" --init-ckpt "$W/run/avg8.pt" --output "$W/run/avg8_export.onnx"
python eval_suite_ext.py --policy "$W/run/policy.onnx" --eval-suite "$E" --output-dir "$W/retrained"
```

选优结果见 run/selection.json 和 run/policy.onnx。avg8_export.onnx 仅导出固定平均候选。定版采用 CUDA Graph，公开训练为串行入口，随机数消费顺序、设备和依赖版本会影响重训结果。接口试装请在独立 SDK 副本把 src/S10_sdk_deploy/policy/policy.onnx 替换为仓根 policy/policy.onnx，保留评测用原厂副本。

## 来源与许可

基于 [DeepRoboticsLab/rl_training](https://github.com/DeepRoboticsLab/rl_training/tree/704ebfaa9312873f726906ec8b1cd960879a5a6d) 增加教师、学生蒸馏、门控、评测与录屏。新增代码遵循仓库 BSD-3-Clause。原厂参数来自 [SDK](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，保留原作者版权及许可。
