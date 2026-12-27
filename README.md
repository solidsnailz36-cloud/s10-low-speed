# 山猫 S10 低速控制 · v2.0.0-stateful

**原版 SDK 直插入口**　保留 [main](https://github.com/solidsnailz36-cloud/s10-low-speed/tree/main) 和 [v1.2.0](https://github.com/solidsnailz36-cloud/s10-low-speed/tree/v1.2.0) 的 V6.0c。也可直接取本分支的[同字节兼容模型](policy/policy_v6_0c_stateless_compat.onnx)。备份官方模型后将其更名为 `policy.onnx`，替换 SDK 的 `src/S10_sdk_deploy/policy/policy.onnx`。

**有状态入口**　`release/s10-low-speed-v2.0-stateful` 默认使用 [V7.8 D_target](policy/policy.onnx)。它优先考虑同一环境六项全过。若更看重单项总数，可选 [V7.7 MFull41](policy/policy_v7_7_full41_stateful.onnx)。这两份模型都需要 12 个 float32 历史量和[运行器补丁](sdk_deploy_patch/s10_policy_runner_stateful.patch)，原版单输入运行器无法直接加载。

## 41 个开发环境中的取舍

|策略|单项 / 410|物理三轴 / 41|STEER 三轴 / 41|六项全通 / 41|
|---|---:|---:|---:|---:|
|V6.0c|222|16|13|11|
|V7.7 MFull41|269|19|20|16|
|V7.8 D_target|262|21|20|17|

每组三轴要求同一环境的正向 X、Y、Yaw 均通过。六项全通要求物理指令与 STEER 两组同时通过。D_target 比 V7.7 少过 7 个单项，多过 2 组物理三轴和 1 组六项。

![开发集消融与通过情况](media/fig_v7_8_delivery_ablation.png)

[正常速度](media/v7_8_normal.mp4) · [慢放](media/v7_8_slowmo.mp4) · [结构化汇总](eval_results/v7_8_stateful_summary.json) · [版本记录](CHANGELOG.md)

冻结原厂网络的 8 个张量和 V6.0c 学生的 6 个张量。直接消融从 V6.0c 到瞬时误差、再加滤波差分、最后加积分，单项依次为 222 → 200 → 225 → 269。相邻变化 **−22 / +25 / +44** 依赖拆分顺序，无法独立归因。D_target 另经过定向筛选。

32 环境版锁定后在另 9 个开发环境验证，41 环境版使用全部开发环境。B、C 在 32 和 41 两种设置下每模式各筛 42 个离线正则候选，E 分两阶段各 21 个。按轨迹残差选择，未对每个候选做闭环评测。**12 个未见环境尚未对有状态版本拆盲**，表中的开发集结果不能推断未见环境表现。

## 接入与实测

在 SDK 的独立副本中检出 `aebe93a7db39ecfec01af40ba269b8456b733d94`。以下命令从本仓根目录执行，`SDK` 指向该副本根目录。先备份模型，再应用补丁并重新编译 SDK。切换模型前停用控制并重建运行器。

~~~sh
git -C "$SDK" apply --check "$PWD/sdk_deploy_patch/s10_policy_runner_stateful.patch"
git -C "$SDK" apply "$PWD/sdk_deploy_patch/s10_policy_runner_stateful.patch"
cp -n "$SDK/src/S10_sdk_deploy/policy/policy.onnx" "$SDK/src/S10_sdk_deploy/policy/policy.onnx.orig"
cp policy/policy.onnx "$SDK/src/S10_sdk_deploy/policy/policy.onnx"
~~~

[编译、复位与烟测复现](docs/STATEFUL_INTERFACE_INTEGRATION.md) · [逐帧误差和计时](eval_results/cpp_stateful_runner_smoke.json)

本机 x86-64 CPU，WSL2，GCC 13.3，C++ ORT 1.22.0，Python ORT 1.32.0。4 线程，预热 1,000 次，实测 10,000 次。20 步合成指令包含横移、转向和反向转向。复位后同轨迹复跑，动作和适用的状态最大差均为 0。

|策略|动作最大绝对误差|状态最大绝对误差|平均 / P95 / P99（μs）|
|---|---:|---:|---:|
|D_target|0|0|116.682 / 196.298 / 324.698|
|V7.7|0|0|167.040 / 329.698 / 848.594|
|V6.0c|0|无此输出|110.202 / 200.699 / 513.296|

计时范围仅含补丁版 `S10PolicyRunner::Onnx_infer` 及测试端向量转换，不含传感器、通信或电机控制。以上为本机烟测与既有仿真数据，实机性能和安全性尚未验证。

## 失败边界

重点转向案例中，HardFloor 和 μ=0.8 低于速度下界，μ=0.8 响应也偏慢。delay20 超过上界，横坡 +1° 漂移超限。重点检查的 4 个横移仍未解决，其中 3 个偏航超过 5°，1 个欠速且响应慢。默认模型仅在部分开发环境取得改善。历史 410 项首遍缺少状态哈希，不能据此声称状态逐帧完全复现。

## 来源与许可

代码基于 DEEPRoboticsLab rl_training 704ebfa，遵循 [BSD-3-Clause](LICENSE)。原厂 actor 张量及 SDK 代码来自 [sdk_deploy aebe93a](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，版权归 DEEPRoboticsLab，保留 [SDK 许可](SDK_LICENSE) 和[贡献者名单](CONTRIBUTORS.md)。[上游说明](README_UPSTREAM.md)及历史评测脚本保留原有用途。有状态接入以本版本的集成文档为准。
