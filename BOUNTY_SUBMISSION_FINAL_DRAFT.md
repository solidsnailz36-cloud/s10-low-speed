# 山猫 S10 低速控制提交草案 · v2.0.0-stateful

原版 SDK 用户可继续用 main / v1.2.0 的 V6.0c，替换单个 ONNX 即可。新分支 `release/s10-low-speed-v2.0-stateful` 提供可选状态接口。默认 D_target 优先提高六项全通数，备选 V7.7 MFull41 的单项总数更高。

## 开发集结果

41 个开发环境共 410 项。按单项总数、正向物理三轴、STEER 三轴、同一环境六项全通的顺序，V6.0c 为 **222 / 16 / 13 / 11**，V7.7 为 **269 / 19 / 20 / 16**，D_target 为 **262 / 21 / 20 / 17**。

原厂 8 个张量与 V6.0c 学生 6 个张量冻结。直接消融沿瞬时误差、滤波差分、积分依次变化 −22 / +25 / +44 项，受顺序影响。32 环境版先锁定再看另 9 个开发环境，41 版使用全部环境。B、C 每模式各 42 个正则候选仅作离线筛选，E 分两阶段各 21 个，未逐候选跑闭环。D_target 做过定向筛选。12 个未见环境尚未对有状态版本拆盲。

HardFloor 和 μ=0.8 存在欠速，delay20 过冲，横坡 +1° 漂移超限。重点检查的 4 个横移仍有 3 个偏航超限、1 个欠速且响应慢。历史 410 项首遍缺少状态哈希。尚无实机验证。

## 接入成本

保留原有 57 维观测和 16 维动作，每实例增加 12 个 float32 历史量。备份模型，在官方 sdk_deploy aebe93a 副本中对[补丁](sdk_deploy_patch/s10_policy_runner_stateful.patch)运行 `git apply --check` 和 `git apply`，重新编译后替换模型。低速退出、重新进入控制和换策略时清零。V6.0c 仍走单输入单输出。

补丁版 C++ 运行器与 Python ORT 逐帧对比 20 步，三模型动作与适用的状态误差均为 0，复位复跑差为 0。4 线程 CPU 预热 1,000 次、采样 10,000 次，平均 / P95 / P99 单位为 μs。D_target 为 116.682 / 196.298 / 324.698，V7.7 为 167.040 / 329.698 / 848.594，V6.0c 为 110.202 / 200.699 / 513.296。仅计本机推理调用及向量转换。

[图表与视频](README.md) · [集成和复现](docs/STATEFUL_INTERFACE_INTEGRATION.md) · [原始烟测](eval_results/cpp_stateful_runner_smoke.json) · [V1 历史材料](https://github.com/solidsnailz36-cloud/s10-low-speed/blob/v1.0.0/BOUNTY_SUBMISSION_FINAL_DRAFT.md)

低速控制改动独立开发。原厂模型、SDK 及上游代码的权利归原权利人，使用与分发请遵守仓库所附许可。
