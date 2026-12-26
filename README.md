# 山猫 S10 低速控制 · V6.0c · v1.2.0

V1（v1.0.0）改善低速起步，R25a（v1.1.0）增加速度与倾角回退。V6.0c（v1.2.0）沿用这套安全门控，微调单一低速学生的全部三层权重和偏置。开发集六项全通从 8 个环境增至 11 个，独立留出集从 1 个增至 2 个。

|仿真指标|R25a|V6.0c|
|---|---:|---:|
|开发集单项|213/410|222/410|
|开发集物理三轴 / STEER 三轴 / 六项全通|13 / 13 / 8（共 41）|16 / 13 / 11（共 41）|
|独立留出集单项|82/144|83/144|
|留出集物理三轴 / STEER 三轴 / 六项全通|2 / 3 / 1（共 12）|4 / 3 / 2（共 12）|
|留出集热比中位数|0.7626|0.7613|

[模型](policy/policy.onnx) · [评测、图表和双速视频](eval_results/v60c.md) · [版本记录](CHANGELOG.md) · [历史门控公式](code/s10_low_speed/README.md)

## 部署与核验

单个 ONNX 共 55 节点、1,066,997 字节，float32 [1,57] → [1,16]。原厂网络 F 的 8 个张量逐字节一致，低速学生 L 为 57→256→192→16 的 ELU 网络。输出为 F + g × (L − F)，g 含 R25a 的速度和 7°–10° 倾角回退。图内显式控制分支为零。备份原厂模型后，将 policy/policy.onnx 放到官方 sdk_deploy 的 src/S10_sdk_deploy/policy/policy.onnx，沿用原版 S10PolicyRunner。回退时恢复备份。

模型 SHA256 为 e0c53faf3060856e1d8986eb2b6c5c5547f4cb523ed4af8eda99eac31cec0270。在仓库根目录运行 sha256sum -c SHA256SUMS.txt 核对文件。

以上均为 MuJoCo 仿真和本机推理结果。热比为关节负载代理指标，实际温升、拖轮、低速偏航与越障表现仍待官方实机验收，欢迎协测。

## English

V6.0c keeps the factory actor and R25a gate frozen and updates all three student layers. Replace the SDK policy with the supplied ONNX after backing up the original. Simulation passes rose from 213 to 222 of 410 development cases and from 82 to 83 of 144 unseen cases. Negative yaw reversed more strongly in case 1128. Hardware validation is pending.

## 历史版本

[R25a 对比](eval_results/r25a_vs_v1_vs_official_summary.md) · [越障](media/r25_track_and_transition.mp4) · [侧推](media/r25_push_and_gait.mp4) · [坡面](media/r25_slope_and_delay.mp4)

## 来源与许可

代码基于 DEEPRoboticsLab rl_training 704ebfa，遵循 [BSD-3-Clause](LICENSE)。原厂 8 个 actor 张量来自 [sdk_deploy aebe93a](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，版权归 DEEPRoboticsLab，保留 [SDK 许可](SDK_LICENSE)。
