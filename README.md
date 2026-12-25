# 山猫 S10 低速控制 · R25a v1.1.0

V1 在 +0.05 单轴指令下改善了低速响应，但越障加密测试暴露出速度上沿的问题。0.30、0.35、0.40、0.45 m/s 连续四档摔倒，0.50 m/s 峰值倾角仍达 60.96°（约 61°）。R25a 保留低速 MLP 和原厂参数，仅在 ONNX 内收紧前进速度门控，加入倾角回退。低速 MLP 未重训。

[模型](policy/policy.onnx) · [导出与核验](code/s10_low_speed/README.md) · [版本记录](CHANGELOG.md) · [三方评测](eval_results/r25a_vs_v1_vs_official_summary.md)

## 安装和回退

v1.1.0 对应 R25a，策略 SHA256 为 293315db20de130a241b8f02a96f80714d5ab21a4591842e769d743c2a3033eb。v1.0.0 对应 V1 best_p36，策略 SHA256 为 3607e40df16a42b7153cb8e4872df9d035c658ef3b02ab767fd3ac5768547c8a。两版均使用 float32 obs [1,57] → actions [1,16]。

在独立 sdk_deploy 副本中备份原厂模型，直接用仓根 policy/policy.onnx 替换 src/S10_sdk_deploy/policy/policy.onnx。保留原厂评测副本。回退 V1 时从 v1.0.0 取同路径文件，恢复原厂时使用备份。

## 配对仿真

|配对仿真指标|Official|V1|R25a|
|---|---:|---:|---:|
|越障零摔工况|11/11|7/11|11/11|
|582 个工况摔倒数|0|2|0|
|120 N 侧推峰值倾角|1.54°|83.51°|8.67°|
|Default +0.05 X 实际 m/s|0.01165|0.05005|0.05005|
|Default +0.05 Y 实际 m/s|0.00002|0.04578|0.04578|
|Default +0.05 Yaw 实际 rad/s|−0.00568|0.05363|0.05363|
|上述 X / Y / Yaw 热比|1 / 1 / 1|0.3170 / 0.7985 / 0.7739|0.3170 / 0.7985 / 0.7739|

Default 使用官方默认 S10 MuJoCo 模型。越障、侧推、摩擦、延迟及坡面采用项目自设风险仿真。μ=0.6 时 +0.05 rad/s 转向仅达 0.00774 rad/s，40 ms 延迟下横移偏航达 86.57°，+0.03 rad/s 转向出现反向，±2° 横坡各有一次横移反向。C++ 实测仅覆盖推理接口。实体山猫 S10 尚未部署与实测，盼官方协测起步、拖轮、偏航、越障和逐关节温升。

[越障与过渡](media/r25_track_and_transition.mp4) · [侧推与步态](media/r25_push_and_gait.mp4) · [坡面与延迟](media/r25_slope_and_delay.mp4) · [扫速与推理](media/fig_r25_dense_and_latency.png) · [风险分项](media/fig_r25_scorecard_and_top5.png)

以 r25 开头的文件和 fig_r25 图为本版评测。s10_low_speed 目录、旧评测及 demo 视频保留 V1 训练和对比记录。

## 来源与许可

代码基于 DEEPRoboticsLab rl_training 704ebfa，遵循 [BSD-3-Clause](LICENSE)。原厂 8 个 actor 张量来自 [sdk_deploy aebe93a](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)，版权归 DEEPRoboticsLab，保留 [SDK 许可](SDK_LICENSE)。
