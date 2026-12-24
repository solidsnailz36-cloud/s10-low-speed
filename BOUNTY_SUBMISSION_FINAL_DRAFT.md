# 【领奖申请 | 开源悬赏1】山猫 S10 单轴低速响应优化（仿真提交）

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

## 方法与复现

基于官方 rl_training 704ebfa 开发，在同一 ONNX 中保留原厂分支，训练 57→256→192→16 的 ELU 学生，用指令门控融合两路动作。SDK 输入 obs、输出 actions。单线程 C++ 适配器归档时延均值 38.66 μs，P95 39.04 μs，P99 42.23 μs。

请下载上述版本，在 Linux x86_64 按仓根 README 的“复核定版”依次准备 SDK aebe93a7、官方场景和原厂权重，执行横移单例、全量配对和可选录屏。训练与导出见仓根 README 的“从头训练与导出”，完整数据在 eval_results。申请官方协助完成上述真机对照。

## 仿真图与录屏

左侧为原厂，右侧为 V1。BODY 为帧间速度，MOVE 为世界坐标累计位移和偏航变化，峰值为当前最大绝对关节力矩。

![四环境响应，ZeroCOM 负 Y 单独补测](media/fig1_official_lowspeed_response.png)

![前 23 行积分比与三例关节 RMS](media/fig2_joint_heat_rms.png)

![扫速与三条半秒分段均值](media/fig3_sweep_and_ramp.png)

![双分支和门控](media/fig4_architecture_gate.png)

[Default X](media/demo1_lowspeed_x_0.05.mp4)

[Default Y](media/demo2_lowspeed_y_0.05.mp4)

[Default Yaw](media/demo3_lowspeed_yaw_0.05.mp4)

[自建 RealStrict 横移及转向](media/demo4_realstrict_y_yaw.mp4)

[0.8 m/s 赛道片段](media/demo5_track_obstacle_0.8.mp4)
