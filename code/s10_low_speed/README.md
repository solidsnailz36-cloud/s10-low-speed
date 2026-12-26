# 从 V1 重建 R25a

在仓根以 Bash 运行，SDK 指向独立的原厂 sdk_deploy 副本。核验环境为 numpy 2.4.6、onnx 1.24.0、onnxruntime 1.32.0。输出文件须为新文件。

~~~bash
git show 457b640bf4d27ac5a628d68a059612d78a0aa0d7:policy/policy.onnx > v1.onnx
python -B code/s10_low_speed/export.py v1.onnx "$SDK/src/S10_sdk_deploy/policy/policy.onnx" rebuilt.onnx
git show v1.1.0:policy/policy.onnx > r25a.onnx
cmp rebuilt.onnx r25a.onnx
~~~

令 C 为截断到 [0,1]，S(t)=C(t)²(3−2C(t))。x,y,w 取 obs[0,6:9] 绝对值，u=max(x,y,w)，gz=obs[0,5]。继承 V1 的融合权重 g=S(100(u−0.005)) S(10(0.58−u)) S(50(0.40−y))。

- 前进门 v=C((0.20−x)/0.12)^0.18。从 0.08 m/s 开始衰减，0.16–0.20 m/s 是连续过渡末段，0.20 起完全回退。端点斜率不连续。
- 倾角门 h=C((−cos(10°)−gz)/(cos(7°)−cos(10°)))。按重力投影在 7°–10° 回退。
- 动作 F + g min(v,h) (L−F)。F 为 SDK 原厂网络，L 为 V1 的 57→256→192→16 ELU 学生。冻结两路参数，将常量折叠到初始化器。

脚本检查两版哈希、ONNX 图、8 个原厂张量，并以单线程 CPU 对零速、中高速等 7 种指令各 64 条随机观测逐元素核对。发布图 opset 18，55 节点，含 Abs、Add、Clip、Elu、Gather、Gemm、Min、Mul、Pow、ReduceMax、Slice、Sub。
