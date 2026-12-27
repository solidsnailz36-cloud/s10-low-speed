# S10 有状态运行器集成

## 选择运行路径

|版本|模型文件|运行器|
|---|---|---|
|main / v1.2.0|V6.0c，或本分支的 `policy/policy_v6_0c_stateless_compat.onnx`|原版或补丁版|
|v2.0.0-stateful 默认|`policy/policy.onnx`，V7.8 D_target|补丁版|
|v2.0.0-stateful 备选|`policy/policy_v7_7_full41_stateful.onnx`，V7.7 MFull41|补丁版|

所有端口都是静态形状的 float32 张量。初始化时枚举名字，要求存在 `obs[1,57]` 和 `actions[1,16]`。仅当 `state_in[1,12]` 和 `state_out[1,12]` 同时存在才启用历史。拒绝单边状态、未知或重复名字、错误类型及形状。按名请求输出，即使 ONNX 声明顺序变化也始终先取动作再取状态。

V1、R25a 和 V6.0c 的单输入签名沿用一次单输入单输出 Run，不构造状态张量，不做第二次推理。V6.0c 已纳入本次实测，V1 和 R25a 仅按接口兼容。每实例的 `S10PolicyIO` 保存 `std::array<float, 12> state_`，共 48 字节历史数据。独立版和 SDK 版使用相同的推理代码。补丁不改关节映射、观测缩放、启动斜坡及动作增益。

## 生命周期

1. 每个控制流独占一个运行器。构造和绑定调用 `ResetState()`，通过 `state_.fill(0.0f)` 清零。SDK 在启动推理线程前执行 `OnEnter()`，同时清除旧动作。
2. 在上述两个模型的伺服区间，使用缩放后的 `obs[6:9]`。要求三轴绝对值最大值小于 0.10，且横移和转向绝对值最大值至少为 0.0001。这里的区间只控制历史保留，原有前进门控仍由模型负责。首帧传零，随后将上一帧 `state_out` 回传给 `state_in`。有效区间内切换指令由图内逻辑处理。
3. 离开伺服区间时先清零，仍执行一次模型并丢弃该帧状态输出。重新进入时历史为零。退出 RL 控制时先停线程、等待结束，再清零。外部失能、重置或中断时也应停止调用并清零。状态推理中出现 ORT 运行异常或非有限输出会清零并抛错，调用方须执行自身安全处置。
4. 切换策略时停用旧实例，调用 `ResetState()` 后销毁，加载新文件并构造新实例，再调用 `OnEnter()`。SDK 的固定模型路径在构造时解析，更换文件后须重建实例。不得并发推理和复位，也不要跨机器人传递历史。

## 在独立 SDK 副本上应用

以下为 Linux x86-64 示例。需要 Git、CMake 3.16 以上、支持 C++17 的编译器、Python、NumPy 和 ONNX Runtime Python 包。SDK 使用 DEEPRoboticsLab sdk_deploy 提交 `aebe93a7db39ecfec01af40ba269b8456b733d94`，自带 Eigen 和 ONNX Runtime C++。从本项目根目录执行，预先将环境变量 `SDK` 设为干净 SDK 副本的绝对路径。

~~~sh
set -eu
P="$PWD/sdk_deploy_patch/s10_policy_runner_stateful.patch"
S="$SDK/src/S10_sdk_deploy"
O="$S/third_party/onnxruntime/x86"
git -C "$SDK" apply --check "$P"
git -C "$SDK" apply "$P"
cmp sdk_deploy_patch/s10_policy_io.hpp "$S/run_policy/s10_policy_io.hpp"
cmake -S sdk_deploy_patch -B build -DCMAKE_BUILD_TYPE=Release -DORT_ROOT="$O" -DSDK_ROOT="$S"
cmake --build build -j2
~~~

补丁包含推理头文件、`S10PolicyRunner` 接线和 `RLControlState` 进出钩子。只编译独立参考版时，指定本地 ORT C++ 发行目录即可，无需 SDK 或 ROS。

~~~sh
cmake -S sdk_deploy_patch -B build-ref -DCMAKE_BUILD_TYPE=Release -DORT_ROOT="$O"
cmake --build build-ref -j2
~~~

## 复现三模型对照

~~~sh
for runner in verify_sdk_runner verify_stateful_runner; do
  for model in policy/*.onnx; do
    "build/$runner" "$model" > "build/$runner-$(basename "$model").json"
  done
  python3 sdk_deploy_patch/compare_ort.py build "$runner" > "build/$runner-summary.json"
done
~~~

独立构建时只运行 `verify_stateful_runner`，把上面的 `build` 改为 `build-ref`。输入为确定性合成观测，重力向下，带微小关节和角速度扰动。先 7 步横移 +0.05，再 7 步转向 +0.05、6 步转向 −0.05。动作历史观测槽保持为零，以隔离 12 维显式历史的作用。C++ 记录两遍观测、动作和状态，并断言退出、重入与显式复位的一致性。Python 独立滚动自己的历史，逐帧比较第一遍，验证第二遍逐值相同，并比较每步强制清零时的动作。差值非零可确认历史实际影响动作。

动作与状态的最大绝对误差门限为 1e−5，复跑要求零差。无状态输出在[实测 JSON](../eval_results/cpp_stateful_runner_smoke.json) 中记为 null。计时使用 4 个 ORT 算子内线程和扩展图优化，预热 1,000 次，记录连续 10,000 次调用，按升序取第 9,500 和 9,900 个样本。CPU 调度会影响尾延迟，数值不代表机载实时预算。

## SDK 构建和回退

烟测通过后，在已配置 ROS 及 SDK 依赖的工作区先备份 `$S/policy/policy.onnx`，将所选文件复制到该路径，按官方流程在 SDK 根目录运行 `colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86`。本次仅编译运行器和独立参考程序，未构建完整 ROS 应用或验证 ARM、实机与闭环控制。恢复原版时先停用控制、恢复备份，使用未打补丁的 SDK 副本重新构建。若只需回退 V6.0c，补丁版也可直接加载兼容模型。
