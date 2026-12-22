#include <unordered_map>
#include "s10_policy_runner_eval.hpp"

static std::unique_ptr<S10PolicyRunner> runner;
static thread_local std::string error;

extern "C" const char* init_runner(const char* path) {
    try {
        runner = std::make_unique<S10PolicyRunner>("s10_eval", path);
        return nullptr;
    } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}

extern "C" void set_hipx_default(float value) { runner->setHipxDefault(value); }
extern "C" void reset_runner() { runner->OnEnter(); }

extern "C" const char* run_policy(const float* q, const float* dq, const float* gyro,
                                  const float* rpy, const float* steer, float* result) {
    try {
        RobotBasicState state{};
        UserCommand command{};
        state.joint_pos = Eigen::Map<const VecXf>(q, 16);
        state.joint_vel = Eigen::Map<const VecXf>(dq, 16);
        state.base_omega = Eigen::Map<const Vec3f>(gyro);
        state.base_rot_mat = RpyToRm(Eigen::Map<const Vec3f>(rpy));
        command.forward_vel_scale = steer[0];
        command.side_vel_scale = steer[1];
        command.turnning_vel_scale = steer[2];
        const auto action = runner->getRobotAction(state, command);
        Eigen::Map<VecXf>(result, 16) = action.goal_joint_pos;
        Eigen::Map<VecXf>(result + 16, 16) = action.goal_joint_vel;
        Eigen::Map<VecXf>(result + 32, 16) = action.kp;
        Eigen::Map<VecXf>(result + 48, 16) = action.kd;
        Eigen::Map<VecXf>(result + 64, 16) = runner->raw_action_for_eval();
        return nullptr;
    } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}
