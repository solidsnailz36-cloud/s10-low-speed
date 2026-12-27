#pragma once

#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// One instance per stream. Bind once, before the first control tick.
class S10PolicyIO {
    std::array<float, 12> state_{};
    bool stateful_ = false;
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* inputs_[2] = {"obs", "state_in"};
    const char* outputs_[2] = {"actions", "state_out"};

    static bool CheckPorts(Ort::Session& session, bool input) {
        Ort::AllocatorWithDefaultOptions allocator;
        const auto count = input ? session.GetInputCount() : session.GetOutputCount();
        bool primary = false, state = false;
        for (size_t i = 0; i < count; ++i) {
            auto name = input ? session.GetInputNameAllocated(i, allocator)
                              : session.GetOutputNameAllocated(i, allocator);
            const std::string key(name.get());
            const bool main = key == (input ? "obs" : "actions");
            if (!main && key != (input ? "state_in" : "state_out"))
                throw std::invalid_argument("Unexpected port: " + key);
            bool& seen = main ? primary : state;
            if (seen) throw std::invalid_argument("Duplicate port: " + key);
            seen = true;
            auto type = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
            if (type.GetONNXType() != ONNX_TYPE_TENSOR)
                throw std::invalid_argument("Expected tensor: " + key);
            auto info = type.GetTensorTypeAndShapeInfo();
            const int64_t width = main ? (input ? 57 : 16) : 12;
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                info.GetShape() != std::vector<int64_t>{1, width})
                throw std::invalid_argument("Wrong type or shape: " + key);
        }
        if (!primary) throw std::invalid_argument("Missing obs or actions");
        return state;
    }

public:
    S10PolicyIO() { ResetState(); }
    void ResetState() { state_.fill(0.0f); }
    bool IsStateful() const { return stateful_; }
    const std::array<float, 12>& State() const { return state_; }

    void Bind(Ort::Session& session) {
        ResetState();
        const bool input = CheckPorts(session, true);
        if (input != CheckPorts(session, false))
            throw std::invalid_argument("Unpaired state_in/state_out");
        stateful_ = input;
    }

    // Bind by requested name, independent of ONNX declaration order.
    void Run(Ort::Session& session, float* obs, float* actions) {
        constexpr int64_t shape[] = {1, 57}, out_shape[] = {1, 16}, state_shape[] = {1, 12};
        auto x = Ort::Value::CreateTensor<float>(memory_, obs, 57, shape, 2);
        auto y = Ort::Value::CreateTensor<float>(memory_, actions, 16, out_shape, 2);
        if (!stateful_) {
            session.Run(Ort::RunOptions{nullptr}, inputs_, &x, 1, outputs_, &y, 1);
            return;
        }
        // The servo in these two graphs is active for lateral/yaw commands below 0.10.
        const bool low = std::max(std::abs(obs[7]), std::abs(obs[8])) >= 0.0001f &&
                         std::max({std::abs(obs[6]), std::abs(obs[7]), std::abs(obs[8])}) < 0.10f;
        if (!low) ResetState();
        std::array<float, 12> next{};
        try {
            Ort::Value in[] = {std::move(x), Ort::Value::CreateTensor<float>(
                memory_, state_.data(), state_.size(), state_shape, 2)};
            Ort::Value out[] = {std::move(y), Ort::Value::CreateTensor<float>(
                memory_, next.data(), next.size(), state_shape, 2)};
            session.Run(Ort::RunOptions{nullptr}, inputs_, in, 2, outputs_, out, 2);
            auto finite = [](float v) { return std::isfinite(v); };
            if (!std::all_of(actions, actions + 16, finite) ||
                !std::all_of(next.begin(), next.end(), finite))
                throw std::runtime_error("Non-finite policy output");
            if (low) state_ = next;
        } catch (...) {
            ResetState();
            throw;
        }
    }
};
