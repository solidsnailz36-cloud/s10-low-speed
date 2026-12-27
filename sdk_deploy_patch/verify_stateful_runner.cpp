#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
#ifdef USE_S10_SDK
#include "s10_policy_runner.hpp"
#else
#include "s10_policy_io.hpp"
#endif

using Observation = std::array<float, 57>;
using Action = std::array<float, 16>;
using State = std::array<float, 12>;

// A single stream switches from lateral to yaw, then reverses yaw.
Observation observation(int t) {
    Observation x{};
    x[2] = 0.002f * (t - 9);
    x[5] = -1.0f;
    if (t < 7) x[7] = 0.05f;
    else x[8] = t < 14 ? 0.05f : -0.05f;
    for (int j = 0; j < 16; ++j) {
        if (j < 12) x[9+j] = 0.01f * std::sin(0.2f * (t+j));
        x[25+j] = 0.015f * std::cos(0.3f * (t-j));
    }
    return x;
}

template<class T> void print_vector(const T& v) {
    std::cout << '[';
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << ']';
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Usage: runner model.onnx");
#ifdef USE_S10_SDK
    S10PolicyRunner runner("s10_smoke", argv[1]);
    auto enter = [&] { runner.OnEnter(); };
    auto infer = [&](Observation& x) {
        auto y = runner.Onnx_infer(Eigen::Map<VecXf>(x.data(), 57));
        Action a;
        std::copy_n(y.data(), a.size(), a.data());
        return a;
    };
    constexpr auto kind = "S10PolicyRunner::Onnx_infer";
#else
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "s10_smoke");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
    Ort::Session session(env, std::filesystem::path(argv[1]).c_str(), options);
    S10PolicyIO runner;
    runner.Bind(session);
    auto enter = [&] { runner.ResetState(); };
    auto infer = [&](Observation& x) {
        Action a;
        runner.Run(session, x.data(), a.data());
        return a;
    };
    constexpr auto kind = "S10PolicyIO";
#endif
    const auto check_zero = [&] {
        if (runner.State() != State{}) throw std::runtime_error("Residual state");
    };
    check_zero();
    std::cout << std::setprecision(9) << std::boolalpha
              << "{\"runner\":\"" << kind << "\",\"ort\":\"" << OrtGetApiBase()->GetVersionString()
              << "\",\"stateful\":" << runner.IsStateful() << ",\"frames\":[";
    std::array<Observation, 20> sequence;
    for (int t = 0; t < 20; ++t) sequence[t] = observation(t);
    for (int pass = 0; pass < 2; ++pass) {
        enter();
        check_zero();
        for (int t = 0; t < 20; ++t) {
            auto& x = sequence[t];
            auto action = infer(x);
            std::cout << (pass || t ? "," : "") << "{\"obs\":";
            print_vector(x);
            std::cout << ",\"actions\":";
            print_vector(action);
            std::cout << ",\"state\":";
            print_vector(runner.State());
            std::cout << '}';
        }
    }
    auto outside = observation(0);
    outside[6] = 0.25f;
    infer(outside);
    check_zero();
    const auto reentry = infer(sequence[0]);
    const auto reentry_state = runner.State();
    runner.ResetState();
    check_zero();
    if (infer(sequence[0]) != reentry || runner.State() != reentry_state)
        throw std::runtime_error("Low-speed re-entry mismatch");
    enter();
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples(10000);
    for (int i = 0; i < 1000; ++i) infer(sequence[i % 20]);
    for (size_t i = 0; i < samples.size(); ++i) {
        auto& x = sequence[i % 20];
        const auto start = Clock::now();
        infer(x);
        samples[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "],\"mean_us\":" << std::accumulate(samples.begin(), samples.end(), 0.) / samples.size()
              << ",\"p95_us\":" << samples[9499] << ",\"p99_us\":" << samples[9899] << "}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
