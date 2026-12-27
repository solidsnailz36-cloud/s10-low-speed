"""Compare native runner JSON traces with an independent Python ORT session."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = {
    'policy.onnx': True,
    'policy_v7_7_full41_stateful.onnx': True,
    'policy_v6_0c_stateless_compat.onnx': False,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def maximum(a, b):
    return float(np.max(np.abs(a - b)))


def compare(path, trace, stateful):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    inputs = {'obs': [1, 57]}
    outputs = {'actions': [1, 16]}
    if stateful:
        inputs['state_in'] = outputs['state_out'] = [1, 12]
    for ports, spec in [(session.get_inputs(), inputs), (session.get_outputs(), outputs)]:
        require({p.name: p.shape for p in ports} == spec and
                all(p.type == 'tensor(float)' for p in ports), 'Signature mismatch')
    require(trace['stateful'] == stateful, 'Wrong runner mode')
    frames = trace['frames']
    data = {}
    for key, width in [('obs', 57), ('actions', 16), ('state', 12)]:
        values = np.asarray([f[key] for f in frames], dtype=np.float32)
        require(values.shape == (40, width) and np.isfinite(values).all(), key)
        data[key] = values
    require(np.array_equal(data['obs'][:20], data['obs'][20:]), 'Replay inputs differ')
    reset = {key: maximum(data[key][:20], data[key][20:]) for key in ('actions', 'state')}
    require(max(reset.values()) == 0, 'Replay differs after reset')
    errors = []
    history_effect = 0.0
    for i, obs in enumerate(data['obs'][:20]):
        if i == 0:
            state = np.zeros((1, 12), dtype=np.float32)
        feed = {'obs': obs[None, :]}
        if stateful:
            feed['state_in'] = state
        values = session.run(list(outputs), feed)
        if stateful:
            state = values[1]
            cold = session.run(['actions'], dict(feed, state_in=np.zeros_like(state)))[0]
            history_effect = max(history_effect, maximum(cold, values[0]))
        ae = maximum(values[0], data['actions'][i])
        se = maximum(state, data['state'][i])
        require(ae <= 1e-5 and se <= 1e-5, f'{path.name} frame {i}: {ae}, {se}')
        errors.append([ae, se if stateful else None])
    history = float(np.max(np.abs(data['state'][:19])))
    require((history > 0) == stateful and (history_effect > 0) == stateful, 'History check')
    return {
        'model': path.name, 'runner': trace['runner'], 'cpp_ort': trace['ort'],
        'stateful': stateful, 'max_abs_actions': max(e[0] for e in errors),
        'max_abs_state_out': max(e[1] for e in errors) if stateful else None,
        'reset_max_abs_actions': reset['actions'],
        'reset_max_abs_state_out': reset['state'] if stateful else None,
        'max_abs_history': history, 'max_action_delta_vs_zero_history': history_effect,
        'exit_reentry_passed': True,
        'mean_us': trace['mean_us'], 'p95_us': trace['p95_us'], 'p99_us': trace['p99_us'],
        'frame_max_abs_actions_state_out': errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path)
    parser.add_argument('runner', choices=['verify_sdk_runner', 'verify_stateful_runner'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = []
    for name, stateful in MODELS.items():
        trace = json.loads((args.traces / f'{args.runner}-{name}.json').read_bytes())
        results.append(compare(root / 'policy' / name, trace, stateful))
    print(json.dumps({
        'python': platform.python_version(), 'python_ort': ort.__version__,
        'provider': 'CPUExecutionProvider', 'intra_op_threads': 4,
        'graph_optimization': 'ORT_ENABLE_EXTENDED', 'steps': 20,
        'commands': '7 lateral +0.05, 7 yaw +0.05, 6 yaw -0.05',
        'replays_after_reset': 1, 'tolerance': 1e-5, 'warmup': 1000,
        'measured': 10000, 'percentile': 'nearest rank', 'models': results,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
