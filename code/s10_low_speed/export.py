"""Rebuild the frozen S10 R25a gate from the V1 release."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

V1 = '3607e40df16a42b7153cb8e4872df9d035c658ef3b02ab767fd3ac5768547c8a'
R25A = '293315db20de130a241b8f02a96f80714d5ab21a4591842e769d743c2a3033eb'


def rebuild(source):
    if hashlib.sha256(source).hexdigest() != V1:
        raise ValueError('Expected v1.0.0 policy')
    model = onnx.load_from_string(source)
    graph = model.graph
    for node in list(graph.node):
        if node.op_type == 'Constant':
            value = node.attribute[0].t
            value.name = node.output[0]
            graph.initializer.append(value)
            graph.node.remove(node)

    def constant(name, value, dtype=np.float32):
        graph.initializer.append(numpy_helper.from_array(np.array(value, dtype), name))
        return name

    def op(kind, name, *inputs, **attrs):
        graph.node.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    def fade(name, x, low, high):
        offset = op('Sub', name+'offset', constant(name+'hi', high), x)
        scaled = op('Mul', name+'scaled', offset, constant(name+'rate', 1/(high-low)))
        return op('Clip', name+'clip', scaled, constant(name+'zero', 0), constant(name+'one', 1))

    # Insert the guard immediately before the V1 residual multiply and add.
    tail = list(graph.node[-2:])
    del graph.node[-2:]
    x = op('Gather', 'abs_x', '/Abs_output_0', constant('abs_x_index', [0], np.int64), axis=1)
    gz = op('Gather', 'gz', 'obs', constant('gz_index', [5], np.int64), axis=1)
    tilt = fade('guard', gz, -np.cos(np.radians(7)), -np.cos(np.radians(10)))
    speed = op('Pow', 'power', fade('speed', x, .08, .20), constant('exponent', .18))
    guard = op('Min', 'protection', speed, tilt)
    tail[0].input[0] = op('Mul', 'blend', tail[0].input[0], guard)
    graph.node.extend(tail)
    onnx.checker.check_model(model, full_check=True)
    result = model.SerializeToString()
    if hashlib.sha256(result).hexdigest() != R25A:
        raise ValueError('Graph bytes differ from release')
    return result


def verify(result, factory):
    def tensors(graph):
        return {t.name: numpy_helper.to_array(t).tobytes() for t in graph.initializer}

    graph = onnx.load_from_string(result).graph
    weights = tensors(graph)
    original = tensors(onnx.load_from_string(factory).graph)
    if len(original) != 8 or any(weights[k] != v for k, v in original.items()):
        raise ValueError('Factory tensors differ')
    print(len(graph.node), sorted({node.op_type for node in graph.node}), 'factory tensors', len(original))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(data, options, providers=['CPUExecutionProvider'])
                for data in (result, factory)]
    rng = np.random.default_rng(42)
    for cmd in [(0, 0, 0), (.2, 0, 0), (-.35, 0, 0), (.8, 0, 0), (0, .4, 0), (0, 0, .6), (.6, .2, .3)]:
        peak = 0.0
        for _ in range(64):
            obs = rng.normal(0, .15, (1, 57)).astype(np.float32)
            obs[0, 5] = -1
            obs[0, 6:9] = cmd
            actual, expected = [s.run(None, {s.get_inputs()[0].name: obs})[0] for s in sessions]
            if actual.shape != (1, 16) or not np.array_equal(actual, expected):
                raise ValueError(f'Guard mismatch for {cmd}')
            peak = max(peak, float(np.max(np.abs(actual - expected))))
        print(cmd, 'max error', peak)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v1', type=Path)
    parser.add_argument('official', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = rebuild(args.v1.read_bytes())
    verify(result, args.official.read_bytes())
    with args.output.open('xb') as output:
        output.write(result)
