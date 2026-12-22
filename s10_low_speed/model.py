"""One SDK-compatible actor. Only the student is optimized."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn


def smooth(x):
    z = torch.clamp(x, 0., 1.)
    return z * z * (3. - 2. * z)


class BandpassGatedMLPActor(nn.Module):
    def __init__(self, official_npz):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(57, 512), nn.ELU(), nn.Linear(512, 256),
                                   nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))
        with np.load(official_npz) as params:
            self.load_state_dict({k: torch.from_numpy(params[k]) for k in params.files})
        self.actor.requires_grad_(False)
        self.register_buffer('center', torch.zeros(57))
        self.register_buffer('scale', torch.ones(57))
        self.student = nn.Sequential(nn.Linear(57, 256), nn.ELU(), nn.Linear(256, 192),
                                     nn.ELU(), nn.Linear(192, 16))

    def predict(self, obs):
        return self.student((obs - self.center) * self.scale)

    def forward(self, obs):
        factory = self.actor(obs)
        cmd = obs[:, 6:9].abs()
        u = cmd.amax(dim=1, keepdim=True)
        g = smooth((u - .005) * 100) * smooth((.58 - u) * 10) * smooth((.40 - cmd[:, 1:2]) * 50)
        return factory + g * (self.predict(obs) - factory)

    def restore(self, ckpt):
        weights = torch.load(ckpt, map_location='cpu', weights_only=True)
        expected = {k for k in self.state_dict() if not k.startswith('actor.')}
        if weights.keys() != expected:
            raise ValueError('Expected center, scale and the six student tensors')
        self.load_state_dict(weights, strict=False)

    def save_student(self, path):
        torch.save({k: v.cpu() for k, v in self.state_dict().items() if not k.startswith('actor.')}, path)

    def export(self, path):
        self.eval().cpu()
        torch.onnx.export(self, torch.zeros(1, 57), str(path), opset_version=18, dynamo=False,
                          input_names=['obs'], output_names=['actions'])
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        tensors = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}
        for key, value in self.actor.state_dict().items():
            if tensors['actor.' + key].tobytes() != value.numpy().tobytes():
                raise ValueError(f'Frozen weight changed during export: {key}')


def extract(policy, output):
    graph = onnx.load(policy).graph
    tensors = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    if len(tensors) != 8 or not all(k.startswith('actor.') for k in tensors):
        raise ValueError('Expected the factory policy')
    np.savez(output, **tensors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-npz', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--extract-from', type=Path)
    mode.add_argument('--init-ckpt', type=Path)
    parser.add_argument('--output', type=Path, default=Path('policy.onnx'))
    args = parser.parse_args()
    if args.extract_from:
        extract(args.extract_from, args.official_npz)
    else:
        actor = BandpassGatedMLPActor(args.official_npz)
        actor.restore(args.init_ckpt)
        actor.export(args.output)
