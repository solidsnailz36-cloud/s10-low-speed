"""Serial MuJoCo DAgger, optional P3.5 initialization and P3.6 candidate selection."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from eval_suite_ext import (BACK, DIRECTIONS, KICKS, MAG, MIX, ORDER, PROFILE, SCALE,
                            SPEEDS, TESTS, load_suite, make_model, score)
from model import BandpassGatedMLPActor
from teacher import gate, teacher_v35, teacher_v36


def episodes(it, rng, refine):
    for c in range(3):
        for axis in range(3):
            for sign in (-1,1):
                for mag in MAG[axis]:
                    for warm in (0,200):
                        yield c,sign*np.eye(3)[axis]*mag,warm,420,None
                    if axis==2:
                        for drift in (-.0015,.0015) if not it else (.0005,):
                            yield c,sign*np.eye(3)[axis]*(mag+drift),200,320,rng.choice(KICKS)
                if not it:
                    top = .398 if axis==1 else .577
                    for j,mag in enumerate([.015,.021,.036,.065,.09,.12,*SPEEDS,.385,top]):
                        yield c,sign*np.eye(3)[axis]*mag,0 if j>4 or j%2 else 200,340,rng.choice(KICKS) if j%3==0 else None
                    for mag in rng.uniform(.015,top,5):
                        yield c,sign*np.eye(3)[axis]*mag,0,290,None
                else:
                    for mag in (.15,.36):
                        yield c,sign*np.eye(3)[axis]*mag,0,340,None
        for i,cmd in enumerate(MIX):
            for j in range(8 if it==0 else 3):
                offset = rng.uniform(-.009,.009,3)*(cmd!=0) if j>1 else 0.
                yield c,cmd+offset,0 if j%3==1 else 200,420,rng.choice(KICKS) if j>=2 else None
        if not it:
            for j in range(16):
                cmd = rng.uniform(-1,1,3)
                cmd[j%3] = 0
                cmd *= rng.uniform(.018,.39)/max(abs(cmd))
                yield c,cmd,0,300,None
        if it:
            for axis,t in TESTS:
                for kick in KICKS[(it-1)%2::2]:
                    v = kick.copy()
                    if t<0: v[1] *= -1
                    yield c,np.eye(3)[axis]*t,200,510,v
        for direction in DIRECTIONS.values():
            if refine:
                yield c, np.array(direction)*.05, 100, 900, None
            yield c,PROFILE[100:1000,None]*direction,100,900,None


def sample(c, cmd, warm, n, kick, student, teacher, models, sdk, runner, factory):
    """Only the student drives DAgger rollouts. The teacher labels the visited observations."""
    m = models[c]
    lib = runner.lib
    d = mj.MjData(m)
    d.qpos[:3] = [0,0,.42]
    q,dq = d.qpos[7:],d.qvel[6:]
    q[:] = sdk.NOMINAL
    mj.mj_forward(m,d)
    lib.reset_runner()
    buffer = np.empty((5,16),np.float32)
    x = np.zeros((n,57),np.float32)
    y = np.empty((n,16),np.float32)
    commands = np.broadcast_to(cmd,(n,3))
    zero = np.zeros(3)
    prev,last = np.zeros(16),np.zeros(16,np.float32)
    kp0 = np.tile([80.,80.,80.,0.],4)
    kd0 = np.tile([2.,2.,2.,.8],4)
    for k in range(-warm,n):
        if kick is not None and k==(400 if n==510 else 190):
            angle = sdk.rpy(d.qpos[3:7])[2]
            co,si = np.cos(angle),np.sin(angle)
            d.qvel[0] += kick[0]*co-kick[1]*si
            d.qvel[1] += kick[1]*co+kick[0]*si
            d.qvel[5] += kick[2]
        mj.mj_step1(m,d)
        if k>=0:
            if d.xmat[1, 8] < math.cos(math.radians(35)):
                return x[:k], y[:k]
            o = x[k]
            o[:3] = d.sensordata[7:10]*.25
            o[3:6] = -d.xmat[1,6:9]
            o[6:9] = commands[k]
            o[9:21] = (q-sdk.NOMINAL)[ORDER[:12]]
            o[25:41] = dq[ORDER]*.05
            o[41:] = last
            y[k] = teacher(o)
        if k < 0 or (student and teacher is teacher_v35):
            inputs = q,dq,d.sensordata[7:10],sdk.rpy(d.sensordata[:4]),zero if k<0 else commands[k]/sdk.SCALE
            err = lib.run_policy(*(np.asarray(x,np.float32) for x in inputs),buffer.ravel())
            if err: raise RuntimeError(err.decode())
            pos,velgoal,kp,kd,raw = buffer
            current = pos+velgoal
        else:
            if student:
                raw = student.run(['actions'], {'obs': o[None]})[0][0]
            else:
                f = factory.run(['actions'], {'obs': o[None]})[0][0]
                raw = f + gate(o)*(y[k] - f)
            ratio = min(1.,(k+warm)/150.)
            kp = kp0*(.2+.8*ratio)
            kd = kd0*(1.5 if k+warm<150 else 1.)
            current = sdk.NOMINAL+raw[BACK]*SCALE*ratio
        last[:] = raw
        applied = prev if c else current
        prev = current
        goal = applied*kp
        goal[3::4] = kd[3::4]*applied[3::4]
        for j in range(20):
            if j: mj.mj_step1(m,d)
            d.ctrl[:] = goal-kp*q-kd*dq
            mj.mj_step2(m,d)
    return x,y


def collect(args, iteration, refine, source, models, sdk):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    factory_path = sdk.SDK / 'policy/policy.onnx'
    factory = ort.InferenceSession(str(factory_path), opts, providers=['CPUExecutionProvider'])
    student = ort.InferenceSession(str(source), opts, providers=['CPUExecutionProvider']) if source else None
    runner = sdk.Policy(source if source and not refine else factory_path)
    teacher = teacher_v36 if refine else teacher_v35
    rng = np.random.default_rng(args.seed + (30000 if refine else 0) + iteration)
    jobs = [(*job, student) for job in episodes(iteration + int(refine), rng, refine)]
    if refine and not iteration:
        jobs.extend((*job, None) for job in episodes(0, rng, refine))
    if args.smoke:
        jobs = [(0, np.array([0, .05, 0]), 10, 50, None, student)]
    data = []
    for c, cmd, warm, n, kick, driver in jobs:
        x, y = sample(c, cmd, warm, n, kick, driver, teacher, models, sdk, runner, factory)
        group = np.zeros(len(x), np.int64)
        weight = np.ones(len(x), np.float32)
        weight[:100] = 2.
        if cmd.ndim == 2:
            group[550:] = 1
            weight[550:] = 3.
        elif n == 900:
            group[800:] = 2
        elif warm and cmd[2] != 0:
            weight[:300] *= 2.5 if c == 0 else 1.7
        elif abs(cmd[0]) > 0 and not any(cmd[1:]):
            weight *= 1.5
        data.append((x, y, weight, group))
    return tuple(map(np.concatenate, zip(*data)))


def fit(net, datasets, iteration, refine, smoke):
    device = torch.device('cpu' if smoke or not torch.cuda.is_available() else 'cuda')
    net.to(device).train()
    x, y, weight, group = [torch.as_tensor(np.concatenate(z), device=device) for z in zip(*datasets)]
    if not torch.isfinite(y).all() or len(x) < 2:
        raise ValueError('Invalid teacher samples')
    if not iteration and not refine:
        net.center.copy_(x.mean(0))
        floor = torch.tensor([.06]*3 + [.025]*3 + [.06]*3 + [.07]*16 + [.08]*16 + [.18]*16, device=device)
        net.scale.copy_(1/x.std(0).maximum(floor))
        net.scale[6:9] = torch.tensor([11., 26., 28.], device=device)
    slow = x[:, 6:9].abs().amax(1) < .08
    if refine or iteration:
        weight *= 1 + 1.4*slow.float() + 1.3*(slow & (x[:, 8].abs() > .02)).float()
    if refine:
        weight[group == 1] = 3.
        weight[group == 2] = 4.
        if iteration >= 1:
            weight[(x[:, 7] < -.02) & slow & (group == 0)] *= 2.4
            weight[(x[:, 8].abs() > .02) & slow & (group == 0)] *= 1.4
        if iteration == 2:
            weight[(x[:, 8].abs() - .03).abs() < .002] *= 2.6
    steps = ((100000, 85000, 110000) if refine else (100000, 85000, 90000, 110000))[iteration]
    initial = ((.0006, .00036, .00021) if refine else (.0015, .00055, .00038, .00024))[iteration]
    if smoke:
        steps = 1
    pools = [torch.where(group == j)[0] for j in range(3)] if refine and not smoke else [torch.arange(len(x), device=device)]
    sizes = [1536, 307, 205] if len(pools) == 3 else [min(len(x), 2048)]
    if not all(map(len, pools)):
        raise ValueError('Incomplete DAgger sample groups')
    opt = torch.optim.Adam(net.student.parameters(), lr=initial, fused=device.type == 'cuda')
    noise = torch.tensor([0.]*9 + [.003]*32 + [.006]*16, device=device)
    focus = torch.ones(16, device=device)
    focus[12:] = 2.
    focus[:12:3] = 1.5
    for step in range(steps + (0 if smoke else 10)):
        k = max(0, step - 10) // 100 * 100
        if step >= 10 and (step-10) % 100 == 0:
            opt.param_groups[0]['lr'] = .000001 + .5*initial*(1 + math.cos(math.pi*k/steps))
        amp = .25 + .75*min(1., (steps-k)/(.3*steps))
        idx = torch.cat([p[torch.randint(len(p), (n,), device=device)] for p, n in zip(pools, sizes)])
        clean = x[idx]
        state = clean + torch.randn_like(clean)*noise*amp*(torch.rand(len(idx), 1, device=device) < .40)
        error = net.predict(state) - y[idx]
        robust = nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction='none', beta=.005)
        loss = ((robust*focus + 1.5*error.square()) * weight[idx, None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError('Non-finite loss')
    print('frames', len(x), 'updates', step+1, 'loss', loss.item(), flush=True)


def average(directory, net, fraction):
    a, b = [torch.load(directory / f'iter{i}.pt', map_location='cpu', weights_only=True) for i in (1, 2)]
    state = {key: torch.lerp(a[key], b[key], fraction/10) if key.startswith('student.') else a[key] for key in a}
    net.load_state_dict(state, strict=False)
    prefix = directory / f'avg{fraction}'
    net.save_student(prefix.with_suffix('.pt'))
    net.export(prefix.with_suffix('.onnx'))


def stage(args, sdk, models, directory, initial):
    directory.mkdir(parents=True, exist_ok=True)
    refine = initial is not None
    source = None
    datasets = []
    for iteration in range(1 if args.smoke else 3 if refine else 4):
        torch.manual_seed(args.seed + iteration)
        net = BandpassGatedMLPActor(args.official_npz)
        if iteration:
            net.restore(source.with_suffix('.pt'))
        elif refine:
            net.restore(initial)
            source = directory / 'init.onnx'
            net.export(source)
        datasets.append(collect(args, iteration, refine, source, models, sdk))
        fit(net, datasets, iteration, refine, args.smoke)
        source = directory / f'iter{iteration}.onnx'
        net.save_student(source.with_suffix('.pt'))
        net.export(source)
    if args.smoke:
        sdk.Policy(source)
        print('smoke OK', source.stat().st_size, 'bytes')
    elif refine:
        for fraction in (5, 8):
            average(directory, net, fraction)
        chosen = 'avg8'
        if args.select:
            scores = [score(args.eval_suite, directory / (tag + '.onnx'))
                      for tag in ['iter0', 'iter1', 'iter2', 'avg5', 'avg8']]
            chosen = min(scores, key=lambda entry: entry['penalty'])['name']
            (directory / 'selection.json').write_text(json.dumps({'best': chosen, 'rounds': scores}, default=sdk.encode))
        shutil.copyfile(directory / (chosen + '.onnx'), directory / 'policy.onnx')
    return source.with_suffix('.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-npz', type=Path, required=True)
    parser.add_argument('--mujoco-xml', type=Path, required=True)
    parser.add_argument('--eval-suite', type=Path, help='Default: directory containing the factory NPZ')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=6142)
    parser.add_argument('--init-ckpt', type=Path, help='P3.5 student state, skip the initial four iterations')
    parser.add_argument('--select', action='store_true', help='Score all five candidates instead of taking avg8')
    parser.add_argument('--smoke', action='store_true', help='One short trajectory, optimizer step and export')
    args = parser.parse_args()
    args.eval_suite = args.eval_suite or args.official_npz.parent
    torch.set_num_threads(1)
    sdk = load_suite(args.eval_suite)
    models = [make_model(sdk, args.mujoco_xml, c)[0] for c in range(3)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
            stage(args, sdk, models, Path(tmp), args.init_ckpt)
        return
    initial = args.init_ckpt or stage(args, sdk, models, args.output_dir / 'p35', None)
    stage(args, sdk, models, args.output_dir, initial)


if __name__ == '__main__':
    main()
