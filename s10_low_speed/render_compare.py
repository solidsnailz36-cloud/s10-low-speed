"""Render paired SDK trajectories. Use MUJOCO_GL=egl on a headless Linux host."""
import argparse
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
DEMOS = {
    1: ('lowspeed_x_0.05', [(0, 10)]),
    2: ('lowspeed_y_0.05', [(1, 10)]),
    3: ('lowspeed_yaw_0.05', [(2, 10)]),
    4: ('realstrict_y_yaw', [(1, 8), (2, 8)]),
    5: ('track_obstacle_0.8', [(0, 15)]),
}


def trajectory(sdk, model, path, command, duration, strict, markers):
    # The C++ wrapper has one process-wide runner. Simulate each side separately.
    policy = sdk.Policy(path)
    policy.set_hipx_default(.05)
    policy.lib.reset_runner()
    data = mj.MjData(model)
    joints = model.actuator_trnid[:, 0]
    q = model.jnt_qposadr[joints]
    v = model.jnt_dofadr[joints]
    data.qpos[q] = sdk.NOMINAL
    data.qpos[:3] = [0, 0, .42]
    waypoint = 1
    if markers is not None:
        data.qpos[1] = -2.5
        delta = markers[1, :2] - data.qpos[:2]
        half = np.arctan2(delta[1], delta[0]) / 2
        data.qpos[3:7] = [np.cos(half), 0, 0, np.sin(half)]
    mj.mj_forward(model, data)
    previous = np.zeros((2, 16), np.float32)
    frames = []
    for tick in range(-sdk.WARMUP * 1000, duration * 1000):
        mj.mj_step1(model, data)
        if tick % sdk.STEP == 0:
            yaw = sdk.rpy(data.qpos[3:7])[2]
            cmd = np.zeros(3) if tick < 0 else command
            if tick >= 0 and markers is not None:
                cmd, waypoint = sdk.track_command(data, markers, waypoint, command[0], yaw)
            pos, vel, kp, kd, _ = policy.step(data, q, v, cmd / sdk.SCALE)
            targets = np.stack([pos, vel])
            applied = previous if strict else targets
            previous = targets
        if tick == 0:
            start = data.qpos[:2].copy()
            start_yaw = yaw
            last = np.r_[start, yaw]
        data.ctrl[:] = kp * (applied[0] - data.qpos[q]) + kd * (applied[1] - data.qvel[v])
        mj.mj_step2(model, data)
        if tick < 0 or (tick + 1) % (1000 // FPS):
            continue
        current = np.r_[data.qpos[:2], sdk.rpy(data.qpos[3:7])[2]]
        dx, dy, da = current - last
        c, s = np.cos(last[2]), np.sin(last[2])
        speed = FPS * np.array([c * dx + s * dy, c * dy - s * dx, sdk.wrap(da)])
        last = current
        change = np.r_[current[:2] - start, sdk.wrap(current[2] - start_yaw)]
        frames.append((data.qpos.copy(), cmd, speed, change, abs(data.actuator_force).max()))
    return frames


def panel(renderer, model, data, sample, title, scene, second, color, fonts, track):
    pose, cmd, velocity, delta, torque = sample
    camera = mj.MjvCamera()
    camera.lookat[:] = pose[:3] if track else [0, 0, .28]
    camera.distance = 2.5 if track else 1.95
    camera.azimuth = 135 if track else 115
    camera.elevation = -26 if track else -34
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    card = Image.new('RGB', (640, 540), '#101c2c')
    card.paste(Image.fromarray(renderer.render()), (0, 120))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, 5, 539), fill=color)
    draw.text((19, 7), title + '  /  policy.onnx', font=fonts[0], fill=color)
    draw.text((620, 18), f'{scene}   {second:05.2f} s', font=fonts[1], anchor='rm')
    for y, name, values, units in [(39, 'CMD ', cmd, 'm/s  m/s  rad/s'),
                                   (65, 'BODY', velocity, 'vx   vy   wz'),
                                   (91, 'MOVE', delta, 'm    m    rad')]:
        numbers = ' '.join(f'{x:+.3f}' for x in values)
        draw.text((20, y), f'{name}  {numbers}   {units}', font=fonts[1], fill='#edf4fc')
    draw.text((615, 65), f'{torque:4.1f} Nm', anchor='rm', font=fonts[0], fill=color)
    draw.text((615, 94), 'peak |T|', anchor='rm', font=fonts[1])
    return card


def record(args, sdk, index):
    name, segments = DEMOS[index]
    output = args.output_dir / f'demo{index}_{name}.mp4'
    track, strict = index == 5, index == 4
    scene = 'Track' if track else 'RealStrict' if strict else 'Default'
    xml = 'S10_track.xml' if track else 'S10.xml'
    model = mj.MjModel.from_xml_path(str(sdk.MJCF / xml))
    model.opt.timestep = sdk.DT
    model.vis.global_.offheight = 540
    model.vis.global_.offwidth = 640
    data = mj.MjData(model)
    if strict:
        model.body('base_link').ipos[1] = 0
        mj.mj_setConst(model, data)
        model.geom('floor').condim[0] = 6
        model.geom('floor').friction[:] = [1.8, .05, .01]
    markers = np.asarray(sdk.track_inventory(model)['marker_xyz_m']) if track else None
    fonts = [ImageFont.truetype('DejaVuSans-Bold.ttf', 20), ImageFont.truetype('DejaVuSansMono.ttf', 17)]
    ffmpeg = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
              '-s', '1280x540', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'fast',
              '-pix_fmt', 'yuv420p', '-b:v', '3000k', '-maxrate', '3000k', '-bufsize', '6000k',
              '-x264-params', 'nal-hrd=cbr', '-movflags', '+faststart', str(output)]
    with mj.Renderer(model, height=420, width=640, max_geom=max(10000, model.ngeom + 100)) as renderer:
        with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
            for axis, duration in segments:
                cmd = np.eye(3)[axis] * (.8 if track else .05)
                paths = [sdk.SDK / 'policy/policy.onnx', args.policy]
                runs = [trajectory(sdk, model, path, cmd, duration, strict, markers) for path in paths]
                for step, pair in enumerate(zip(*runs), 1):
                    if track and not np.array_equal(pair[0][0], pair[1][0]):
                        raise ValueError('Track trajectories diverged')
                    canvas = Image.new('RGB', (1280, 540))
                    for side, (sample, title, color) in enumerate(zip(pair, ['Official Factory', 'Ours'], ['#ffc46c', '#56e3c4'])):
                        frame = panel(renderer, model, data, sample, title, scene, step / FPS, color, fonts, track)
                        canvas.paste(frame, (640 * side, 0))
                    encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f'Encoding failed for {output}')
    print(output.name, output.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-suite', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--demo', type=int, nargs='+', choices=DEMOS, default=list(DEMOS))
    args = parser.parse_args()
    sys.path.insert(0, str(args.eval_suite.resolve()))
    import run_eval as sdk
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in args.demo:
        record(args, sdk, index)


if __name__ == '__main__':
    main()
