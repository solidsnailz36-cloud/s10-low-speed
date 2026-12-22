"""Evaluate an SDK-compatible ONNX policy in the official S10 MuJoCo scenes."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import mujoco as mj
import numpy as np
import onnxruntime as ort

SUITE = Path(__file__).resolve().parent
SDK = SUITE.parent / 'sdk_deploy/src/S10_sdk_deploy'
MJCF = SDK / 'S10_description/s10_mjcf/mjcf'
DT = .001
STEP = 20
SCALE = np.array([1.5, .5, .6])
LEGS = ('fl', 'fr', 'hl', 'hr')
JOINTS = [f'{leg}_{part}_joint' for leg in LEGS for part in ('hipx', 'hipy', 'knee', 'wheel')]
NOMINAL = np.array([.05, -.35, .65, 0, -.05, -.35, .65, 0, .05, .35, -.65, 0, -.05, .35, -.65, 0])
WARMUP = 4


def rpy(q):
    w, x, y, z = q
    return np.array([np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))])


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


class Policy:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        if [x.name for x in session.get_inputs()] != ['obs'] or 'actions' not in [x.name for x in session.get_outputs()]:
            raise ValueError('SDK requires input obs and output actions')
        probe = session.run(['actions'], {'obs': np.zeros((1, 57), np.float32)})[0]
        if probe.shape != (1, 16) or probe.dtype != np.float32 or not np.isfinite(probe).all():
            raise ValueError('SDK actions must be finite float32[1,16]')
        self.graph = {'input': 'obs', 'output': 'actions', 'shape': [[1, 57], [1, 16]]}
        del session
        source = SDK / 'run_policy/s10_policy_runner.hpp'
        wrapper = SUITE / 'runner.cpp'
        library = SUITE / 'runner.so'
        if not library.exists() or library.stat().st_mtime < max(p.stat().st_mtime for p in (source, wrapper, Path(__file__))):
            copied = source.read_text()
            needle = 'session_options_.SetIntraOpNumThreads(4);'
            if copied.count(needle) != 1 or copied.count('\npublic:\n') != 1:
                raise ValueError('Review changes to the SDK runner before rebuilding the evaluation copy')
            copied = copied.replace(needle, 'session_options_.SetIntraOpNumThreads(1);\n        session_options_.SetInterOpNumThreads(1);')
            copied = copied.replace('\npublic:\n', '\npublic:\n    const VecXf& raw_action_for_eval() const { return last_action_eigen; }\n    void setHipxDefault(float value) { dof_default_eigen_policy(0)=value; dof_default_eigen_policy(3)=-value; dof_default_eigen_policy(6)=value; dof_default_eigen_policy(9)=-value; dof_default_eigen_robot(0)=value; dof_default_eigen_robot(4)=-value; dof_default_eigen_robot(8)=value; dof_default_eigen_robot(12)=-value; }\n')
            (SUITE / 's10_policy_runner_eval.hpp').write_text(copied)
            ort_dir = SDK / 'third_party/onnxruntime/x86'
            inc = [SDK / p for p in ('run_policy', 'include/types', 'include/utils', 'third_party/eigen')] + [ort_dir / 'include']
            tmp = library.with_suffix('.so.tmp')
            subprocess.run(['g++', '-std=c++17', '-O1', '-fPIC', '-shared', *(f'-I{p}' for p in inc),
                            str(wrapper), f'-L{ort_dir / "lib"}', f'-Wl,-rpath,{ort_dir / "lib"}',
                            '-lonnxruntime', '-o', str(tmp)], check=True, timeout=100)
            tmp.replace(library)
        self.lib = ctypes.CDLL(str(library))
        self.lib.init_runner.argtypes = [ctypes.c_char_p]
        self.lib.init_runner.restype = ctypes.c_char_p
        self.lib.set_hipx_default.argtypes = [ctypes.c_float]
        self.lib.set_hipx_default.restype = None
        self.lib.reset_runner.argtypes = []
        self.lib.reset_runner.restype = None
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        self.lib.run_policy.argtypes = [f32] * 6
        self.lib.run_policy.restype = ctypes.c_char_p
        error = self.lib.init_runner(os.fsencode(path))
        if error:
            raise RuntimeError(error.decode())
        self.buffer = np.empty((5, 16), np.float32)

    def set_hipx_default(self, value):
        self.lib.set_hipx_default(value)

    def step(self, data, qadr, vadr, steer):
        inputs = (data.qpos[qadr], data.qvel[vadr], data.sensordata[7:10], rpy(data.sensordata[:4]), steer)
        error = self.lib.run_policy(*(np.asarray(x, np.float32) for x in inputs), self.buffer.ravel())
        if error or not np.isfinite(self.buffer).all():
            raise RuntimeError(error.decode() if error else 'ONNX actions became non-finite')
        return self.buffer


def geom_name(model, geom):
    return model.geom(geom).name or (model.mesh(model.geom_dataid[geom]).name if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH else str(geom))


def track_inventory(model):
    track = ET.parse(MJCF / 'S10_track.xml').getroot()
    scene = ET.parse(MJCF / 'scene.xml').getroot()
    overlay = ET.parse(MJCF / 'track_overlay.xml').getroot()
    markers = [list(map(float, node.attrib['pos'].split())) for node in overlay.iter('geom')
               if node.get('name', '').startswith('track_waypoint_')]
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    scene_body = model.body('main_body').id
    parts = []
    mesh_attributes = {a.attrib['name']: a.attrib for a in scene.iter('mesh')}
    for geom in np.flatnonzero(model.geom_bodyid == scene_body):
        gid = int(geom)
        name = geom_name(model, gid)
        mid = int(model.geom_dataid[gid])
        first = int(model.mesh_vertadr[mid]); count = int(model.mesh_vertnum[mid])
        xyz = model.mesh_vert[first:first + count] @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        lo = xyz.min(axis=0); hi = xyz.max(axis=0)
        parts.append({'geom': gid, 'type': 'mesh', 'mesh': name, 'asset': mesh_attributes[name],
                      'world_min_m': lo, 'world_max_m': hi, 'world_center_m': (lo+hi)/2, 'world_size_m': hi-lo,
                      'scene_xml_asset_line': 2+int(name.split('_')[1]), 'scene_xml_geom_line': 2193+int(name.split('_')[1])})
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    # A downward ray along each marker segment retains visible substrate and overhead geometry.
    segments = []
    for a, b in zip(np.array(markers[:-1]), np.array(markers[1:])):
        delta = b-a
        profile = []
        for fraction in np.linspace(0, 1, int(np.linalg.norm(delta[:2]) / .25) + 2):
            x, y = (a + fraction * delta)[:2]; gid = np.array([-1], np.int32)
            depth = mj.mj_ray(model, data, np.array([x, y, 15.]), np.array([0., 0., -1.]), group, True, -1, gid)
            if gid[0] >= 0:
                profile.append([float(x), float(y), 15-depth, int(gid[0])])
        segments.append({'from_m': a, 'to_m': b, 'recommended_heading_deg': np.degrees(np.arctan2(delta[1], delta[0])),
                         'overlay_grade': delta[2]/np.linalg.norm(delta[:2]), 'top_ray_xy_z_geom': profile})
    return {'includes': [a.attrib['file'] for a in track.findall('include')],
            'scene_source_body': scene.find('worldbody/body').attrib,
            'geometry_note': 'Scene declares mesh pieces without semantic obstacle names. World bounds below are initial pose. Waypoint overlay is non-colliding. Top ray can hit overhead before support.',
            'marker_xyz_m': markers, 'segments': segments, 'collision_meshes': parts}


def track_command(data, markers, route_index, speed, yaw):
    while route_index < 3 and np.linalg.norm(data.qpos[:2] - markers[route_index, :2]) < .65:
        route_index += 1
    target = markers[route_index, :2] - data.qpos[:2]
    error = wrap(np.arctan2(target[1], target[0]) - yaw)
    return np.array([speed, 0, np.clip(1.8 * error, -.6, .6)]), route_index


def run_case(policy, model, name, commanded, delay=False, markers=None, hipx_offset=.05):
    begin = time.perf_counter()
    data = mj.MjData(model)
    floor = model.geom('floor').id
    base = model.body('base_link').id
    wheels = [model.body(leg + '_wheel').id for leg in LEGS]
    wheel_geoms = [next(int(g) for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER) for body in wheels]
    wheel_index = {geom: i for i, geom in enumerate(wheel_geoms)}
    joint_ids = model.actuator_trnid[:, 0]
    assert [model.joint(int(j)).name for j in joint_ids] == JOINTS
    assert np.all(model.actuator_gear[:, 0] == 1) and model.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    qadr = model.jnt_qposadr[joint_ids]; vadr = model.jnt_dofadr[joint_ids]
    data.qpos[:3] = [0, -2.5 if markers is not None else 0, .42]
    data.qpos[qadr] = NOMINAL
    hipx_signs = np.array([1, -1, 1, -1], dtype=np.float64)
    data.qpos[qadr[[0, 4, 8, 12]]] = hipx_signs * hipx_offset
    policy.set_hipx_default(hipx_offset)
    route_index = 1
    if markers is not None:
        start_direction = markers[1, :2] - data.qpos[:2]
        initial_yaw = np.arctan2(start_direction[1], start_direction[0]); data.qpos[3:7] = [np.cos(initial_yaw/2), 0, 0, np.sin(initial_yaw/2)]
    duration = 26 if markers is not None else 6
    start_tick = WARMUP * 1000; end_tick = (WARMUP + duration) * 1000
    mj.mj_forward(model, data)
    initial_xyz = data.qpos[:3].copy(); initial_yaw = rpy(data.qpos[3:7])[2]
    policy.lib.reset_runner()
    previous_targets = np.zeros((2, 16), np.float32)
    applied = np.zeros_like(previous_targets)
    last_raw = None; action_delta_sq = 0.; action_n = 0
    start = None; path = []; contact_settings = set(); delay_probes = []
    force = np.empty(6); tau_sum = np.zeros(16); tau_sq = np.zeros(16); tau_abs_sum = np.zeros(16); tau_peak = np.zeros(16)
    sliding = np.zeros(4); on_samples = np.zeros(4); clear_max = np.full(4, -np.inf); clear_n = np.zeros(4)
    all_clear = 0; zero_load = 0; all_clear_run = 0; longest_air = 0
    body_observations = []; scene_support = []; velocity_error = []; zero = np.zeros(3)
    yaw_net = 0.; yaw_prev = None; fall_count = 0; fallen_at = None
    running_path = 0.; path_last = None
    for tick in range(end_tick):
        mj.mj_step1(model, data)
        xyz = data.qpos[:3].copy(); angles = rpy(data.qpos[3:7]); yaw = angles[2]
        measured = tick >= start_tick
        if tick == start_tick:
            start = xyz.copy(); yaw_start = yaw; yaw_prev = yaw; path_last = xyz[:2].copy()
        if tick % STEP == 0:
            effective = commanded if measured else zero
            if measured and markers is not None:
                effective, route_index = track_command(data, markers, route_index, commanded[0], yaw)
            pos, vel, kp, kd, raw = policy.step(data, qadr, vadr, effective / SCALE)
            targets = np.stack((pos, vel))
            applied[:] = previous_targets if delay else targets
            if measured and tick < start_tick + 3 * STEP:
                delay_probes.append({'sim_s': tick * DT, 'command': effective.copy(), 'new_target': targets.copy(),
                                     'previous_target': previous_targets.copy(), 'applied_target': applied.copy(),
                                     'applied_equals_previous': bool(np.array_equal(applied, previous_targets))})
            previous_targets[:] = targets
            if measured and last_raw is not None:
                action_delta_sq += np.sum((raw-last_raw).astype(np.float64)**2); action_n += len(raw)
            if measured:
                last_raw = raw.copy()
        data.ctrl[:] = kp*(applied[0]-data.qpos[qadr]) + kd*(applied[1]-data.qvel[vadr])
        mj.mj_step2(model, data)
        if not measured:
            continue
        yaw_net += wrap(yaw-yaw_prev); yaw_prev = yaw
        c, s = np.cos(yaw), np.sin(yaw); world_vel = data.qvel[:2]
        moving = np.array([c*world_vel[0]+s*world_vel[1], -s*world_vel[0]+c*world_vel[1], wrap(rpy(data.qpos[3:7])[2]-yaw)/DT])
        velocity_error.append(moving - effective)
        path_delta = xyz[:2]-path_last; running_path += np.linalg.norm(path_delta); path_last = xyz[:2]
        tilt = np.arccos(np.clip(data.xmat[base, 8], -1, 1))
        body_observations.append([angles[0], angles[1], xyz[2], tilt])
        fall_count = fall_count + 1 if tilt > np.pi/3 else 0
        if fall_count >= 250 and fallen_at is None:
            fallen_at = (tick - 249)*DT
        tau = data.actuator_force
        tau_sum += tau; tau_sq += tau*tau; tau_abs_sum += np.abs(tau); tau_peak = np.maximum(tau_peak, np.abs(tau))
        loads = np.zeros(4); slip_weighted = np.zeros(4); scene_contacts = set()
        for j in range(data.ncon):
            contact = data.contact[j]; g0, g1 = int(contact.geom1), int(contact.geom2)
            i = wheel_index.get(g0, wheel_index.get(g1))
            if i is None:
                continue
            other = g1 if g0 == wheel_geoms[i] else g0
            if other in wheel_index:
                continue
            mj.mj_contactForce(model, data, j, force)
            normal_force = force[0]
            if normal_force <= 0:
                continue
            if other == floor:
                contact_settings.add((int(contact.dim), *map(float, contact.friction)))
            elif markers is not None and normal_force > 1.0 and model.geom_bodyid[other] == model.body('main_body').id:
                scene_contacts.add(other)
            if markers is None and other == floor:
                g = wheel_geoms[i]; side = data.geom_xmat[g].reshape(3, 3)[:, 2]
                normal = contact.frame[:3]; side = side - normal*np.dot(normal, side)
                side /= max(np.linalg.norm(side), 1e-12)
                body = wheels[i]; cv = data.cvel[body]; ref = data.subtree_com[model.body_rootid[body]]
                speed = abs(np.dot(cv[3:] + np.cross(cv[:3], contact.pos-ref), side))
                slip_weighted[i] += normal_force * speed
            loads[i] += normal_force
        loaded = loads > 1
        sliding += DT*np.divide(slip_weighted, loads, out=np.zeros(4), where=loaded)
        on_samples += loaded
        zero_load += not loaded.any()
        if markers is None:
            zaxis = np.minimum(1, np.abs(data.geom_xmat[wheel_geoms, 8]))
            sizes = model.geom_size[wheel_geoms]
            clear = 1000*(data.geom_xpos[wheel_geoms, 2] - sizes[:, 0]*np.sqrt(1-zaxis*zaxis) - sizes[:, 1]*zaxis)
            clear_max = np.maximum(clear_max, clear); clear_n += clear > 5
            clear_all = bool(np.all(clear > 5)); all_clear += clear_all
            all_clear_run = all_clear_run + 1 if clear_all else 0; longest_air = max(longest_air, all_clear_run)
        elif scene_contacts:
            scene_support += [(tick * DT, g) for g in sorted(scene_contacts)]
        if markers is not None and tick % 50 == 0:
            path.append([tick*DT, *xyz.tolist(), yaw, np.degrees(tilt), route_index, *effective.tolist(), sorted(scene_contacts)])
    n = end_tick-start_tick
    final = data.qpos[:3].copy(); yaw_net += wrap(rpy(data.qpos[3:7])[2]-yaw_prev)
    if markers is not None:
        path.append([end_tick*DT, *final.tolist(), rpy(data.qpos[3:7])[2], float(np.degrees(tilt)), route_index, *effective.tolist(), []])
    running_path += np.linalg.norm(final[:2]-path_last)
    delta = final-start; c, s = np.cos(yaw_start), np.sin(yaw_start)
    initial_delta = np.array([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]])
    body = np.array(body_observations); errors = np.array(velocity_error)
    result = {'case': name, 'window_s': [WARMUP, WARMUP+duration], 'command_physical': commanded, 'hipx_offset_rad': float(hipx_offset),
              'hipx_observation_default_matches_initial_joint': True,
              'steer': commanded/SCALE, 'robot_init_xyz_m': initial_xyz, 'robot_init_yaw_rad': initial_yaw,
              'window_start_xyz_m': start, 'end_xyz_m': final, 'world_delta_xy_m': delta[:2], 'initial_body_delta_xy_m': initial_delta,
              'initial_body_mean_vx_vy_wz': [*(initial_delta/duration), yaw_net/duration], 'delta_yaw_rad': yaw_net,
              'delta_yaw_deg': np.degrees(yaw_net), 'roll_pitch_std_deg': np.degrees(body[:, :2].std(axis=0)),
              'z_std_m': body[:, 2].std(), 'max_tilt_deg': np.degrees(body[:, 3].max()), 'fell_at_s': fallen_at,
              'path_length_xy_m': running_path, 'action_rate_rms': np.sqrt(action_delta_sq/action_n),
              'torque_mean_signed_nm': tau_sum/n, 'torque_rms_nm': np.sqrt(tau_sq/n), 'torque_mean_abs_nm': tau_abs_sum/n, 'torque_abs_peak_nm': tau_peak, 'torque_squared_time_nm2_s': tau_sq*DT,
              'velocity_error_moving_heading_mean': errors.mean(axis=0),
              'velocity_error_moving_heading_rmse': np.sqrt(np.mean(errors**2, axis=0)), 'no_wheel_load_percent': 100*zero_load/n,
              'loaded_contact_percent': 100*on_samples/n, 'contact_parameters_observed': sorted(contact_settings),
              'base_com_m': model.body_ipos[base].copy(), 'floor_friction': model.geom_friction[floor].copy(),
              'wheel_friction': model.geom_friction[wheel_geoms].copy(), 'floor_condim': int(model.geom_condim[floor]),
              'wheel_condim': model.geom_condim[wheel_geoms].copy(), 'floor_wheel_priority': model.geom_priority[[floor, *wheel_geoms]].copy(),
              'delay_s': STEP*DT if delay else 0, 'delay_probes': delay_probes, 'wall_s': time.perf_counter()-begin}
    if delay and not all(p['applied_equals_previous'] for p in delay_probes):
        raise AssertionError('One-step delay did not take effect')
    if markers is None:
        result.update(wheel_max_clearance_mm=clear_max, wheel_over_5mm_percent=100*clear_n/n,
                      lateral_load_slip_wheels_m=sliding, lateral_load_slip_total_m=sliding.sum(),
                      all_wheels_over_5mm_percent=100*all_clear/n, longest_all_wheels_over_5mm_s=longest_air*DT)
    else:
        result.update(track_evidence(model, markers, path, scene_support))
    return result


def track_evidence(model, markers, trace, support):
    support_by_geom = {}
    for ts, gid in support:
        entry = support_by_geom.setdefault(gid, [ts, ts, 0])
        entry[1] = ts; entry[2] += 1
    markers_reached = []
    for i, marker in enumerate(markers):
        near = next((row for row in trace if np.linalg.norm(np.array(row[1:3])-marker[:2]) < .35
                     and abs(row[3]-marker[2]-.42) < .4), None)
        if near is not None:
            markers_reached.append([i, near[0]])
    positions = np.array([row[1:3] for row in trace]); ts = np.array([row[0] for row in trace]); stationary = []
    for i in range(len(trace)):
        j = np.searchsorted(ts, ts[i]-2.0+1e-7)
        if ts[i]-ts[0] >= 2.0 and np.max(np.linalg.norm(positions[j:i+1]-positions[j], axis=1)) < .1:
            stationary.append(float(ts[i]))
    by_mesh = {geom_name(model, gid): gid for gid in support_by_geom}
    ramp = by_mesh.get('mesh_2183'); deck = by_mesh.get('mesh_1677')
    direction = markers[1,:2]-positions[0]; direction /= np.linalg.norm(direction)
    ramp_exit = None if ramp is None or deck is None else next(
        (row for row in trace if row[2] > 5.65 and row[3] > .72 and deck in row[10]
         and row[0] > support_by_geom[ramp][1]), None)
    traversed = ['entrance ramp to first elevated deck'] if ramp_exit else []
    return {'route': 'initial +Y toward overlay waypoint 001, then 002/003 if reached; fixed forward command and proportional heading correction',
            'trace_columns': ['sim_s','x_m','y_m','z_m','yaw_rad','tilt_deg','target_waypoint','cmd_vx','cmd_vy','cmd_wz','loaded_scene_geom_ids'],
            'trace': trace, 'reached_waypoints': markers_reached, 'traversed': traversed, 'entrance_exit_evidence': ramp_exit,
            'start_heading_advance_m': float((positions[-1]-positions[0]) @ direction),
            'scene_geom_contact': [{'id': gid, 'name': geom_name(model,gid), 'first_s': v[0], 'last_s': v[1], 'samples': v[2]}
                                   for gid, v in sorted(support_by_geom.items())],
            'stalled_at_s': stationary[0] if stationary else None,
            'stall_criterion': 'within radius 0.1 m over trailing 2 s with nonzero forward command (first qualifying endpoint)',
            'fall_criterion': 'body-up tilt >60 degrees for 250 consecutive physics samples',
            'obstacle_criterion': 'load-bearing mesh_2183 contact then mesh_1677 contact with base y >5.65 m and z >0.72 m; route reaching a marker alone does not count'}


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hipx-diagnostic', action='store_true')
    args = parser.parse_args()
    path = args.policy.resolve(strict=True); out = args.out.resolve()
    if not out.is_relative_to(SUITE):
        parser.error('--out must be in eval_suite')
    policy = Policy(path)
    if args.hipx_diagnostic:
        cases = []
        for offset_name, offset in (('sdk', .05), ('training', .10)):
            for axis, command in [('zero', np.zeros(3)), ('x', np.array([.05, 0., 0.])),
                                  ('y', np.array([0., .05, 0.])), ('yaw', np.array([0., 0., .05]))]:
                model = mj.MjModel.from_xml_path(str(MJCF / 'S10.xml')); model.opt.timestep = DT
                result = run_case(policy, model, f'{offset_name}_{axis}', command, hipx_offset=offset)
                cases.append(result)
                print(offset_name, axis, result['initial_body_mean_vx_vy_wz'], result['wheel_over_5mm_percent'], flush=True)
        payload = {'policy': str(path), 'physics_dt_s': DT, 'policy_dt_s': STEP*DT,
                   'window_s': [WARMUP, WARMUP+6], 'hipx_offset_magnitude_rad': {'sdk': .05, 'training': .10},
                   'method': 'same SDK runner, same fixed nominal pose except signed hipx default and initial hipx, same 4 s zero warmup and 6 s measurement window',
                   'cases': cases}
        out.write_text(json.dumps(payload, default=encode, allow_nan=False, ensure_ascii=False, indent=2) + '\n')
        return
    axes = list(zip(('x', 'y', 'yaw'), .05*np.eye(3)))
    suites = {'A': [], 'B': [], 'C': [], 'D': []}
    standard = mj.MjModel.from_xml_path(str(MJCF / 'S10.xml')); standard.opt.timestep = DT
    assert abs(standard.body('base_link').ipos[1] - .057317) < 1e-8
    def case(section, model, name, command, delay=False, markers=None):
        result = run_case(policy, model, name, np.array(command), delay, markers)
        suites[section].append(result)
        print(section, name, [round(x, 6) for x in result['initial_body_mean_vx_vy_wz']], round(result['wall_s'], 2), flush=True)
    case('A', standard, 'zero', [0,0,0])
    for name, command in axes:
        case('A', standard, 'physical_'+name, command)
    case('A', standard, 'physical_neg_y', [0,-.05,0])
    for i, (name, _) in enumerate(axes):
        case('A', standard, 'steer_'+name, .05*np.eye(3)[i]*SCALE)
    for name, zero_com, hard in [('ZeroCOM', True, False), ('HardFloor', False, True), ('RealStrict', True, True)]:
        model = mj.MjModel.from_xml_path(str(MJCF / 'S10.xml')); model.opt.timestep = DT
        if zero_com:
            model.body('base_link').ipos[1] = 0.; mj.mj_setConst(model, mj.MjData(model))
        if hard:
            model.geom('floor').condim[0] = 6; model.geom('floor').friction[:] = [1.8,.05,.01]
        for axis, command in axes:
            case('B', model, name+'_'+axis, command, hard)
    for name, command in [('x', [.8,0,0]), ('y', [0,.4,0]), ('yaw', [0,0,.6]), ('combined', [.6,.2,.3])]:
        case('C', standard, name, command)
    del standard, model
    track = mj.MjModel.from_xml_path(str(MJCF / 'S10_track.xml')); track.opt.timestep = DT
    inventory = track_inventory(track); markers = np.asarray(inventory['marker_xyz_m'])
    for speed in (.6, .8):
        case('D', track, 'vx_'+str(speed), [speed,0,0], markers=markers)
    policy_order = [j for j in JOINTS if '_wheel_' not in j] + [j for j in JOINTS if '_wheel_' in j]
    result = {'policy': str(path), 'policy_io': policy.graph, 'engine': {'mujoco': mj.__version__, 'onnxruntime': ort.__version__},
              'physics_dt_s': DT, 'policy_dt_s': STEP*DT, 'wheel_order': LEGS, 'joint_order': JOINTS, 'raw_policy_action_order': policy_order,
              'method': {'initial_body': 'world XY displacement rotated by initial heading of measurement window, divided by duration; unwrapped yaw difference / duration',
                         'tracking': 'world horizontal linear velocity transformed by instantaneous heading; yaw is wrapped one-step yaw derivative; actual minus command',
                         'clearance': 'collision cylinder lowest point versus z=0; >5 mm strict. All four >5 mm simultaneously is airborne by geometry; no-load is separate.',
                         'slip': 'loaded wheel summed positive normal force >1 N. For each wheel integrate normal-force-weighted abs(world point velocity dot wheel axle projected into contact tangent); absolute lateral travel, sum wheels.',
                         'heat': 'sum squared realized actuator torques times dt, units N^2 m^2 s, current/heating proxy only',
                         'action_rate': 'RMS raw network first difference at 50 Hz over 16 channels, both outputs inside measurement window, no division by dt',
                         'contact': 'observed active load-bearing floor-wheel contact dim and mixed friction [slide1, slide2, torsion, roll1, roll2]',
                         'delay': 'FIFO shifts only scaled joint target position and velocity by one 20 ms policy step; current-step PD gains retained',
                         'simulation': 'official C++ runner copied with one ORT thread and original raw-output accessor; feeds SDK-calibrated state directly. Official sim/inverse DDS joint calibrations cancel. PD has zero feedforward, MuJoCo actuator limit applies. Fixed nominal SDK stance then 4 s warm-up.'},
              'suites': suites, 'track_inventory': inventory}
    expected = {'A': 8, 'B': 9, 'C': 4, 'D': 2}
    assert {k: len(v) for k, v in suites.items()} == expected
    for section in suites.values():
        for result_case in section:
            assert all(len(result_case[k])==16 for k in ('torque_rms_nm','torque_abs_peak_nm','torque_squared_time_nm2_s'))
    tmp = out.with_suffix(out.suffix + '.tmp')
    tmp.write_text(json.dumps(result, default=encode, allow_nan=False, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(out)


if __name__ == '__main__':
    main()
