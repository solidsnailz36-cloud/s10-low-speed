"""Run paired official cases and the O/S/M/K, ramp and sweep stress tests."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
import onnxruntime as ort

from teacher import SIDE

ORDER = np.array([4*i+j for i in range(4) for j in range(3)] + [3,7,11,15])
BACK = ORDER.argsort()
SCALE = np.tile([.125,.25,.25,5.],4)
CONDS = ('Default','HardFloor','RealStrict')
MAG = ((.05,.075),(.05,.025),(.05,.03))
AXES = ('X','Y','Yaw')
DIRECTIONS = {'X':[1,0,0], 'Y':[0,1,0], '-Y':[0,-1,0], 'Yaw':[0,0,1], 'XY':[1,1,0]}
SPEEDS = (.15,.22,.26,.28,.30,.32,.36)
TIMES = np.arange(1100)/50
PROFILE = np.interp(TIMES,[0,1.98,2,6,10,13,17,19.98,20,22],[0,0,.05,.05,.40,.40,.05,.05,0,0])
MIX = np.array([[.05,.05,0],[.05,-.05,0],[.05,0,.05],[0,.05,.05]])
TESTS = ((0,.05),(1,.05),(1,-.05),(2,.05))
KICKS = np.array([[0,-.15,0],[.15,0,0],[-.15,0,0],[0,0,.25],[0,0,-.25]])
O, S = 'official_zero_20s', 'standard'


def load_suite(directory):
    sys.path.insert(0, str(directory.resolve()))
    import run_eval as sdk
    library = directory / 'runner.so'
    dependencies = (directory / 'runner.cpp', directory / 'run_eval.py', sdk.SDK / 'run_policy/s10_policy_runner.hpp')
    if not library.exists() or any(p.stat().st_mtime > library.stat().st_mtime for p in dependencies):
        raise RuntimeError('Supply the evaluation suite with a current runner.so')
    return sdk


def make_model(sdk, xml, cond):
    """D = default, R = delayed hard floor, Z = R with centered COM."""
    m = mj.MjModel.from_xml_path(str(xml))
    m.opt.timestep = .001
    if cond == 2:
        m.body('base_link').ipos[1] = 0.
        mj.mj_setConst(m, mj.MjData(m))
    if cond:
        m.geom('floor').condim[0] = 6
        m.geom('floor').friction[:] = [1.8,.05,.01]
    joints = m.actuator_trnid[:,0]
    assert [m.joint(int(j)).name for j in joints] == sdk.JOINTS
    assert np.array_equal(m.jnt_qposadr[joints],np.arange(7,23))
    assert np.array_equal(m.jnt_dofadr[joints],np.arange(6,22))
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    gids = [next(g for g in np.flatnonzero(m.geom_bodyid == m.body(leg+'_wheel').id)
                 if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER) for leg in sdk.LEGS]
    assert np.allclose(m.geom_size[gids,:2],[.081,.0185])
    return m, gids


def duration(mask):
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return (np.flatnonzero(edges<0)-np.flatnonzero(edges>0)).max(initial=0)/1000.


def key(c,axis,t):
    return f'{c}_{AXES[axis]}_{t:+.3f}'


def grid(axes=(0,1,2),conds=(0,1,2)):
    for axis in axes:
        for c in conds:
            for mag in MAG[axis]:
                for sign in (1,-1):
                    yield c,axis,mag*sign


def simulate(cond, axis, target, start, kick=None, cmd=None):
    """Record a 20 s trial at 1 kHz, with either a settled or a cold start."""
    m,gids = models[cond]
    d = mj.MjData(m)
    d.qpos[:3] = [0,0,.42]
    q = d.qpos[7:]
    dq = d.qvel[6:]
    q[:] = sdk.NOMINAL
    mj.mj_forward(m,d)
    LIB.reset_runner()
    if cmd is None:
        cmd = np.eye(3)[axis] * target
    warm = 200 if start=='official_zero_20s' else 0
    prev = np.zeros(16)
    buffer = np.empty((5,16),np.float32)
    tau = np.empty((20000,16))
    pose = np.empty((20001,7))
    clear = np.empty((20000,4,2))
    actions = np.zeros((1000,16))
    qlog = np.zeros_like(actions)
    vel = np.zeros((20000,2))
    settings = None
    loads = np.zeros((1000,4))
    force = np.zeros(6)
    gidx = {g:i for i,g in enumerate(gids)}
    gid = slice(gids[0],gids[-1]+1,gids[1]-gids[0]) if np.all(np.diff(gids)==gids[1]-gids[0]) else gids
    for k in range(-warm,1000):
        if kick is not None and k==400:
            yaw = sdk.rpy(d.qpos[3:7])[2]
            c,s = np.cos(yaw),np.sin(yaw)
            d.qvel[0] += kick[0]*c-kick[1]*s
            d.qvel[1] += kick[1]*c+kick[0]*s
            d.qvel[5] += kick[2]
        mj.mj_step1(m,d)
        cm = cmd if k >= 0 else np.zeros(3)
        inputs = (q, dq, d.sensordata[7:10], sdk.rpy(d.sensordata[:4]), cm/sdk.SCALE)
        error = LIB.run_policy(*(np.asarray(x, np.float32) for x in inputs), buffer.ravel())
        if error:
            raise RuntimeError(error.decode())
        pos, velgoal, kp, kd, raw = buffer
        current = pos + velgoal
        actions[k] = raw
        qlog[k] = q
        applied = prev if cond else current
        prev = current
        pos_term = applied*kp
        pos_term[3::4] = kd[3::4]*applied[3::4]
        for t in range(k*20,k*20+20):
            if t%20: mj.mj_step1(m,d)
            pose[t] = d.qpos[:7]
            clear[t,:,0] = d.geom_xpos[gid,2]
            clear[t,:,1] = d.geom_xmat[gid,8]
            d.ctrl[:] = pos_term-kp*q-kd*dq
            mj.mj_step2(m,d)
            vel[t] = d.qvel[:2]
            tau[t] = d.actuator_force
        loads[k] = 0
        for j,p in enumerate(d.contact):
            wi = gidx.get(p.geom1,gidx.get(p.geom2))
            if wi is not None:
                mj.mj_contactForce(m,d,j,force)
                loads[k,wi] += force[0]
        if k>=200 and settings is None and d.ncon:
            point = d.contact[0]
            settings = [int(point.dim),*point.friction]
    pose[-1] = d.qpos[:7]
    w,x,y,z = pose[:,3:7].T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y)))
    roll = np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch = np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    tilt = np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    side = np.minimum(abs(clear[:,:,1]),1.)
    height = 1000*clear[:,:,0]-81*np.sqrt(1-side*side)-18.5*side
    up = height>5.
    c,s = np.cos(yaw[:-1]),np.sin(yaw[:-1])
    v = np.stack([vel[:,0]*c+vel[:,1]*s,vel[:,1]*c-vel[:,0]*s,np.diff(yaw)*1000],1)
    def window(a,b):
        i,j = a*1000,b*1000
        sl = slice(i,j)
        k = slice(i//20,j//20)
        rms = np.sqrt(np.mean(tau[sl]**2,axis=0))
        xy = (pose[j,:2]-pose[i,:2])/(b-a)
        rises = (up[sl]&~up[i-1:j-1]).sum(0)
        f = up[sl].astype(float)
        res = dict(seconds=[a,b],v=v[sl].mean(0),v_initial=[xy@[c[i],s[i]],xy@[-s[i],c[i]],(yaw[j]-yaw[i])/(b-a)],
                   yaw_deg=np.degrees(yaw[j]-yaw[i]),tilt_max=tilt[sl].max(),rp_std_deg=np.degrees([roll[sl].std(),pitch[sl].std()]),
                   up_pct=f.mean(0)*100,rises=rises,freq=rises/(b-a),max_air_s=[duration(col) for col in up[sl].T],
                   peak_mm=height[sl].max(0),pair_overlap_pct=100*np.array([f[:,0]@f[:,3]+f[:,1]@f[:,2], f[:,0]@f[:,2]+f[:,1]@f[:,3], f[:,0]@f[:,1]+f[:,2]@f[:,3]])/(j-i),
                   rms=rms,top4={NAMES[n]:rms[n] for n in np.argsort(-rms)[:4]},peak_tau=np.abs(tau[sl]).max(),heat=np.sum(rms**2)*(b-a),
                   balance_rpz=[np.degrees(roll[sl].mean()),np.degrees(pitch[sl].mean()),pose[sl,2].mean()],
                   joint_mean=qlog[k].mean(0)[ORDER[:12]],wheel_goal_mean=actions[k,12:].mean(0)*5,
                   stall_min_signed_1s=(v[sl,axis].reshape(-1,1000).mean(1)*np.sign(target)).min())
        stance = loads[k]>5
        res['load_N_50hz'] = loads[k].mean(0)
        res['hipx_rad_liftoff_touchdown'] = [[float(col[ev].mean()) if ev.any() else None
                    for ev in (np.diff(mask.astype(int))<0,np.diff(mask.astype(int))>0)]
                    for mask,col in zip(stance.T,qlog[k][:-1,::4].T)]
        return res
    windows = [window(4,10),window(10,18)]
    a,b = [win['v'][axis]*np.sign(target) for win in windows]
    rec = dict(cond=CONDS[cond],axis=AXES[axis],target=target,start=start,kick=kick,windows=windows,contact=settings,
               decay=1-b/a if a>1e-6 else None,fall=duration(tilt[:-1]>60)>=.25,tilt_max_all=tilt.max(),
               yaw_4_18_deg=np.degrees(yaw[18000]-yaw[4000]),max_air_4_18_s=max(duration(col) for col in up[4000:18000].T),
               v_last2=v[18000:].mean(0),early_v=v[:2000].mean(0))
    if kick is not None:
        rec['recovery'] = [window(8,10),window(10,16)]
        rec['v_sec_8_16'] = v[8000:16000].reshape(8,1000,3).mean(1)
    return rec, actions


def check(r):
    t=r['target']
    axis=AXES.index(r['axis'])
    issues=[]
    if r['fall']:issues.append('fall')
    if r['decay'] is None or r['decay']>=(.15 if axis==0 else .2):issues.append('decay')
    if axis==1:
        if abs(r['yaw_4_18_deg'])>=18:issues.append('heading')
        if r['max_air_4_18_s']>=.5:issues.append('air')
    for w in r['windows']:
        x,y,z=w['v']
        if w['heat_ratio']>=(1 if axis==0 else 1.5):issues.append('heat')
        if axis==0:
            if abs(x/t-1)>=.2 or max(abs(y),abs(z))>=.01:issues.append('velocity')
        if axis==1:
            lo,hi,cross=(.030,.070,.018) if abs(t)==.05 else (.018,.035,.015)
            if not lo<=y*np.sign(t)<=hi:issues.append('vy')
            if abs(x)>=.015:issues.append('vx')
            if abs(z)>=cross:issues.append('wz')
            if abs(w['yaw_deg'])>=18:issues.append('heading')
        if axis and min(w['rises'])<3:issues.append('cycles')
        if axis==2:
            if max(abs(x),abs(y))>.015:issues.append('drift')
            if z*t<=0 or w['stall_min_signed_1s']<=0:issues.append('stall')
    return sorted(set(issues))


def trial(c, a, t, start, kick=None):
    sdk.Policy(factory)
    baseline, _ = simulate(c, a, t, start)
    sdk.Policy(candidate)
    r, actions = simulate(c, a, t, start, kick)
    r['cond'] = 'DRZ'[c]
    for w, ref in zip(r['windows'], baseline['windows']):
        w['factory_heat'] = ref['heat']
        w['heat_ratio'] = w['heat'] / ref['heat']
    r['issues'] = check(r)
    if a == 2 and start == O:
        limit = .12 if abs(t) == .05 else .15
        if max(abs(w['v'][2]/t-1) for w in r['windows']) >= limit:
            r['issues'].append('yaw_err')
    if a == 2 and start == S and r['early_v'][2]*np.sign(t) <= 0:
        r['issues'].append('onset')
    if start == O and a == 1 and max(abs(w['v'][2]) for w in r['windows']) >= .010:
        r['issues'].append('drift')
    if start == O and a == 0 and any(max(w['up_pct'])>0 or w['heat_ratio']>=.50 for w in r['windows']):
        r['issues'].append('roll')
    sine = actions[:,2:12:3]@SIDE/16
    r['cycles'] = int(np.count_nonzero((sine[1:]>.03)&(sine[:-1]<=.03)))
    r['stop'] = bool(r['fall'] or r['v_last2'][a]*np.sign(t)<=.25*abs(t) or a!=0 and r['cycles']<45)
    return r


def mixed(c, i):
    cmd = MIX[i]
    a = int(np.flatnonzero(cmd)[0])
    sdk.Policy(factory)
    ref, _ = simulate(c, a, cmd[a], O, cmd=cmd)
    sdk.Policy(candidate)
    r, _ = simulate(c, a, cmd[a], O, cmd=cmd)
    r.update(cmd=cmd,cond='DRZ'[c])
    issues = []
    if r['fall']: issues.append('fall')
    for w,b in zip(r['windows'],ref['windows']):
        w['heat_ratio'] = w['heat']/b['heat']
        w['relative'] = w['v'][cmd!=0]/cmd[cmd!=0]-1
        if np.max(abs(w['relative']))>=.25: issues.append('err')
        if min(w['rises'])<3: issues.append('steps')
        if w['heat_ratio']>=1.3: issues.append('heat')
    r['issues'] = sorted(set(issues))
    return r


def stress(groups):
    rows = {g: {} for g in groups}
    for c, a, t in grid():
        if 'O' in groups or ('K' in groups and (a, t) in TESTS):
            base = trial(c, a, t, O)
            if 'O' in groups:
                rows['O'][key(c, a, t)] = base
        if 'S' in groups and abs(t) == .05:
            rows['S'][key(c, a, t)] = trial(c, a, t, S)
        if 'K' in groups and (a, t) in TESTS:
            for i, impulse in enumerate(KICKS):
                kick = impulse.copy()
                if t < 0:
                    kick[1] *= -1
                r = trial(c, a, t, O, kick)
                late = r['recovery'][1]
                diff = late['v'] - base['windows'][1]['v']
                r['diff'] = diff
                r['recovered'] = bool(max(abs(diff)) < .01 and late['v'][a]*t > 0 and not r['stop'])
                r['sustained_lift'] = bool(min(late['rises']) >= 3 and max(late['max_air_s']) < .5)
                rows['K'][key(c, a, t) + '_' + str(i)] = r
    if 'M' in groups:
        for c in range(3):
            for i in range(len(MIX)):
                rows['M'][f'{c}_{i}'] = mixed(c, i)
    rows['summary'] = {g: sum(r['recovered'] if g == 'K' else not r['issues'] for r in values.values())
                       for g, values in rows.items()}
    return rows


def rollout(c, commands):
    m,gids = models[c]
    d = mj.MjData(m)
    d.qpos[:3] = [0,0,.42]
    q,dq = d.qpos[7:],d.qvel[6:]
    q[:] = sdk.NOMINAL
    mj.mj_forward(m,d)
    LIB.reset_runner()
    prev = np.zeros(16)
    buffer = np.empty((5,16),np.float32)
    n = len(commands)*20
    tau = np.empty((n,16))
    pose = np.empty((n+1,7))
    actions = np.empty((len(commands),16),np.float32)
    clear = np.empty((n,4,2))
    gid = slice(gids[0],gids[-1]+1,gids[1]-gids[0]) if np.all(np.diff(gids)==gids[1]-gids[0]) else gids
    for k, cmd in enumerate(commands):
        mj.mj_step1(m,d)
        inputs = q, dq, d.sensordata[7:10], sdk.rpy(d.sensordata[:4]), cmd/sdk.SCALE
        err = LIB.run_policy(*(np.asarray(x,np.float32) for x in inputs),buffer.ravel())
        if err:
            raise RuntimeError(err.decode())
        pos, velgoal, kp, kd, raw = buffer
        current = pos + velgoal
        actions[k] = raw
        applied = prev if c else current
        prev = current
        goal = applied*kp
        goal[3::4] = kd[3::4]*applied[3::4]
        for j in range(20):
            if j: mj.mj_step1(m,d)
            i = k*20+j
            pose[i] = d.qpos[:7]
            clear[i,:,0] = d.geom_xpos[gid,2]
            clear[i,:,1] = d.geom_xmat[gid,8]
            d.ctrl[:] = goal-kp*q-kd*dq
            mj.mj_step2(m,d)
            tau[i] = d.actuator_force
    pose[-1] = d.qpos[:7]
    w,x,y,z = pose[:,3:7].T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    tilt = np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))[:-1]
    rp = np.degrees(np.stack([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-z*x),-1,1))],1))[:-1]
    co,si = np.cos(yaw[:-1]),np.sin(yaw[:-1])
    dx,dy = np.diff(pose[:,:2],axis=0).T
    v = 1000*np.stack([co*dx+si*dy,co*dy-si*dx,np.diff(yaw)],1)
    side = np.minimum(abs(clear[:,:,1]),1.)
    height = 1000*clear[:,:,0]-81*np.sqrt(1-side*side)-18.5*side
    up = height>5.
    def stats(a,b):
        i,j = int(1000*a),int(1000*b)
        rms = np.sqrt(np.mean(tau[i:j]**2,0))
        osc = rp[i:j].reshape(-1,500,2).std(1).max()
        lift = up[i:j]
        return dict(seconds=[a,b],v=v[i:j].mean(0),tilt=tilt[i:j].max(),max_rms=rms.max(),heat=np.sum(rms**2)*(b-a),
                    joint=NAMES[np.argmax(rms)],peak=np.abs(tau[i:j]).max(),rp_std=osc,oscillation=bool(osc>4.),
                    fall=bool(duration(tilt[i:j]>60)>=.25),up_pct=lift.mean(0)*100,rises=(lift[1:]&~lift[:-1]).sum(0),
                    action_rate_rms=np.sqrt(np.mean(np.diff(actions[i//20:j//20],axis=0)**2)))
    return stats


def point(c,a,t,warm=0):
    cmd = np.zeros(((10+warm)*50,3))
    cmd[warm*50:,a] = t
    stats = rollout(c,cmd )
    r = stats(warm,10+warm)
    w = stats(4+warm,10+warm)
    r.update(command=cmd[-1],steady=w,per_second=[stats(i,i+1)['v'][a] for i in range(warm,warm+10)])
    return r


def sweep(speeds):
    out = {}
    for c in range(3):
        for a in range(3):
            group = [point(c,a,t ) for t in speeds]
            out.update({key(c,a,t):r for t,r in zip(speeds,group)})
            print('DRZ'[c],AXES[a],np.round([r['steady']['v'][a] for r in group],4),
                  'other',np.round([r['steady']['v'][2 if a!=2 else 0] for r in group],3),
                  'rms',np.round([r['steady']['max_rms'] for r in group],2),flush=True)
    return out


def ramp():
    out = {}
    for c in range(3):
        for label,direction in DIRECTIONS.items():
            name = 'DRZ'[c]+'_'+label
            stats = rollout(c,PROFILE[:,None]*direction )
            r = stats(0,22)
            r.update(low=stats(4,6),up=stats(6,10),high=stats(10,13),down=stats(13,17),back=stats(18,20),brake=stats(21,22))
            r['trace'] = [dict(command=PROFILE[i*25],**stats(i*.5,i*.5+.5)) for i in range(44)]
            mask = np.array(direction)!=0
            signed = r['back']['v'][mask]*np.asarray(direction)[mask]
            r['recovery'] = bool(np.all((signed>.025)&(signed<.075)))
            r['stop'] = bool(np.max(abs(r['brake']['v']))<.02)
            r['passed'] = not (r['fall'] or r['oscillation'] or max(r['up']['tilt'],r['down']['tilt'])>=15) and r['stop'] and r['recovery']
            out[name] = r
            print(name,r['passed'],round(r['tilt'],2),round(r['rp_std'],2),r['back']['v'].round(5),r['brake']['v'].round(5),flush=True)
    return out


def transitions(rows,speeds):
    checks = {}
    for c in range(3):
        for a in range(3):
            series = [rows[key(c,a,t)] for t in speeds]
            main = [r['steady']['v'][a] for r in series]
            stable = all(not (r['fall'] or r['oscillation'] or r['tilt']>=15) for r in series)
            if a==1: stable &= max(abs(r['steady']['v'][2]) for r in series)<.08
            if a==2: stable &= max(r['steady']['max_rms'] for r in series)<10
            checks['DRZ'[c]+'_'+AXES[a]] = bool(stable and min(main)>0 and min(np.diff(main))>=0)
    return checks


class Runner:
    """Capture inputs and all targets without changing the SDK implementation."""
    def __init__(self, path):
        self.policy = sdk.Policy(path)
        self.lib = self.policy.lib
        self.buffer = self.policy.buffer
        self.inputs = []
        self.actions = []

    def set_hipx_default(self, offset):
        self.policy.set_hipx_default(offset)

    def step(self,data,qadr,vadr,steer):
        inputs=(data.qpos[qadr],data.qvel[vadr],data.sensordata[7:10],sdk.rpy(data.sensordata[:4]),steer)
        self.inputs.append([np.array(x,np.float32) for x in inputs])
        result=self.policy.step(data,qadr,vadr,steer)
        self.actions.append(result.copy())
        return result


def benchmark(path,samples):
    runner=Runner(path)
    signature=ctypes.CFUNCTYPE(ctypes.c_char_p,*([ctypes.c_void_p]*6))
    call=signature(('run_policy',runner.lib))
    args=[[x.ctypes.data for x in row]+[runner.buffer.ctypes.data] for row in samples]
    runner.lib.reset_runner()
    times=[]
    for i,row in enumerate(args):
        start=time.perf_counter_ns()
        err=call(*row)
        elapsed=time.perf_counter_ns()-start
        if err:raise RuntimeError(err.decode())
        if i>=200:times.append(elapsed/1e3)
    assert times
    return dict(warmup=200,n=len(times),mean_us=np.mean(times),p95_us=np.percentile(times,95),p99_us=np.percentile(times,99))


def run(path,m,case,cmd,delay,markers,protected):
    runner=Runner(path)
    step=mj.mj_step2
    trace=[]
    clearance=[]
    if markers is not None:
        gids=[next(g for g in np.flatnonzero(m.geom_bodyid==m.body(leg+'_wheel').id) if m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER) for leg in sdk.LEGS]
    def record(model,data):
        step(model,data)
        trace.append(np.concatenate((data.qpos,data.qvel,data.ctrl,data.actuator_force)))
        if markers is not None and len(trace)>4000:
            side=np.minimum(abs(data.geom_xmat[gids,8]),1.)
            height=1000*data.geom_xpos[gids,2]-81*np.sqrt(1-side**2)-18.5*side
            clearance.append(height>5.)
    if protected:mj.mj_step2=record
    try:
        r=sdk.run_case(runner,m,case,np.array(cmd),delay,markers)
    finally:
        mj.mj_step2=step
    if clearance:r['above_world_5mm_pct']=np.mean(clearance,axis=0)*100
    torques=r['torque_rms_nm']
    r['top4']={NAMES[i]:torques[i] for i in np.argsort(-torques)[:4]}
    return r,np.array(trace),np.array(runner.actions),runner.inputs


def cases():
    standard=models[0][0]
    axes=list(zip(('x','y','yaw'),.05*np.eye(3)))
    yield 'A/zero',standard,[0,0,0],False,None
    for name,cmd in axes:yield 'A/physical_'+name,standard,cmd,False,None
    yield 'A/physical_neg_y',standard,[0,-.05,0],False,None
    for name,cmd in axes:yield 'A/steer_'+name,standard,sdk.SCALE*cmd,False,None
    zero=mj.MjModel.from_xml_path(str(sdk.MJCF/'S10.xml'))
    zero.opt.timestep=.001
    zero.body('base_link').ipos[1]=0.
    mj.mj_setConst(zero,mj.MjData(zero))
    for env,m,delay in [('ZeroCOM',zero,False),('HardFloor',models[1][0],True),('RealStrict',models[2][0],True)]:
        for name,cmd in axes:yield 'B/'+env+'_'+name,m,cmd,delay,None
    for name,cmd in [('x',[.8,0,0]),('y',[0,.4,0]),('yaw',[0,0,.6]),('combined',[.6,.2,.3])]:
        yield 'C/'+name,standard,cmd,False,None
    track=mj.MjModel.from_xml_path(str(sdk.MJCF/'S10_track.xml'))
    track.opt.timestep=.001
    markers=np.asarray(sdk.track_inventory(track)['marker_xyz_m'])
    for speed in (.6,.8):yield 'D/vx_'+str(speed),track,[speed,0.,0.],False,markers
    yield 'extra/HardFloor_neg_y',models[1][0],[0,-.05,0],True,None
    for name,cmd in axes+[('neg_y',[0,-.05,0])]:
        yield 'extra/RealStrict_ZeroCOM_'+name,models[2][0],cmd,True,None


def normalized(row):
    return json.dumps({k:v for k,v in row.items() if k!='wall_s'},default=sdk.encode,sort_keys=True,allow_nan=False)


def parity(session,inputs,actual):
    previous = np.zeros(16,np.float32)
    nominal = sdk.NOMINAL.astype(np.float32)
    o = np.zeros(57,np.float32)
    peak = 0.
    for (q,dq,gyro,rpy,steer),buffer in zip(inputs,actual):
        roll,pitch,_ = rpy
        o[:3] = gyro*.25
        o[3:6] = [np.sin(pitch),-np.sin(roll)*np.cos(pitch),-np.cos(roll)*np.cos(pitch)]
        o[6:9] = steer*sdk.SCALE
        o[9:21] = (q-nominal)[ORDER[:12]]
        o[25:41] = dq[ORDER]*.05
        o[41:] = previous
        prediction = session.run(['actions'],{'obs':o[None]})[0][0]
        previous = buffer[4]
        peak = max(peak,float(abs(prediction-previous).max()))
    return peak


def official(single=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(candidate), opts, providers=['CPUExecutionProvider'])
    out, samples = {}, []
    for case, m, cmd, delay, markers in cases():
        if single and case != single:
            continue
        protected = case=='A/zero' or case.startswith(('C/','D/'))
        args = m,case.split('/')[1],cmd,delay,markers,protected
        base,physics,actions,_ = run(factory,*args)
        student,frames,raw,inputs = run(candidate,*args)
        samples.extend(inputs)
        ratio = sum(student['torque_squared_time_nm2_s'])/sum(base['torque_squared_time_nm2_s'])
        r = dict(factory=base,student=student,heat_ratio=ratio,parity=parity(session,inputs,raw))
        if protected:
            r.update(physics_frames=len(frames),physics_max_abs=abs(frames-physics).max(),
                     policy_frames=len(raw),policy_max_abs=abs(raw-actions).max(),
                     equal_except_wall_s=normalized(student)==normalized(base))
        print(case,np.round(student['initial_body_mean_vx_vy_wz'],4),round(ratio,4),r.get('equal_except_wall_s'),flush=True)
        out[case] = r
        if single:
            break
    if not out:
        raise ValueError(f'Unknown case {single}')
    speed = benchmark(candidate, samples)
    speed['py_cpp_max_abs'] = max(r['parity'] for r in out.values())
    return out, speed


def configure(directory, path):
    global sdk, LIB, models, factory, candidate, NAMES
    sdk = load_suite(directory)
    NAMES = [name.replace('_joint', '') for name in sdk.JOINTS]
    candidate = path
    factory = sdk.SDK / 'policy/policy.onnx'
    LIB = sdk.Policy(candidate).lib
    models = [make_model(sdk, sdk.MJCF / 'S10.xml', c) for c in range(3)]


def score(directory, path):
    """Original selection screen: O, M, ramps, four sweep levels and official yaw."""
    configure(directory, path)
    rows = stress(['O', 'M'])
    ramps = ramp()
    speeds = (.15, .26, .32, .36)
    checks = transitions(sweep(speeds), speeds)
    yaw = {}
    for name, m, cmd, delay, _ in cases():
        if name.startswith('C/'):
            break
        if name.endswith('_yaw'):
            row = sdk.run_case(sdk.Policy(path), m, name.split('/')[1], np.asarray(cmd), delay)
            yaw[name] = row['initial_body_mean_vx_vy_wz']
    counts = dict(rows['summary'], ramp=sum(r['passed'] for r in ramps.values()), sweep=sum(checks.values()),
                  yaw=sum(.026 <= v[2] <= .040 if 'steer' in k else .045 <= v[2] <= .062 for k, v in yaw.items()))
    active = [r for g in ('O','M') for r in rows[g].values()]
    falls = sum(r['fall'] for r in active)
    x = [w for r in rows['O'].values() if r['axis']=='X' for w in r['windows']]
    air = max(max(w['up_pct']) for w in x)
    heat = max(w['heat_ratio'] for w in x)
    y_drift = max(abs(w['v'][2]) for r in rows['O'].values() if r['axis']=='Y' for w in r['windows'])
    err = [max(abs(w['v'][2]/r['target']-1) for r in rows['O'].values() if r['axis']=='Yaw' and abs(r['target'])==mag for w in r['windows']) for mag in (.05,.03)]
    mix = max(max(map(abs,w['relative'])) for r in rows['M'].values() for w in r['windows'])
    yaw_pass = sum(v[2]>=(.022 if 'steer' in key else .040) for key,v in yaw.items())
    misses = 36-counts['O'] + 12-counts['M'] + 15-counts['ramp'] + 5-yaw_pass + 9-counts['sweep']
    penalty = (50*falls+10*misses+(.3*(5-counts["yaw"]))+5*(air>0)+.1*air+max(0.,heat-.5)*8+max(0.,y_drift-.01)*50
               +sum(max(0.,a-b) for a,b in zip(err,(.12,.15)))*4+max(0.,mix-.25)*3)
    return dict(name=path.stem,counts=counts,penalty=penalty,falls=falls,x_air=air,x_heat=heat,y_drift=y_drift,yaw_errors=err,
                mixed_error=mix,official_yaw=yaw,official_yaw_pass=yaw_pass,transition=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-suite', required=True, type=Path)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--case', help='Single paired case such as A/physical_y')
    parser.add_argument('--group', choices=['all', 'official', 'O', 'S', 'M', 'K', 'ramp', 'sweep'], default='all')
    args = parser.parse_args()
    configure(args.eval_suite, args.policy)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def save(label, data):
        output = args.output_dir / (label + '.json')
        output.write_text(json.dumps(data, default=sdk.encode, allow_nan=False), encoding='utf-8')

    if args.case or args.group in ('all', 'official'):
        rows, speed = official(args.case)
        save('single' if args.case else 'final_official_23plus5', rows)
        save('latency', speed)
        if args.case:
            return
    groups = [g for g in 'OSMK' if args.group in ('all', g)]
    if groups:
        results = stress(groups)
        save('stress', results)
        print(results['summary'])
    if args.group in ('all', 'ramp'):
        save('ramp', ramp())
    if args.group in ('all', 'sweep'):
        scan = sweep(SPEEDS)
        save('sweep', scan)
        save('transitions', transitions(scan, SPEEDS))


if __name__ == '__main__':
    main()
