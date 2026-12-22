"""训练用单帧物理教师。输入与 SDK obs 一致，不持有计时器或跨帧状态。"""
import math
import numpy as np

SIDE = np.array([1., -1., 1., -1.])
FORE = np.array([1., 1., -1., -1.])
DIAG = SIDE * FORE
TRIM = .022
DIRECT = (-.436, -.189, .056, .228, .489, .697, .759, .662)


def signals(o):
    return np.array([o[11:21:3]@SIDE/.62, o[27:37:3]@SIDE/.62*20/(2*np.pi*3.125),
                     o[43:53:3]@SIDE/2.52, o[43:53:3]@FORE*.25/4])


# Two possible lags: nominal and one PD target delayed by 20 ms.
D=np.array([-.436,-.16,.061,.23,.49,.7,.76,.663])
V=np.array([.55,.51,.265,.5,.61,.39,.036,-.29])
K=np.arange(16)
PULSE=np.sin((K-1)*np.pi/8)
Q=np.r_[D,-D]
DQ=np.r_[V,-V]

def phase(o,offset=0):
    """按膝位、膝速与上一动作匹配支撑相，允许目标滞后一拍。"""
    q,d,p,b=signals(o)
    start=(0 if o[7]+o[8]>0 else 8)
    if o[8]!=0:start=(start+offset)%16
    if b<.048:
        return start,True
    if abs(q)+abs(d)<.16 and abs(p)<.24:
        return (1+start)%16,False
    cost=(q-Q)**2+.09*(d-DQ)**2
    match=np.minimum(cost,np.roll(cost,1))+(p-PULSE)**2
    if abs(q)<.32 and abs(p)>.35 and q*p>=-.05 and abs(d)<.36:
        if abs(p)<.55:return (2 if p>0 else 10),False
        if q*p<.045:return (3 if p>0 else 11),False
    return int(match.argmin()),False


def smooth(x):
    z = min(max(x,0.),1.)
    return z*z*(3-2*z)


def gate(o):
    u = float(max(abs(o[6:9])))
    if u<=.005 or u>=.58 or abs(float(o[7]))>=.40: return 0.
    return smooth((u-.005)/.010)*smooth((.58-u)/.10)*smooth((.40-abs(float(o[7])))/.020)


def pack(hipx,knee,wheels):
    a = np.empty(16,np.float32)
    a[:12:3] = (hipx-SIDE*.05)*8
    a[1:12:3] = (FORE*.35-.5*knee)*4
    a[2:12:3] = (knee-FORE*.65)*4
    a[12:] = wheels/5
    return a


def rolling(o):
    """纯纵向采用轮速反馈与姿态补偿，避免额外抬腿。"""
    vx = float(o[6])
    wx,wy,wz = o[:3]*4.
    pitch,roll = o[3:5]
    shift = SIDE*(.045*roll-.002*wx)+FORE*(.045*pitch+.002*wy)
    v = -o[37:41].mean()*20*.081
    prev = -o[53:57].mean()*5*.081
    speed = min(max(prev+.30*(vx-v),vx-.083),vx+.083)
    return pack(SIDE*.065,FORE*(.50+shift),-(speed+SIDE*.075*wz)/.081)


def teacher_v36(o):
    """将当前 57 维观测映射为 12 个腿关节位置动作与 4 个轮速动作。"""
    return _teacher(o, refine=True)


def teacher_v35(o):
    """初训用较宽站姿，减速时从上次膝部动作估计剩余屈曲。"""
    return _teacher(o, refine=False)


def _teacher(o, refine):
    vx,vy,yaw = map(float,o[6:9])
    amount = smooth((math.hypot(vy,.6*yaw)-.004)/.011)
    if not amount: return rolling(o)
    k,reset = phase(o,7 if np.max(abs(o[41:]))<.01 else (14 if refine else 8))
    fast = smooth((abs(yaw)-.075)/.06)
    # 快速转向时髋、膝构成正交信号，补足单独膝位的方向歧义。
    if fast>.05 and not reset:
        sin_prev = float(o[43:53:3]@SIDE)/2.52
        cos_prev = float((o[42:53:3]+.5*o[43:53:3])@DIAG)/(.16*fast)
        if math.hypot(sin_prev,cos_prev)>.7:
            k = (round(math.atan2(sin_prev,cos_prev)*8/math.pi)+1)%16
    q = float(o[11:21:3] @ SIDE / .62)*(1 if k<8 else -1)
    direct = DIRECT[k%8]
    delayed = DIRECT[k%8-1] if k%8 else -DIRECT[7]
    lag = float(abs(q-delayed)<abs(q-direct))
    wx,wy,wz = (min(max(4.*float(z),-2.),2.) for z in o[:3])
    pitch,roll = (min(max(float(z),-.08),.08) for z in o[3:5])
    theta = k*math.pi/8
    load = min(1.,abs(roll)*55.)
    pos = smooth(vy/.022)
    neg = smooth(-vy/.022)
    comp = (3.19+.33*pos-1.21*neg)*(1-lag)+(4.36+.28*pos)*lag
    ff = .060+.010*neg*(1-lag)
    gain = .825+.06*load+.16*neg*(1-lag)*smooth((-vy-.025)/.025)
    speed = max(abs(vx),abs(vy),abs(yaw))
    narrow = 1. - smooth((speed - .12) / .03)
    if refine:
        bend = .75 - .021*narrow*neg*(1.-lag) + .075*smooth((speed-.18)/.12)
        comp += narrow*(.7 + .47*pos - .23*neg + lag*(1.52 - .63*pos - .5*neg - .43))
        ff += narrow*(-.010 + .009*lag - .003*neg*(1.-lag))
        stride = 1. + (-.04*lag + .001*neg*(1.-lag))*narrow
        spread = .12 + (.073-.12-.005*pos*(1.-lag) + (.012+.007*neg)*(1.-lag)*math.cos(2*theta))*narrow
        lead = (.076 + .045*neg)*(1.-lag)*narrow
    else:
        previous_bend = .65 + float(o[43:53:3] @ FORE)/16
        flex = .075*smooth((speed-.18)/.12)
        bend = .75 + min(.075, max(flex, previous_bend-.75-.00016))
        brake = smooth((bend-.754)/.025)*smooth((.19-speed)/.10)
        stride = 1. + brake*(.34-.28*neg)
        spread = .12 - .048*brake
        lead = 0.
    stride *= 1.-.036*smooth(abs(yaw)/.04)
    stride *= 1.-.255*smooth((abs(vy)-.095)/.30)
    sweep = DIAG*math.cos(theta+.54)*(stride*gain*vy+.90*(FORE*yaw*.2277+comp*roll))/4.25
    hipx = SIDE*spread + sweep - FORE*ff*math.sin(theta+.015+lead)
    feedback = SIDE*(-.63*roll+.042*wx)+FORE*(-.63*pitch+.048*wy)
    lift = .155+.005*(1-lag)+.040*SIDE*roll
    if refine:
        lift -= narrow*(.008+.002*neg)*(1-lag)
    knee = FORE*(bend+lift*DIAG*math.sin(theta)+feedback)
    err = yaw-wz

    rate = .10*err/(1+.08*err*err)
    turn = (.213+.636*lag)-.016*max(-1.,min(1.,yaw/.03))*(1.-lag)
    turn -= (.043+.045*pos)*smooth(yaw/.025)*(1.-lag)*(1.-fast)
    turn -= TRIM*smooth(yaw/.025)*smooth((.049-yaw)/.018)*(1.-lag)
    friction = .004*math.tanh(yaw/.025)*smooth((.12-abs(wz))/.12)
    # 差速前馈叠加角速误差和静摩擦补偿。滞后、侧倾和指令方向改变转向增益。
    if refine:
        turn += narrow*((-.05 - (.133+.095*smooth((.05-yaw)/.02))*max(0.,min(yaw/.03,1.))*load
                         + .065*smooth(-yaw/.02)*smooth((.05+yaw)/.02)*load)*lag + .044*(1.-lag))
        if reset:
            friction *= .80+.20*load
        small = smooth((.05-abs(yaw))/.02)
        turn += narrow*((1.-lag)*(-.06+.018*math.tanh(yaw/.02)+small*.083)
                        + lag*(-.165+.105*small+small*smooth(yaw/.03)*(.037-.073*load)
                               + .092*smooth(-yaw/.04)*load-.072*smooth(yaw/.04)*load) - .082*pos)
    steer = turn*yaw + rate + friction
    if refine:
        steer -= .005*narrow*lag*neg*load
        steer -= (.052+.082*pos*(1.-smooth(abs(yaw)/.04)))*narrow*lag*vy*(1-load)
    roll_load = smooth(abs(roll)*65.)
    wheel = -float(o[37:41].mean())*1.62
    trim = lag*roll_load*.175*yaw + .02*(vx-wheel) - .025*pitch
    if refine:
        trim += narrow*lag*(.003-.0018*load*smooth(yaw/.04)+.003*smooth(vx/.04)*smooth(abs(yaw)/.04)*(1-load))
        steer += .32*yaw*(1.-lag)*(1.-smooth(abs(roll)*145.))**2*narrow*smooth(yaw/.03)
    trim += fast*(.010+.018*lag)*math.tanh(yaw/.05)
    wheels = (SIDE*steer-1.06*vx-trim)/.081
    act = pack(hipx,knee,wheels)
    act[1:12:3] += .04*fast*DIAG*math.cos(theta)
    if amount==1.: return act
    base = rolling(o)
    return base+amount*(act-base)
