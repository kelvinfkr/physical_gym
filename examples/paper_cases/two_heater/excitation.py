"""Input excitation, model ambiguity and a hypothetical command (Supplementary Section 28.1).
Run after run.py. This file replays a measured record, then solves a separate
forward control calculation in simulation. It has no interface to hardware.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from run import BASE, load, mapping, replay, advance
from feedback import compile_step, c_source
import tempfile

GRID = np.arange(101)
FACTORS = (.8, .9, 1., 1.1, 1.2)
TARGETS = (26., 27., 28.)

def decision(prefix, q1, p, step=advance):
    """No temperatures after initialisation and no future controls are accepted."""
    time,u,v=prefix.T
    assert np.all(v==0)
    def response(initial):
        ta=float(np.mean(initial))+273.15
        state=(ta,ta,*(initial+273.15))
        for j,dt in enumerate(np.diff(time)):
            state=step(state,(u[j],v[j]),ta,p,float(dt))
        def terminal(q2):
            s=state
            for _ in range(20):
                s=step(s,(q1,float(q2)),ta,p,3.)
            return s[-1]-273.15
        return np.array([terminal(q) for q in GRID])
    return response

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=BASE/'run-output')
    parser.add_argument('--compile',action='store_true',help='cross-check every command via the C99 exporter')
    args=parser.parse_args()
    directory=args.directory
    model=json.loads((directory/'model.json').read_text())
    theta=model['locked_parameters']
    order=mapping(model['graph'])
    assert order==[0,1] and len(theta)==4
    a=load('hold')
    i=int(np.flatnonzero(a[:,2]>0)[0])
    assert i==50
    # Prefix denotes the intervals preceding activation, including the final timestamp.
    # Q1 uses the quantised setting at the switch. Q2 at the switch is not used.
    prefix=a[:i+1,:3].copy()
    prefix[-1,2]=0
    q1=float(np.floor(a[i,1]*2)/2)
    init=a[0,3:].copy()
    assert q1==41.
    curves=[];pred=[];params=[];sel=[];err=[];max_c_diff=0.
    for factor in FACTORS:
        p=theta.copy()
        p[1]*=factor
        assert 1.<=p[1]<=15.
        params.append(p[1])
        curve=decision(prefix,q1,p)(init)
        if args.compile:
            with tempfile.TemporaryDirectory() as tmp:
                src=Path(tmp)/'sweep.c'
                src.write_text(c_source(p))
                c_curve=decision(prefix,q1,p,compile_step(src,tmp))(init)
                max_c_diff=max(max_c_diff,float(np.max(np.abs(c_curve-curve))))
                assert max_c_diff<1e-8
        assert (np.diff(curve)>0).all()
        curves.append(curve)
        sel.append([int(GRID[np.argmin(abs(curve-t))]) for t in TARGETS])
        y=replay(a,p,order)
        pred.append(y)
        err.append(float(np.sqrt(np.mean((y[i+1:,1]-a[i+1:,4])**2))))
    pred=np.array(pred);curves=np.array(curves)
    assert np.all(pred[:,:i+1,:]==pred[2,:i+1,:])
    assert np.allclose(pred[2,:,:],np.loadtxt(directory/'hold.csv',skiprows=1,delimiter=',')[:,5:7])
    spread=np.ptp(pred[:,:,1],axis=0)
    peak=int(np.argmax(spread))
    assert [s[1] for s in sel]==[64,57,51,47,43]
    assert [round(v,2) for v in err[::2]]==[1.54,.60,2.14]
    assert np.isclose(spread[peak],5.12875344,atol=1e-4)
    label=','.join('T2_'+str(round(f*100))+'_C' for f in FACTORS)
    np.savetxt(directory/'gain_replay.csv',np.c_[a[:,0],a[:,2],a[:,4],pred[:,:,1].T],fmt='%.9f',delimiter=',',
               header='time_s,Q2_logged_pct,T2_measured_C,'+label,comments='')
    np.savetxt(directory/'gain_commands.csv',np.c_[GRID,curves.T],fmt='%.9f',delimiter=',',
               header='Q2_pct,'+label,comments='')
    summary=dict(source='hold',activation_s=float(a[i,0]),unexcited_intervals=i,
                 post_activation_readings=len(a)-1-i,factors=FACTORS,g2_mW_per_percent=params,
                 max_post_activation_spread_C=float(spread[peak]),peak_s=float(a[peak,0]),
                 post_activation_T2_RMSE_C=err,constant_Q1_percent=q1,horizon_s=60,targets_C=TARGETS,
                 chosen_Q2_pct_by_factor_then_target=sel,
                 definition='Conditional model sensitivity, not a confidence region or a measurement of control performance.')
    (directory/'gain_test.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
    if args.compile:print('C99/Python maximum discrepancy across 505 terminal forecasts (K)',max_c_diff)
if __name__=='__main__':main()
