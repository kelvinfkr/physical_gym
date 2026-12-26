"""Offline command-law identification and simulated decisions, main Figure 2a,b."""
from pathlib import Path
from math import pi, sin, floor
import argparse, json
import numpy as np
from run import BASE, load, fit, advance, replay

names = ('linear','quadratic','phase')
def scaled(p,command,j):
    """Preserve the same Q2 heat at 50% input. The driver law is a hypothesis."""
    v=floor(command)/100
    a=list(p)
    if v not in (0.,.5,1.) and j==2:
        a[1]*=1-sin(2*pi*v)/(2*pi*v)
    if j==1:
        a[1]*=2*v
    return a

def states(times,commands,initial,p,j):
    sensors=initial+273.15
    ambient=float(sensors.mean())
    x=(ambient,ambient,*sensors.tolist())
    r=[x]
    for dt,q in zip(np.diff(times).tolist(),commands.tolist()):
        x=advance(x,q,ambient,scaled(p,q[1],j),dt)
        r.append(x)
    return np.array(r),ambient

def decisions(common,ambient,p):
    curves=[]
    for u in range(101):
        row=[u]
        for j in range(3):
            a=scaled(p,u,j)
            x=common
            for _ in range(60):
                x=advance(x,[5.,u],ambient,a,1.)
            row.append(x[3]-273.15)
        curves.append(row)
    curves=np.array(curves)
    table={}
    for r in range(36,41):
        ix=np.argmin(abs(curves[:,1:]-r),axis=0)
        table[str(r)]={'commands_pct':ix.tolist(),'spread_pp':int(np.ptp(ix)),
                       'terminal_C':curves[ix,np.arange(1,4)].tolist()}
    return curves,table

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    a=load('train')
    k=int(np.where(a[:,2]==80)[0][0])
    assert k==300 and set(a[:k,2])=={0.,50.} and set(a[k:,2])=={10.,80.}
    assert a[k-1,1]==5.
    # Sample k is read before the new command acts. Only prefix measurements enter the fit.
    p,active=fit(a[:k+1],True,[0,1])
    assert not any(active)
    xp,ambient=states(a[:k+1,0],a[:k,1:3],a[0,3:],p,0)
    curves,table=decisions(xp[-1],ambient,p)
    pred=[]
    for j in range(3):
        xs,_=states(a[:,0],a[:-1,1:3],a[0,3:],p,j)
        np.testing.assert_array_equal(xs[:k+1],xp)
        pred.append(xs[:,3]-273.15)
    pred=np.array(pred).T
    np.testing.assert_allclose(pred[:,0],replay(a,p,[0,1])[:,1],atol=1e-11,rtol=0)
    errors=pred-a[:,4:5]
    rmse=lambda e: np.sqrt(np.mean(e**2,axis=0)).tolist()
    info=dict(order=names,split_s=float(a[k,0]),calibration_intervals=k,
              continuation_intervals=len(a)-k-1,fit_parameters=p,common_state_C=(xp[-1]-273.15).tolist(),
              t2_prefix_rmse_C=rmse(errors[1:k+1]),t2_continuation_rmse_C=rmse(errors[k+1:]),
              simulated_60s_q1_pct=5,targets_C=table)
    np.savetxt(out/'power_laws.csv',np.c_[a[:,:3],a[:,4],pred],delimiter=',',fmt='%.12g',
               header='t_s,Q1_pct,Q2_pct,T2_C,linear_C,quadratic_C,phase_C',comments='')
    np.savetxt(out/'power_commands.csv',curves,delimiter=',',fmt='%.12g',
               header='Q2_pct,linear_C,quadratic_C,phase_C',comments='')
    (out/'power_laws.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=BASE/'run-output')
    run(parser.parse_args().directory)
