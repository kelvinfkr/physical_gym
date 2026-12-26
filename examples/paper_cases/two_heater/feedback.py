"""Offline thermal disturbance test and C99 export from a selected model.
Run 'python3 run.py' first, then 'python3 feedback.py --compile'.
No hardware interfaces. No information is extracted from video frames.
"""
import argparse, ctypes as C, json, math, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np
from scipy.optimize import root
from run import BASE, advance, dynamics, load

def c_source(p):
    """Specialise a fixed RK4 template to the selected edge set and fitted coefficients."""
    g1,g2,tau=map(float,p[:3])
    assert len(p) in (3,4) and all(math.isfinite(z) and z>0 for z in p)
    link='transfer(x[1],x[0],'+format(p[3],'.17g')+',0.0002)' if len(p)==4 else '0.0'
    return f"""/* Auto-exported four-state model. Kelvin, percent, seconds. */
#include <math.h>
static double transfer(double a, double b, double k, double area){{
    return area*(a-b)*(k+0.9*5.670374419e-8*(a+b)*(a*a+b*b));
}}
static void rhs(const double *x, double u, double v, double ta, double *out){{
    const double j={link};
    out[0]=(0.001*{g1:.17g}*u+transfer(ta,x[0],4.5,0.001)+j)*0.5;
    out[1]=(0.001*{g2:.17g}*v+transfer(ta,x[1],4.5,0.001)-j)*0.5;
    out[2]=(x[0]-x[2])/{tau:.17g};
    out[3]=(x[1]-x[3])/{tau:.17g};
}}
void step(double *x, double u, double v, double ta, double dt){{
    double a[4], b[4], c[4], d[4], z[4];
    u=floor(2*u)/2; v=floor(v);
    rhs(x,u,v,ta,a);
    for(int i=0;i<4;i++) z[i]=x[i]+0.5*dt*a[i];
    rhs(z,u,v,ta,b);
    for(int i=0;i<4;i++) z[i]=x[i]+0.5*dt*b[i];
    rhs(z,u,v,ta,c);
    for(int i=0;i<4;i++) z[i]=x[i]+dt*c[i];
    rhs(z,u,v,ta,d);
    for(int i=0;i<4;i++) x[i]+=dt*(a[i]+2*b[i]+2*c[i]+d[i])/6;
}}
"""

def compile_step(source,folder):
    cc=shutil.which('cc') or shutil.which('clang')
    if not cc:raise SystemExit('C99 compiler not found. Omit --compile to run Python only.')
    lib=Path(folder)/'thermal.so'
    subprocess.run([cc,'-std=c99','-O2','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(lib),'-lm'],check=True)
    f=C.CDLL(str(lib)).step
    f.argtypes=[C.POINTER(C.c_double)]+[C.c_double]*4
    f.restype=None
    def fn(x,q,ta,p,dt):
        x=(C.c_double*4)(*x)
        f(x,q[0],q[1],ta,dt)
        return tuple(x)
    return fn

def simulate(p,step,pi=True,ta_after=18.0):
    base=36.5
    eq=root(lambda y:dynamics((*y,*y),(base,0),296.15,p)[:2],(316.,301.),tol=1e-12)
    assert np.max(abs(eq.fun))<1e-10
    x=(*eq.x,*eq.x);integral=0.;rows=[]
    for t in range(0,601,3):
        ta=23. if t<300 else ta_after
        err=316.15-x[2]
        q=base+4*err+0.05*integral if pi else base
        q=max(0.,min(100.,q))
        rows.append([t,ta,x[2]-273.15,x[3]-273.15,math.floor(2*q)/2])
        integral+=3*err
        if t<600:x=step(x,(q,0.),ta+273.15,p,3.)
    return np.asarray(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--directory',type=Path,default=BASE/'run-output')
    args=parser.parse_args()
    d=args.directory
    model=json.loads((d/'model.json').read_text())
    p=model['locked_parameters']
    assert model['candidates'][model['selected']]['edges']==[['Q1','Q2']]
    assert len(p)==4 and np.allclose(p,json.loads((BASE/'reference/model.json').read_text())['locked_parameters'],rtol=1e-5)
    src=d/'thermal.c';src.write_text(c_source(p))
    hold=load('hold');assert (hold[:43,2]==0).all()
    assert abs(hold[42,4]-hold[0,4]-2.19)<1e-6
    results={'T2_change_C_at_126s':round(hold[42,4]-hold[0,4],3)}
    with tempfile.TemporaryDirectory() as temp:
        step=compile_step(src,temp) if args.compile else advance
        if args.compile:
            # Also test nonzero commands on both channels, including intersample holds.
            qdata=load('train')
            x=y=(294.,294.,294.,294.)
            peak=0.
            for k,dt in enumerate(np.diff(qdata[:,0])):
                q=qdata[k,1:3]
                x=advance(x,q,294.,p,dt);y=step(y,q,294.,p,dt)
                peak=max(peak,max(abs(u-v) for u,v in zip(x,y)))
            assert peak<1e-8
            print("C99 / Python peak absolute state difference on 598 steps (K)",peak)
        for tag,pi in [('fixed',False),('pi',True)]:
            a=simulate(p,step,pi)
            b=simulate(p,advance,pi)
            assert np.max(abs(a-b))<1e-8
            assert np.max(abs(simulate(p,step,pi,23.)[:,2]-43.))<.01
            assert np.allclose(a[:,0],np.arange(0,601,3))
            np.savetxt(d/(tag+'.csv'),a,delimiter=',',fmt='%.10f',
                       header='time_s,ambient_C,T1_C,T2_C,Q1_pct',comments='')
            results[tag]={'T1_final_C':float(a[-1,2]),'T1_mae_C':float(abs(a[101:,2]-43).mean()),
                          'T1_min_C':float(a[101:,2].min()),'Q1_max_pct':float(a[:,4].max()),
                          'Q1_mean_300_to_597':float(a[100:200,4].mean())}
    assert results['pi']['T1_mae_C']<results['fixed']['T1_mae_C']
    print(json.dumps(results,indent=2))
    (d/'feedback.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
