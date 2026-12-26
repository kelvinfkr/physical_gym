"""Offline model construction and audit. No physical actuator interface."""
from pathlib import Path
import argparse, json, hashlib, subprocess
from math import floor
from report import render_trace
import numpy as np
from scipy.optimize import least_squares
from vision import inspect_page, graph, require

BASE=Path(__file__).resolve().parent
SHA={'train':'10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc',
     'hold':'60d009e96a592c3379cf2808cc06180ff517fd28b133eea9edf7038ce2d76b01',
     'transfer':'0c5fc5917a3693ca73a9240f0f40aea711fe1458853b88dd9c9db54fded776ec'}
def load(name):
    p=BASE/'data'/(name+'.csv')
    require(hashlib.sha256(p.read_bytes()).hexdigest()==SHA[name],"source checksum mismatch")
    cols=[0,3,4,1,2] if name=='transfer' else list(range(5))
    x=np.loadtxt(p,delimiter=',',skiprows=1)[:,cols]
    require(np.isfinite(x).all() and np.all(np.diff(x[:,0])>0),"check clock and missing readings")
    require(np.all((x[:,1:3]>=0)&(x[:,1:3]<=100)),"check command units")
    return x

def mapping(net):
    return [int(net['pairs']['Q'+str(i)][-1])-1 for i in (1,2)]

def dynamics(x,u,ambient,p):
    """Heater/sensor states in K, inputs in percent. Parameters in mW/%, s, W/(m² K)."""
    a,b,c,d=x
    g1,g2,tau=p[:3]
    radiative=0.9*5.670374419e-8
    def exchange(h,l,coef,area):
        return area*(h-l)*(coef+radiative*(h+l)*(h*h+l*l))
    f1=.001*g1*u[0]+exchange(ambient,a,4.5,.001)
    f2=.001*g2*u[1]+exchange(ambient,b,4.5,.001)
    j=exchange(b,a,p[3],.0002) if len(p)>3 else 0.
    return ((f1+j)*.5,(f2-j)*.5,(a-c)/tau,(b-d)/tau)

def advance(x,q,ambient,p,dt):
    u=(floor(2*q[0])/2,floor(q[1]))
    def stage(rate,s):
        return tuple(v+s*k for v,k in zip(x,rate))
    a=dynamics(x,u,ambient,p)
    b=dynamics(stage(a,dt/2),u,ambient,p)
    c=dynamics(stage(b,dt/2),u,ambient,p)
    d=dynamics(stage(c,dt),u,ambient,p)
    return tuple(v+dt*(i+2*j+2*k+l)/6 for v,i,j,k,l in zip(x,a,b,c,d))

def predict(times,commands,initial,p,order):
    """This interface cannot observe a temperature beyond the first time point."""
    sensors=initial[order]+273.15
    ambient=float(sensors.mean())
    x=(ambient,ambient,*sensors.tolist())
    series=[x[2:]]
    p=list(map(float,p))
    for dt,q in zip(np.diff(times).tolist(),commands.tolist()):
        x=advance(x,q,ambient,p,dt)
        series.append(x[2:])
    return np.array(series)[:,np.argsort(order)]-273.15

def replay(x,p,order):
    return predict(x[:,0],x[:-1,1:3],x[0,3:],p,order)

def fit(x,edge,order):
    require(np.all(np.ptp(x[:,1:3],axis=0)>0),"both input channels need excitation")
    n=4 if edge else 3
    initial=np.array([13.15,6.45,22.2,24.][:n])
    lo=np.array([2.,1.,5.,2.][:n])
    hi=np.array([20.,15.,45.,60.][:n])
    def residual(p):
        return (replay(x,p,order)[1:]-x[1:,3:]).ravel()
    res=least_squares(residual,initial,bounds=(lo,hi),x_scale='jac')
    require(res.success and np.linalg.matrix_rank(res.jac)==n,"failed local sensitivity or convergence")
    return res.x.tolist(),res.active_mask.tolist()

def score(x,y,start=1):
    target=x[start:,3:]
    error=np.sqrt(np.mean((target-y[start:])**2,axis=0))
    span=np.ptp(target,axis=0)
    require(np.all(span>0),"range-normalized error undefined")
    return dict(n=len(target),rmse_C=error.tolist(),pooled_C=float(np.sqrt(np.mean(error**2))),
                range_pct=(100*error/span).tolist())

SELECTION_GAIN = 0.05
REPLAY_LIMIT_PCT = 10

def audit(result):
    return 'WITHHOLD_AND_REIDENTIFY' if max(result['range_pct'])>REPLAY_LIMIT_PCT else 'WITHIN_REPLAY_TOLERANCE'

def write_obj(path,payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def read_components(args):
    """Either replay the recorded reading or ask a user-selected local adapter."""
    if not getattr(args,'reader',None):
        return json.loads(args.labels.read_text())
    require(args.page is not None, 'supply --page for a fresh reading')
    proc=subprocess.run([str(Path(args.reader).resolve()),str(args.page.resolve())],
                        input=(BASE/'reading_prompt.txt').read_text(),
                        capture_output=True,text=True,timeout=180,check=True)
    tags=json.loads(proc.stdout)
    require(isinstance(tags,dict),'reader must return a JSON object')
    require(not tags.get('review_required'),str(tags.get('reason','uncertain diagram')))
    require(isinstance(tags.get('evidence'),str) and tags['evidence'].strip(),'missing evidence')
    return tags

def run(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()),'use an empty output directory to avoid stale decisions')
    features=inspect_page(args.page) if args.page else json.loads((BASE/'features.json').read_text())
    tags=read_components(args)
    net=graph(features,tags)
    order=mapping(net)
    choices=[]
    x=load('train')
    for edges in net['candidate_edges']:
        p,active=fit(x[:420],edges,order)
        pred=replay(x,p,order)
        choices.append(dict(edges=edges,parameters=p,active_bounds=active,
                            validation=score(x,pred,420)))
    # More complex topology needs a clear reduction on the chronological validation segment.
    losses=[item['validation']['pooled_C'] for item in choices]
    idx=int(losses[1]<(1-SELECTION_GAIN)*losses[0])
    p,active=fit(x,choices[idx]['edges'],order)
    require(not any(active),"selected fit touches a bound")
    label_source = ('reader' if getattr(args,'reader',None) else
                    'cache' if args.labels.resolve() == (BASE/'hypothesis.json').resolve() else 'supplied')
    provenance = dict(tags=label_source,geometry='image' if args.page else 'cache')
    card=dict(input_mode=provenance,source=features,reading=tags,graph=net,candidates=choices,selected=idx,
              locked_parameters=p,parameter_order=['gain1_mW_pct','gain2_mW_pct','lag_s','exchange_W_m2K'][:len(p)],
              training_sha256=SHA['train'],purpose='offline replay only')
    write_obj(out/'model.json',card)
    # Freeze before reading either external record. Do not fit on the validation outcomes.
    tests={}
    for label in ['hold','transfer']:
        z=load(label)
        locked=replay(z,p,order)
        nominal=replay(z,[13.15,6.45,22.2,24.],order)
        tests[label]=dict(locked=score(z,locked),nominal=score(z,nominal),sha256=SHA[label])
        tests[label]['decision']=audit(tests[label]['locked'])
        np.savetxt(out/(label+'.csv'),np.column_stack((z,locked,nominal)),delimiter=',',
                   header='time_s,Q1_pct,Q2_pct,T1_C,T2_C,locked_T1_C,locked_T2_C,nominal_T1_C,nominal_T2_C',comments='')
    # A separate retrospective diagnostic. It never changes the frozen transfer result.
    if tests['transfer']['decision']=='WITHHOLD_AND_REIDENTIFY':
        z=load('transfer')
        require(np.all(z[:,2]==0),"this diagnostic assumes an unexcited second input")
        def one(g): return [float(g[0])]+p[1:]
        def residual(g):
            return (replay(z[:151],one(g),order)[1:]-z[1:151,3:]).ravel()
        res=least_squares(residual,p[:1],bounds=([2.],[20.]))
        require(res.success and not res.active_mask[0],'review gain estimate')
        new=one(res.x)
        pred=replay(z,new,order)
        tests['retrospective']=dict(changed_gain1_mW_pct=new[0],
                    same_tail_locked=score(z,replay(z,p,order),151),
                    same_tail_updated=score(z,pred,151),
                    decision=audit(score(z,pred,151)),limit='Q2 was off. No second input gain can be identified.')
        np.savetxt(out/'diagnostic.csv',np.column_stack((z[:,0],pred)),delimiter=',',
                   header='time_s,refit_T1_C,refit_T2_C',comments='')
    write_obj(out/'checks.json',tests)
    report=render_trace(card,tests,SELECTION_GAIN,REPLAY_LIMIT_PCT)
    (out/'trace.md').write_text(report,encoding='utf-8')
    print(json.dumps(dict(spacing_mm=net['spacing_mm'],losses=losses,selected=idx,parameters=p,tests=tests),indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--page',type=Path,help='Park et al. author PDF, or the full page 5 image. Default: cached detections.')
    source=cli.add_mutually_exclusive_group()
    source.add_argument('--labels',type=Path,default=BASE/'hypothesis.json')
    source.add_argument('--reader',type=Path,help='Optional trusted local executable taking a page path, prompt on stdin and JSON on stdout.')
    cli.add_argument('--out',type=Path,default=Path('run-output'))
    run(cli.parse_args())
