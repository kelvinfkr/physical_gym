"""Independent invariants and negative controls. With a page argument also repeat detection."""
import json, sys, io, tempfile,contextlib
from argparse import Namespace
from pathlib import Path
import numpy as np
from run import BASE, fit, replay, score, mapping, load, run, dynamics, graph, inspect_page
def check(ok, reason):
    if not ok: raise RuntimeError(reason)
features=json.loads((BASE/'features.json').read_text())
tags=json.loads((BASE/'hypothesis.json').read_text())
if len(sys.argv)>1:
    features=inspect_page(sys.argv[1])
net=graph(features,tags)
check(abs(net['spacing_mm']-15.3)<.7,'scale check')
order=mapping(net)
check(order==[0,1],'tag pairing')
ref=BASE/'reference'
p=json.loads((ref/'model.json').read_text())['locked_parameters']
# Exchange cancels out of the combined energy balance.
for a,b in [(320.,300.),(300.,320.),(315.,315.)]:
    x=[a,b,310.,305.]
    f=dynamics(x,[50.,0.],298.,p)
    f0=dynamics(x,[50.,0.],298.,p[:3])
    check(abs(sum(f[:2])-sum(f0[:2]))<1e-12,'exchange does not cancel')
h=load('hold')
y=replay(h,p,order)
h[1:,3:]+=100.
check(np.array_equal(y,replay(h,p,order)),'post-initial observations leaked')
z=load('transfer')
q=p.copy()
q[1]*=1.7
check(np.array_equal(replay(z,p,order),replay(z,q,order)),'dormant channel changed output')
# Verify a label error reaches the decision gate, without opening either independent test.
tags['lower_row_left_to_right'].reverse()
rev=mapping(graph(features,tags))
x=load('train')
pr,_=fit(x[:420],True,rev)
s=score(x,replay(x,pr,rev),420)
pr2,active=fit(x,True,rev)
check(abs(s['pooled_C']-8.33)<.01 and active[2:]==[-1,1],'wrong-tag rejection')
print('swapped T1/T2',s['pooled_C'],pr2,active)
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    wrong=out/'wrong.json'
    wrong.write_text(json.dumps(tags))
    try:
        run(Namespace(out=out/'wrong',labels=wrong,page=None))
    except ValueError as e:
        check('touches a bound' in str(e),'unexpected stop')
    else:
        raise RuntimeError('swapped labels accepted')
    check(not (out/'wrong'/'model.json').exists(),'incorrect model exported')
    with contextlib.redirect_stdout(io.StringIO()):
        run(Namespace(out=out/'fresh',labels=BASE/'hypothesis.json',page=None))
    # Regenerate expected traces from the original inputs and frozen reference
    # parameters. This avoids distributing the measured temperature series.
    baseline=json.loads((ref/'checks.json').read_text())
    status=json.loads((out/'fresh'/'checks.json').read_text())
    for name in ('hold','transfer'):
        data=load(name)
        expected=np.column_stack((data,replay(data,p,order),replay(data,[13.15,6.45,22.2,24.],order)))
        actual=np.loadtxt(out/'fresh'/(name+'.csv'),delimiter=',',skiprows=1)
        np.testing.assert_allclose(actual,expected,atol=5e-4,rtol=0)
        for variant in ('locked','nominal'):
            np.testing.assert_allclose(status[name][variant]['rmse_C'],
                                       baseline[name][variant]['rmse_C'],atol=5e-4,rtol=0)
    gain=baseline['retrospective']['changed_gain1_mW_pct']
    expected=np.column_stack((z[:,0],replay(z,[gain]+p[1:],order)))
    actual=np.loadtxt(out/'fresh'/'diagnostic.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(actual,expected,atol=5e-4,rtol=0)
    check([status[k]['decision'] for k in ('hold','transfer','retrospective')]==['WITHIN_REPLAY_TOLERANCE','WITHHOLD_AND_REIDENTIFY','WITHHOLD_AND_REIDENTIFY'],'changed outcome')
    report=(out/'fresh'/'trace.md').read_text(encoding='utf-8')
    for fragment in ('Cached tags', 'Cached geometry', '1.951', '10.65', '23.49%', 'WITHHOLD_AND_REIDENTIFY'):
        check(fragment in report,'missing trace evidence '+fragment)
print('PASS: trace, pairing, conservation, causal replay, unexcited input, swapped-label rejection, all trajectories and decisions')
