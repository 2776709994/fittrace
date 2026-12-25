from fittrace import *

def finalize(name,actor):
    t=read(Path(f'tasks/{name}.json'))
    k=read(Path(f'private/{name}.json'))
    steps=[dict(step=i,**json.loads(line)) for i,line in enumerate(Path(f'runs/{name}.steps').read_text().splitlines(),1)]
    if sum(e['op']=='submit' for e in steps)!=1 or len(steps)>12: raise ValueError('one submission, 12 calls max')
    checks,ev=grade(t,k,steps[-1]['out'])
    record=dict(task=digest(t),name=name,actor=actor,env=ENV,events=steps,checks=checks,
                evidence=ev,passed=all(checks.values()),budget=12,attempt=1)
    if not replay(t,k,record): raise ValueError('replay failed')
    save(Path(f'runs/{name}.json'),record)
    print(checks,ev)

if __name__=='__main__': finalize(*sys.argv[1:])
