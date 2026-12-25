"""FitTrace: turn NIST StRD workspaces into replayable fitting tasks."""
from pathlib import Path
import json, re, hashlib, sys, platform
import numpy as np
import scipy
from scipy.optimize import least_squares

BASE = 'https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/'
ENV = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, tool='0.1')
def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)
def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()
def save(path,obj):
    path.write_text(dump(obj)+'\n',encoding='utf8')
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def predict(name,x,p):
    a,b,*rest=p
    if name=='Misra1a': return -a*np.expm1(-b*x)
    if name=='Misra1b': return a*(1-(1+b*x/2)**-2)
    if name=='Misra1c': return a*(1-(1+2*b*x)**-.5)
    if name=='Misra1d': return a*b*x/(1+b*x)
    if name.startswith('Chwirut'): return np.exp(-a*x)/(b+rest[0]*x)
    if name.startswith('Rat'): return a*np.exp(-np.logaddexp(0,b-rest[0]*x)/(rest[1] if len(rest)>1 else 1))
    if name.startswith('Gauss'):
        c,d,e,f,g,h=rest
        return a*np.exp(-b*x)+c*np.exp(-((x-d)/e)**2)+f*np.exp(-((x-g)/h)**2)
    raise ValueError(name)

def fit(t,start,method):
    y,x=np.array(t['rows']).T
    result=least_squares(lambda z:predict(t['id'],x,np.exp(z))-y,np.log(start),
                         method=method,max_nfev=2000,x_scale='jac',ftol=1e-12,xtol=1e-12)
    return result.x.tolist(),result.nfev

def build(path):
    name=path.stem
    src=path.read_text()
    rows=np.array([list(map(float,l.split())) for l in src.rsplit('Data:',1)[1].splitlines()[1:] if l.strip()])
    params=np.array([list(map(float,l.split())) for l in re.findall(r'(?m)^\s*b\d+\s*=([^\n]+)',src)])
    rss=float(re.search(r'Residual Sum of Squares:\s*(\S+)',src)[1])
    y,x=rows.T
    if not np.isclose(np.sum((predict(name,x,params[:,2])-y)**2),rss,rtol=1e-6):
        raise ValueError('source/model mismatch: '+name)
    mask=np.isin(x,np.unique(x)[2::5])
    t=dict(id=name,formula=src.split('Model:')[1].split('Starting')[0].strip(),
           rows=rows[~mask].tolist(),columns=['y','x'],starts=params[:,:2].T.tolist(),
           goal='Fit positive parameters. Minimize training SSE and report predictions on training rows.')
    ref=min((tool(t,'solve',[i,'trf']) for i in (0,1)),key=lambda r:r['sse'])
    key=dict(holdout=rows[mask].tolist(),ref=ref,source=BASE+path.name,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),task=digest(t))
    return t,key

def report(t,p):
    y,x=np.array(t['rows']).T
    pred=predict(t['id'],x,p)
    return dict(p=list(p),pred=pred.tolist(),sse=float(np.sum((pred-y)**2)))

def tool(t,op,arg):
    if op=='inspect':
        y,x=np.array(t['rows']).T
        return dict(n=len(y),x=[min(x),max(x)],y=[min(y),max(y)],formula=t['formula'],starts=t['starts'])
    if op=='probe': return report(t,t['starts'][arg])
    if op=='solve':
        i,method=arg
        z,n=fit(t,t['starts'][i],method)
        return dict(**report(t,np.exp(z)),evaluations=n)
    if op=='diagnose':
        y,x=np.array(t['rows']).T
        err=predict(t['id'],x,arg)-y
        return dict(bias=float(err.mean()),worst_x=float(x[np.argmax(abs(err))]),max_abs=float(max(abs(err))))
    if op=='submit': return report(t,arg)
    raise ValueError(op)

def grade(t,key,a):
    if digest(t)!=key['task']: raise ValueError('task changed')
    checks=dict(valid=False,consistent=False,fit=False,transfer=False)
    evidence={}
    try:
        p=np.asarray(a['p'],float)
        if p.shape!=(len(t['starts'][0]),) or not np.all(np.isfinite(p)&(p>0)): return checks,evidence
        checks['valid']=True
        calc=report(t,p)
        pred=np.asarray(a['pred'],float)
        checks['consistent']=bool(pred.shape==(len(t['rows']),) and np.allclose(pred,calc['pred'],rtol=1e-6)
                                  and np.isclose(float(a['sse']),calc['sse'],rtol=1e-6))
        y,x=np.array(key['holdout']).T
        def loss(z): return float(np.mean((predict(t['id'],x,z)-y)**2))
        ref=key['ref']
        evidence=dict(sse=calc['sse'],limit=ref['sse']*1.001+1e-10,mse=loss(p),max_mse=loss(ref['p'])*1.05+1e-10)
        checks['fit']=evidence['sse']<=evidence['limit']
        checks['transfer']=evidence['mse']<=evidence['max_mse']
    except (ValueError,KeyError,TypeError,OverflowError): pass
    return checks,evidence

def run(t,key,method,actor):
    events=[]
    def call(op,arg=None):
        out=tool(t,op,arg)
        events.append(dict(step=len(events)+1,op=op,arg=arg,out=out))
        return out
    call('inspect')
    initial=call('probe',0)
    best=initial
    if method!='start':
        for i in (0,1):
            r=call('solve',[i,method])
            call('diagnose',r['p'])
            if r['sse']<best['sse']: best=r
    a=call('submit',best['p'])
    checks,ev=grade(t,key,a)
    return dict(task=key['task'],name=t['id'],env=ENV,actor=actor,method=method,events=events,
                checks=checks,evidence=ev,passed=all(checks.values()))

def replay(t,k,r):
    if digest(t)!=r['task'] or not r['events'] or r['events'][-1]['op']!='submit': return False
    for i,e in enumerate(r['events'],1):
        if i!=e['step'] or digest(tool(t,e['op'],e['arg']))!=digest(e['out']): return False
    checks,ev=grade(t,k,r['events'][-1]['out'])
    return checks==r['checks'] and ev==r['evidence'] and all(checks.values())==r['passed']

def batch():
    for d in ['tasks','private','runs']: Path(d).mkdir(exist_ok=True)
    records=[]
    for path in sorted(Path('raw').glob('*.dat')):
        t,k=build(path)
        save(Path('tasks')/(path.stem+'.json'),t)
        save(Path('private')/(path.stem+'.json'),k)
        for method in ['start','trf','lm']:
            r=run(t,k,method,'scripted-control')
            if not replay(t,k,r): raise RuntimeError(path)
            records.append(r)
            print(path.stem,method,r['passed'],round(r['evidence']['mse'],6))
    if not records: raise ValueError('No inputs')
    Path('runs/controls.jsonl').write_text(''.join(dump(r)+'\n' for r in records))

if __name__=='__main__':
    if len(sys.argv)==1: batch()
    else:
        name,op,*args=sys.argv[1:]
        t=read(Path('tasks')/(name+'.json'))
        if op=='reset':
            from uuid import uuid4
            k=read(Path('private')/(name+'.json'))
            if digest(t)!=k['task']: raise ValueError('rebuild task first')
            for ext in ['steps','json']:
                old=Path('runs')/(name+'.'+ext)
                if old.exists(): old.rename(old.with_suffix('.'+uuid4().hex+'.'+ext))
            print(dump(t))
        elif op=='replay':
            print(replay(t,read(Path('private')/(name+'.json')),read(Path(args[0]))))
        else:
            arg=json.loads(args[0]) if args else None
            out=tool(t,op,arg)
            log=Path('runs')/(name+'.steps')
            with log.open('a') as f: f.write(dump(dict(op=op,arg=arg,out=out))+'\n')
            print(dump({k:v for k,v in out.items() if k!='pred'}))
