from fittrace import *
recipe=read(Path('demo.json'))
t=read(Path('tasks/Rat43.json'))
k=read(Path('private/Rat43.json'))
events=[]
for i,(op,arg) in enumerate(recipe,1):
    events.append(dict(step=i,op=op,arg=arg,out=tool(t,op,arg)))
checks,ev=grade(t,k,events[-1]['out'])
r=dict(task=digest(t),name='Rat43',env=ENV,actor='scripted reproduction of author demo',
       events=events,checks=checks,evidence=ev,passed=all(checks.values()))
save(Path('runs/reproduction.json'),r)
print(replay(t,k,r),checks)
