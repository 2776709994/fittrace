from fittrace import *
import unittest

class Checks(unittest.TestCase):
    def setUp(self):
        self.t,self.k=build(Path('raw/Rat43.dat'))
    def test_split(self):
        for path in Path('raw').glob('*.dat'):
            t,k=build(path)
            self.assertFalse({x for y,x in t['rows']} & {x for y,x in k['holdout']})
            self.assertEqual(read(Path('tasks')/(path.stem+'.json')),t)
    def test_replay(self):
        r=read(Path('runs/reproduction.json'))
        self.assertTrue(replay(self.t,self.k,r))
        r['events'][2]['out']['sse']=0
        self.assertFalse(replay(self.t,self.k,r))
    def test_invalid(self):
        for p in [[-1]*4,[float('nan')]*4,[]]:
            self.assertFalse(grade(self.t,self.k,dict(p=p))[0]['valid'])
    def test_partial(self):
        a=dict(self.k['ref'],sse=0)
        c,_=grade(self.t,self.k,a)
        self.assertEqual(c,dict(valid=True,consistent=False,fit=True,transfer=True))
    def test_alternative(self):
        t,k=build(Path('raw/Gauss1.dat'))
        p=k['ref']['p']
        swapped=p[:2]+p[5:]+p[2:5]
        self.assertTrue(all(grade(t,k,report(t,swapped))[0].values()))
    def test_controls(self):
        for line in Path('runs/controls.jsonl').read_text().splitlines():
            r=json.loads(line)
            self.assertEqual(r['passed'],r['method']!='start')
            self.assertTrue(replay(read(Path('tasks')/(r['name']+'.json')),read(Path('private')/(r['name']+'.json')),r))

