import sys,tempfile,unittest
from pathlib import Path
if len(sys.argv)>1 and not sys.argv[1].startswith('-'):
 root=str(Path(sys.argv.pop(1)).resolve())
else:
 root=str(Path(__file__).resolve().parents[2])
sys.path.insert(0,root)
from chrono_lsm.snapshot_engine import ChronoSnapshotStore as S, _LogarithmicNegBuffer as Neg
def prepare(d=None):
 s=S(data_dir=d,adaptive_budget_events=100)
 for i in range(100):s.write('t',str(i),'alpha',tx_time=i+1)
 for i in range(20):s.recall('t','alpha',as_of_tx=200,as_of_valid=200)
 print('rebalance',s.rebalance_adaptive_index('t'))
 return s
class Test(unittest.TestCase):
 def test_updates(self):
  s=prepare()
  s.write('t','new','alpha',tx_time=101)
  print("after write",s.storage_breakdown()['stat_DF_events'])
  self.assertLessEqual(s.storage_breakdown()['stat_DF_events'],100)
 def test_retained(self):
  with tempfile.TemporaryDirectory() as d:
   s=prepare(d)
   s.erase('t',1,'retain_agg')
   def snap(s):return s.snapshot_stats('t',['alpha'],200,200),s.recall('t','alpha',as_of_tx=200,as_of_valid=200)[0][1]
   a=snap(s)
   s.rebalance_adaptive_index('t',budget_events=0)
   b=snap(s)
   s.close()
   s=S(data_dir=d,adaptive_budget_events=0)
   c=snap(s)
   s.close()
   print('before demotion, after, reopened',a,b,c)
   self.assertEqual(a,b)
   self.assertEqual(b,c)
 def test_stats_only(self):
  s=S(adaptive_budget_events=100)
  for i in range(100):s.write('t',str(i),'alpha',tx_time=i+1)
  for i in range(1000):s.snapshot_stats('t',['alpha'],200,200)
  print('analytical only',dict(s._term_q_freq['t']),s.rebalance_adaptive_index('t'))
  self.assertGreater(s._term_q_freq['t'].get('alpha',0),0)
 def test_reverse(self):
  a=Neg(64)
  for i in range(16384,0,-1):a.add(i,1,-1)
  self.assertEqual(a.query(2,8000),-8000)
if __name__=='__main__':unittest.main(verbosity=2)
