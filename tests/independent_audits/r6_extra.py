"""Read-only review. Everything written by stores is in disposable test directories."""
import os,sys,tempfile,json,subprocess,unittest
from pathlib import Path
from unittest.mock import patch
if len(sys.argv)>1 and not sys.argv[1].startswith('-'):
 root=str(Path(sys.argv.pop(1)).resolve())
else:
 root=str(Path(__file__).resolve().parents[2])
sys.path.insert(0,root)
from chrono_lsm.snapshot_engine import ChronoSnapshotStore as DB
def ids(s):
 return [e.eid for e,_ in s.recall("t","alpha",as_of_valid=100,as_of_tx=100)]
class Test(unittest.TestCase):
 def test_seed(self):
  with tempfile.TemporaryDirectory() as d:
   with DB(data_dir=d) as s:
    s.write("t","a","alpha beta gamma gamma",tx_time=1)
    s.write("t","b","alpha alpha beta gamma",tx_time=2)
    s.checkpoint()
   code="""import sys,json
sys.path.insert(0,sys.argv[1])
from chrono_lsm.snapshot_engine import ChronoSnapshotStore as DB
with DB(data_dir=sys.argv[2]) as s:
 print(json.dumps([(e.eid,score) for e,score in s.recall('t','alpha beta gamma',as_of_tx=5,as_of_valid=5)]))"""
   variants={}
   for i in range(12):
    line=subprocess.check_output([sys.executable,'-B','-c',code,root,d],text=True,env=dict(os.environ,PYTHONHASHSEED=str(i)))
    variants.setdefault(line.strip(),[]).append(i)
   print('scores by seed',variants)
   self.assertEqual({json.loads(k)[0][0] for k in variants},{1})
 def test_retry_checkpoint(self):
  with tempfile.TemporaryDirectory() as d:
   with DB(data_dir=d,sync_wal=True) as s:
    s.write("t","a","alpha",tx_time=1)
    with patch.object(s._cold,'_write_page_disk',side_effect=OSError('simulated page I/O failure')):
     with self.assertRaises(OSError):s.checkpoint()
    try:s.checkpoint()
    except Exception:print('retry refused, verify recovery'); 
    print('after retry, before close',ids(s))
   with DB(data_dir=d) as s:
    print('after reopen',ids(s))
    self.assertEqual(ids(s),[1])
 def test_missing_rectangles(self):
  with tempfile.TemporaryDirectory() as d:
   with DB(data_dir=d) as s:
    s.write("t","a","alpha",tx_time=1)
    s.checkpoint()
   p=Path(d)
   (p/json.loads((p/'manifest.json').read_text())['rects_file']).rename(p/'unavailable')
   try:s=DB(data_dir=d)
   except Exception:return
   with s:
    print("loaded with missing rects",ids(s))
    self.assertEqual(ids(s),[1])
 def test_watermark(self):
  def trywrite(s):
   try:s.write("t","a","gamma",valid_from=0,tx_time=5)
   except ValueError:return "rejected"
   return "accepted"
  with tempfile.TemporaryDirectory() as d:
   with DB(data_dir=d) as s:
    s.write("t","a","alpha",valid_from=0,tx_time=1)
    s.write("t","a","beta",valid_from=0,tx_time=10)
    s.erase("t",2)
    before=trywrite(s)
   with DB(data_dir=d) as s:
    after=trywrite(s)
    print('tx 5 after purge of tx 10 before/after reopen',before,after)
    if after=='accepted':print('visible at (2,6)',s.visible_eids_at('t',2,6))
    self.assertEqual(before,after)
 def test_head(self):
  s=DB()
  s.write("t","a","alpha",tx_time=1)
  s.write("t","b","beta",tx_time=2)
  s.erase("t",2,'retain_agg')
  a=s.recall("t","alpha")[0][1]
  b=s.recall("t","alpha",as_of_tx=100,as_of_valid=100)[0][1]
  print('implicit current vs explicit after all tx, retain_agg',a,b)
  self.assertEqual(a,b)
 def test_rejected_input(self):
  s=DB()
  with self.assertRaises(ValueError):s.write('t','a','alpha',tx_time=20,embedding=['oops'])
  s.write('t','a','beta',tx_time=10)
 def test_valid_control(self):
  s=DB()
  s.write('t','a','alpha',tx_time=1,valid_from=0)
  s.write('t','a','beta',tx_time=2,valid_from=20,valid_to=40)
  self.assertEqual([s.visible_eids_at('t',v,2) for v in [19,20,39,40]],[{1},{2},{2},{1}])
if __name__=='__main__':unittest.main(verbosity=2)
