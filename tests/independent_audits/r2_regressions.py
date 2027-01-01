"""python3 -B r2_regressions.py [/path/to/agent-memory-db]. Uses temporary databases only."""
import os,sys,subprocess,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
if len(sys.argv)>1 and not sys.argv[1].startswith('-') and sys.argv[1]!='worker':
    root=str(Path(sys.argv.pop(1)).resolve())
else:
    root=str(Path(__file__).resolve().parents[2])
sys.path.insert(0,root)
from chrono_lsm.engine import ChronoLSMStore as DB

if sys.argv[1:2]==['worker']:
    d,mode=sys.argv[2:]
    s=DB(data_dir=d,sync_wal=True)
    s.write('t','other','survivor')
    s.checkpoint()
    s.write('t','victim','privateword')
    def stop(*args):os._exit(77)
    if mode=='after_manifest': s._truncate_wal_unlocked=stop
    else: s._cold_store._write_page_disk=stop
    if mode=='checkpoint':s.checkpoint()
    else:s.forget('t',entity_key='victim')
    sys.exit(1)

def ids(xs):return sorted(r.doc_id for r,_ in xs)
class Audit(unittest.TestCase):
    def crash(self,mode):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.run([sys.executable,'-B',__file__,root,'worker',d,mode])
            self.assertEqual(p.returncode,77)
            with DB(data_dir=d,sync_wal=True) as s:
                self.assertEqual(ids(s.recall('t','survivor')),[1],'unrelated checkpointed record lost')
                if mode=='after_manifest':
                    self.assertEqual(ids(s.recall('t','privateword')),[])
                    self.assertFalse(s.disk_bytes_contain('privateword'),'pending purge recovered but plaintext still in WAL')
    def test_checkpoint(self): self.crash('checkpoint')
    def test_forget(self): self.crash('forget')
    def test_after_manifest(self): self.crash('after_manifest')
    def test_history_invariance(self):
        s=DB()
        s.write('t','a','alpha',valid_from=10,tx_time=1010)
        def lookup():return ids(s.recall('t','alpha',as_of_valid=25,as_of_tx=1015))
        before=lookup()
        s.write('t','a','beta',valid_from=20,tx_time=1020)
        self.assertEqual(lookup(),before,'later transaction changed earlier snapshot')
    def test_hybrid_clock(self):
        s=DB()
        s.write('t','a','alpha',valid_from=1,valid_to=20,tx_time=1,embedding=[1])
        s.write('t','b','beta',valid_from=20,tx_time=1,embedding=[1])
        with patch('chrono_lsm.engine.time.time',side_effect=[19,21]):
            self.assertLessEqual(len(s.recall_hybrid('t','alpha',[1])),1,'disjoint validity intervals')
    def test_logical_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            with DB(data_dir=d) as s:
                s.write('t','a','alpha',tx_time=10,embedding=[1])
                s.forget('t',doc_id=1,physical_purge=False,tx_time=20)
                s.compact();s.checkpoint()
            with DB(data_dir=d) as s:
                q=dict(as_of_valid=15,as_of_tx=15)
                self.assertEqual(ids(s.recall('t','alpha',**q)),[1])
                self.assertEqual(ids(s.recall_dense('t',[1],**q)),[1])
                self.assertEqual(s.recall('t','alpha'),[])
    def test_packed(self):
        s=DB();s._next_doc_id=2**32
        s.write('t','a','alpha '*65536)
        a=s.recall('t','alpha');s.flush()
        self.assertEqual(a,s.recall('t','alpha'))
    def test_torn_tail_next_write(self):
        with tempfile.TemporaryDirectory() as d:
            with DB(data_dir=d,sync_wal=True) as s:s.write('t','a','first')
            with open(Path(d)/'wal.jsonl','ab') as f:f.write(b'{"op":"pu')
            with DB(data_dir=d,sync_wal=True) as s:s.write('t','b','second')
            with DB(data_dir=d,sync_wal=True) as s:self.assertEqual(ids(s.recall('t','second')),[2])
if __name__=='__main__':unittest.main(verbosity=2)
