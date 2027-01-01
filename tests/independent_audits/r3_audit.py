"""python3 -B r3_audit.py [/absolute/path/to/agent-memory-db]. Only temporary databases."""
import os,sys,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
if len(sys.argv)>1 and not sys.argv[1].startswith('-') and sys.argv[1]!='worker':
    root=str(Path(sys.argv.pop(1)).resolve())
else:
    root=str(Path(__file__).resolve().parents[2])
sys.path.insert(0,root)
from chrono_lsm.engine import ChronoLSMStore as DB
def db(d):return DB(data_dir=d,sync_wal=True,cold_page_size=2)
def ids(rows):return sorted(r.doc_id for r,_ in rows)
def stop(*a,**k):os._exit(77)
if sys.argv[1:2]==['worker']:
    d,phase=sys.argv[2:]
    s=db(d)
    s.write('t','keep','retained',embedding=[1])
    s.write('t','old','privateword',embedding=[1])
    s.checkpoint()
    s.write('t','new','recent',embedding=[1])
    if phase=='garbage':s._cold_store.cleanup_old_generations=stop
    elif phase=='manifest':s._persist_manifest_unlocked=stop
    elif phase=='embeddings':s._persist_embeddings_unlocked=stop
    elif phase=='truncate':s._truncate_wal_unlocked=stop
    s.forget('t',entity_key='old')
    sys.exit(1)
class Audit(unittest.TestCase):
    def crash(self,phase):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.run([sys.executable,'-B',__file__,root,'worker',d,phase])
            self.assertEqual(p.returncode,77)
            for _ in range(2):
                with db(d) as s:
                    self.assertEqual(ids(s.recall('t','retained recent privateword')),[1,3])
                    self.assertEqual(ids(s.recall_dense('t',[1])),[1,3])
                    self.assertFalse(s.disk_bytes_contain('privateword'))
    def test_before_embeddings(self):self.crash('embeddings')
    def test_before_manifest(self):self.crash('manifest')
    def test_before_truncate(self):self.crash('truncate')
    def test_before_cleanup(self):self.crash('garbage')
    def test_valid_unicode(self):
        with tempfile.TemporaryDirectory() as d:
            with db(d) as s:s.write('t','entity','alpha\u2028beta')
            for _ in range(2):
                with db(d) as s:self.assertEqual(ids(s.recall('t','alpha')),[1])
    def test_partial_utf8_tail(self):
        with tempfile.TemporaryDirectory() as d:
            with db(d) as s:s.write('t','entity','alpha')
            with open(Path(d)/'wal.jsonl','ab') as f:f.write(b'{"op":"put","rec":"'+ '中'.encode()[:2])
            with db(d) as s:self.assertEqual(ids(s.recall('t','alpha')),[1])
    def test_failed_stage_retry_shorter(self):
        with tempfile.TemporaryDirectory() as d:
            with db(d) as s:
                s.write('t','a','survivor')
                s.write('t','b','keeper')
                s.write('t','c','privateword')
                s.checkpoint()
                with patch.object(s,'_persist_manifest_unlocked',side_effect=OSError('simulated publish failure')):
                    with self.assertRaises(OSError):s.checkpoint()
                self.assertEqual(s.forget('t',entity_key='c'),1)
            with db(d) as s:
                self.assertEqual(ids(s.recall('t','survivor keeper')),[1,2])
                self.assertFalse(s.disk_bytes_contain('privateword'),[p.name for p in Path(d,'pages').glob('*')])
    def test_predecessor_scope(self):
        s=DB()
        r=s.write('a','x','alpha',tx_time=10)
        try:s.write('b','x','beta',tx_time=20,supersedes_id=r.doc_id)
        except ValueError:pass
        self.assertEqual(ids(s.recall('a','alpha',as_of_valid=25,as_of_tx=25)),[1])
    def test_future_tx_fast_path(self):
        s=DB()
        with patch('chrono_lsm.engine.time.time',return_value=15):
            try:s.write('t','key','alpha',valid_from=10,tx_time=20)
            except ValueError:return
            self.assertEqual(ids(s.recall('t','alpha')),ids(s.recall('t','alpha',as_of_valid=15,as_of_tx=15)))
    def test_foreign_id_replay(self):
        with tempfile.TemporaryDirectory() as d:
            with db(d) as s:
                s.write('t','x','alpha',tx_time=10)
                s.checkpoint()
                try:s.write('t','x','beta',tx_time=20,supersedes_id=999)
                except ValueError:return
                before=ids(s.recall('t','alpha beta'))
            with db(d) as s:self.assertEqual(ids(s.recall('t','alpha beta')),before)
if __name__=='__main__':unittest.main(verbosity=2)
