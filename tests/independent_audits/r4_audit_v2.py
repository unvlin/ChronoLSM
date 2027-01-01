"""python3 -B r4_audit_v2.py [/path/to/agent-memory-db]"""
import sys, tempfile, unittest, os, subprocess, math, random
from pathlib import Path
from unittest.mock import patch
if len(sys.argv)>1 and not sys.argv[1].startswith('-') and sys.argv[1]!='child':
    ROOT=Path(sys.argv.pop(1)).resolve()
else:
    ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from chrono_lsm.snapshot_engine import ChronoSnapshotStore as DB,_DominanceStatIndex
def disk(d,bs=64):
    return DB(data_dir=d,sync_wal=True,cold_page_size=bs)
def ids(s,q):
    return [e.eid for e,_ in s.recall('t',q,as_of_valid=200,as_of_tx=200)]
def hist(s):
    return s.snapshot_stats('t',['alpha','beta'],15,15)
def retained(d):
    with disk(d) as s:
        s.write('t','sensitiveIdentifier','alpha',tx_time=10)
        s.write('t','other','beta',tx_time=11)
        before=hist(s)
        s.erase('t',1,'retain_agg')
        assert hist(s)==before
        return before
if sys.argv[1:]==['child']:
    d=os.environ['AUDIT_STORE']
    s=disk(d)
    s.write('t','first','alpha',tx_time=1)
    s.checkpoint()
    s._wal_append=lambda *args:os._exit(77)
    s.erase('t',1)
    sys.exit(2)
class Audit(unittest.TestCase):
    def test_default_post_checkpoint_flush(self):
        with tempfile.TemporaryDirectory() as d:
            with disk(d) as s:
                s.write('t','base','original',tx_time=1)
                s.checkpoint()
                for i in range(64):s.write('t',str(i),'added',tx_time=i+2)
                self.assertEqual(len(s.recall('t','added',top_k=100)),64)
            with disk(d) as s:
                got=s.recall('t','added',top_k=100,as_of_valid=200,as_of_tx=200)
                print('after 64 new writes',len(got),'hits; next ID',s._next_eid)
                self.assertEqual(len(got),64)
    def test_retain_stats(self):
        with tempfile.TemporaryDirectory() as d:
            before=retained(d)
            with disk(d) as s:self.assertEqual(hist(s),before)
    def test_retain_identifier(self):
        with tempfile.TemporaryDirectory() as d:
            retained(d)
            self.assertNotIn('sensitiveIdentifier',(Path(d)/'manifest.json').read_text())
    def test_embedding(self):
        with tempfile.TemporaryDirectory() as d:
            with disk(d) as s:
                s.write('t','a','alpha',tx_time=10,embedding=[0.5,0.75])
                s.checkpoint()
            with disk(d) as s:self.assertEqual(s.recall('t','alpha')[0][0].embedding,[0.5,0.75])
    def test_wal_before_data(self):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.run([sys.executable,'-B',__file__,str(ROOT),'child'],env=dict(os.environ,AUDIT_STORE=d))
            self.assertEqual(p.returncode,77)
            with disk(d) as s:
                self.assertEqual(ids(s,'alpha'),[1])
    def test_zero_length(self):
        s=DB();s.write('t','e','!!!',tx_time=1)
        self.assertEqual(s.snapshot_stats('t',['alpha'],2,2),(1,1.0,{}))
    def test_decreasing_tx(self):
        s=DB();s.write('t','e','alpha',valid_from=1,tx_time=20)
        try:s.write('t','e','beta',valid_from=1,tx_time=10)
        except ValueError:return
        self.assertEqual(s.snapshot_stats('t',['alpha','beta'],5,15)[0],len(s.visible_eids_at('t',5,15)))
    def test_independent_history(self):
        rng=random.Random(7)
        s=DB(block_size=8,df_promote_threshold=4)
        rows=[];purged=set()
        for tx in range(1,201):
            k=str(rng.randrange(8));v=rng.randrange(40);end=rng.randrange(v+1,50)
            w=rng.choice(['alpha','beta','gamma']);e=s.write('t',k,w,valid_from=v,valid_to=end,tx_time=tx)
            rows.append((e.eid,k,v,end,tx,w))
            if tx%19==0:
                victim=rng.randint(1,tx);purged.add(victim);s.erase('t',victim)
            for j in range(6):
                vq=rng.randrange(50);tq=rng.randrange(1,tx+1)
                truth={k:(eid,w) for eid,k,v,end,t,w in rows if v<=vq<end and t<=tq}
                docs={eid:w for eid,w in truth.values() if eid not in purged}
                self.assertEqual(s.visible_eids_at('t',vq,tq),set(docs))
                n,avg,df=s.snapshot_stats('t',['alpha','beta','gamma'],vq,tq)
                self.assertEqual((n,avg,df),(len(docs),1.,{w:list(docs.values()).count(w) for w in docs.values()}))
                predicted=s.recall('t','alpha beta gamma',as_of_valid=vq,as_of_tx=tq)
                ref=sorted([(eid,math.log((n+1)/(df[w]+.5))) for eid,w in docs.items()],key=lambda x:(-x[1],x[0]))
                self.assertEqual([e.eid for e,_ in predicted],[i for i,_ in ref])
                for (_,actual),(_,target) in zip(predicted,ref):self.assertAlmostEqual(actual,target,places=12)
    def test_lazy_rebuild(self):
        for E in (1024,4096,16384):
            idx=_DominanceStatIndex(block_size=64)
            for i in range(E):idx.add(i,i,1,i)
            idx.remove_eid(1)
            with patch.object(idx,'_build_range_summary',wraps=idx._build_range_summary) as fn:
                self.assertEqual(idx.query(E,E),E-1)
                print('E',E,'post-erase rebuild',fn.call_args_list)
    def test_disk_page_writes(self):
        with tempfile.TemporaryDirectory() as d:
            with disk(d) as s:
                for i in range(1024):s.write('t',str(i),'alpha',tx_time=i)
                s.checkpoint()
                with patch.object(s._cold,'_write_page_disk',wraps=s._cold._write_page_disk) as fn:
                    r=s.erase('t',1)
                    print('disk reported',r,'observed page writes',fn.call_count)
                    self.assertEqual(fn.call_count,r['pages_rewritten'])
if __name__=='__main__':unittest.main(verbosity=2)
