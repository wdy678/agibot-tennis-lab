from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/table_lift"))
import newpoints as n


def test_unseen_targets():
    p=n.generate()
    assert p==n.generate() and len(p)==len(set(p.values()))==13
    assert set(p.values())&n.PREV=={(0,0)}
    assert sum(85<=x<=120 for x,y in p.values())==6
    assert sum(-39<=x<=65 for x,y in p.values())==7
    assert all(abs(y)<=70 for x,y in p.values())
