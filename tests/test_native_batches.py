from pathlib import Path
import random,sys,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"app"))
from minigo_lab.core import fast_rules,game
from minigo_lab.core.board import EMPTY,play

class NativeBatches(unittest.TestCase):
    @unittest.skipUnless(fast_rules._moves is not None,"native candidate library not built")
    def test_seeded_choices_and_superko(self):
        def choices(board,seen,side,i):
            d={}
            c=game.candidates(board,side,seen,250,random.Random(i),details=d)
            return list(c),c,d
        b=EMPTY;seen={b};side=1
        for i in range(90):
            a=choices(b,seen,side,i)
            with patch.object(fast_rules,"_moves",None):
                self.assertEqual(a,choices(b,seen,side,i))
            key=next(k for k in a[0] if k in a[2])
            b=a[1][key];seen.add(b);side=-side
        b=list(EMPTY)
        for k in (62,80,82):b[k]=1
        for k in (81,99,101,119):b[k]=-1
        b=tuple(b); after=play(b,100,1,{b})[0]
        self.assertIn(81,fast_rules.native_candidates(after,-1,{after},[81],1,None))
        self.assertNotIn(81,fast_rules.native_candidates(after,-1,{after,b},[81],1,None))

    @unittest.skipUnless(fast_rules._planes is not None,"native plane library not built")
    def test_planes(self):
        try:import torch
        except ModuleNotFoundError:self.skipTest("PyTorch unavailable")
        from minigo_lab.training import model
        rng=random.Random(44)
        rows=[(tuple(rng.choices((-1,0,1),k=361)),1 if i%2 else -1,i%3) for i in range(9)]
        rows.extend([(bytes(x+1 for x in b),s,p) for b,s,p in tuple(rows)])
        expected=model.encode(rows)
        with patch.object(model,"native_planes",lambda _:None):
            self.assertTrue(torch.equal(model.encode(rows),expected))
        self.assertIsNone(fast_rules.native_planes([((0,),1,0)]))
