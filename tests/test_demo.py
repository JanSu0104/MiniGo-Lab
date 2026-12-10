from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"app"))
from minigo_lab.core.board import PASS,score
from minigo_lab.core.endgame import load,positions

class DemoTests(unittest.TestCase):
    def test_sgf_is_legal_and_scored(self):
        path=ROOT/"examples"/"demo-19x19.sgf"
        moves=load(path)
        self.assertGreater(len(moves),60)
        self.assertEqual([m for _,m in moves[-2:]],[PASS,PASS])
        ending=list(positions(moves))[-1][-1]
        black,white=score(ending)
        score_tag="0" if black==white else f"{'B' if black>white else 'W'}+{abs(black-white):g}"
        self.assertIn(f"RE[{score_tag}]",path.read_text())

if __name__=="__main__":
    unittest.main()
