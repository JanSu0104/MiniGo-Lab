from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"app"))

from minigo_lab.core.board import EMPTY,PASS,play,score
from minigo_lab.core.fast_rules import endangered,plain
from minigo_lab.paths import DATA_ROOT,KATAGO_ROOT,LEGACY_DATA
from minigo_lab.web import jobs,static

class RulesTests(unittest.TestCase):
    def test_capture_and_superko(self):
        board=list(EMPTY)
        for k in (62,80,82):board[k]=1
        for k in (81,99,101,119):board[k]=-1
        board=tuple(board)
        after,_=play(board,100,1,{board})
        self.assertEqual(after[81],0)
        self.assertEqual(play(after,81,-1,{after})[0],board)
        self.assertIsNone(play(after,81,-1,{after,board}))
        self.assertEqual(endangered(after,1),plain(after,1))

    def test_score_and_placement(self):
        self.assertEqual(score(EMPTY),(0,.5))
        self.assertEqual(len(EMPTY),PASS)
        self.assertEqual(DATA_ROOT,ROOT/".minigo-data")
        self.assertEqual(KATAGO_ROOT,ROOT/"KataGo")
        self.assertEqual(LEGACY_DATA,ROOT.parent/"19×19数据")

class WebTests(unittest.TestCase):
    def test_static_key_and_explicit_routes(self):
        data,mime=static.asset("/","sample-token")
        self.assertIn(b'content="sample-token"',data)
        self.assertIn(b'/assets/app.js',data)
        self.assertIn(b'/assets/style.css',data)
        self.assertIn(b'id="liteLive"',data)
        self.assertNotIn(b"__MINIGO_REQUEST_KEY__",data)
        for asset in ("/assets/app.js","/assets/style.css"):
            self.assertNotIn(b"sample-token",static.asset(asset,"sample-token")[0])
        self.assertIsNone(static.asset("/assets/../paths.py","sample-token"))

    def test_single_registry(self):
        self.assertTrue(set(jobs.REPORTS)<=jobs.STATE_ACTIONS)
        class Dummy:
            def audit(self, data):
                return {"data":data}
        with patch.object(jobs,"import_module",return_value=Dummy()) as loader:
            key,result=jobs.run("endgame",None,DATA_ROOT,lambda *_:None)
        self.assertEqual(key,"endgame")
        self.assertEqual(result["data"],DATA_ROOT)
        loader.assert_called_once_with("minigo_lab.core.endgame")

if __name__=="__main__":
    unittest.main()
