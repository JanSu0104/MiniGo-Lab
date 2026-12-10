"""Repeatable, read-only playing-strength tests against a frozen checkpoint."""
from pathlib import Path
from statistics import median
import json
import random
from tempfile import NamedTemporaryFile
import torch
from minigo_lab.core.board import EMPTY, LIMIT, PASS, play, score
from minigo_lab.search import mcts
from minigo_lab.training.model import Adapter, encode

SUITE=2
VISITS=8
DEPTH=4
OPENINGS=(
    (60,300,72,288,158,246),
    (61,299,287,73,262,101),
    (180,60,300,72,288,157),
)
FOLDER="棋力体检"

class Frozen:
    def __init__(self, engine, doc):
        self.model=engine.new_model("cpu")
        self.model.load_state_dict(doc["model"])
        self.policy=Adapter(self,None)

    @torch.inference_mode()
    def predict(self,_name,state):
        logits,values=self.model(encode([state]))
        return logits[0].tolist(),float(values[0])

def read_json(path):
    if not path.is_file():return None
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError):return None

def write_json(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",dir=path.parent,encoding="utf-8",delete=False) as f:
            temp=Path(f.name)
            json.dump(doc,f,ensure_ascii=False)
        temp.replace(path)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

def freeze(engine):
    with engine.lock:
        if not engine.champion_version and engine.games:
            raise ValueError("还没有通过晋级的现役，不能把训练候选误存为基准。")
        return engine.document(engine.champion,engine.champion_version)

def baseline(engine,doc=None):
    path=engine.data/FOLDER/"固定基准.pt"
    if path.exists():return engine.read(path)
    doc=doc if doc is not None else freeze(engine)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        torch.save(doc,temp)
        temp.flush()
        try:path.hardlink_to(temp.name)
        except FileExistsError:pass
    return engine.read(path)

def play_pair(first,second,opening,seed,*,limit=LIMIT,visits=VISITS,move_fn=None):
    move_fn=move_fn or mcts.choose
    for first_color in (1,-1):
        board=EMPTY;seen={board};side=1;passes=0;turn=0
        for move in opening:
            result=play(board,move,side,seen)
            if result is None:raise ValueError("固定开局存在非法走法。")
            board=result[0];seen.add(board);side=-side;turn+=1
        rng={1:random.Random(seed),-1:random.Random(seed+1)}
        while turn<limit and passes<2:
            net=first if side==first_color else second
            k,board,_=move_fn(board,side,seen,passes,turn,net,rng[side],
                              simulations=visits,depth=DEPTH,trace=False)
            passes=passes+1 if k==PASS else 0
            seen.add(board);turn+=1;side=-side
        a,b=score(board)
        yield {"color":first_color,"moves":turn,"black":a,"white":b,
               "result":None if passes<2 else ((a>b)-(a<b))*first_color}

def test_models(engine,current,reference,*,progress=None,openings=OPENINGS,limit=LIMIT,visits=VISITS,move_fn=None):
    first=Frozen(engine,current).policy
    second=Frozen(engine,reference).policy
    rows=[]
    for i,opening in enumerate(openings):
        for row in play_pair(first,second,opening,27670+17*i,limit=limit,visits=visits,move_fn=move_fn):
            rows.append(dict(row,opening=i+1))
            if progress:progress(len(rows),2*len(openings))
    return {"suite":SUITE,"version":current["games"],"baseline_version":reference["games"],
            "games":rows,"won":sum(g["result"]==1 for g in rows),"lost":sum(g["result"]==-1 for g in rows),
            "draw":sum(g["result"]==0 for g in rows),"timeout":sum(g["result"] is None for g in rows),
            "visits":visits,"depth":DEPTH,"median_moves":median(g["moves"] for g in rows)}

def run(engine,progress=None):
    current=freeze(engine)
    reference=baseline(engine,current)
    result=test_models(engine,current,reference,progress=progress)
    write_json(engine.data/FOLDER/"最近体检.json",result)
    return result
