"""Offline optional KataGo coaching. Never writes champion or training weights."""
import math
import random
from uuid import uuid4
from statistics import mean
import torch
from torch.nn import functional as F
from minigo_lab.core import endgame
from minigo_lab.evaluation import kata_engine as kata
from minigo_lab.core.board import PASS, play
from minigo_lab.evaluation import strength
from minigo_lab.training.model import cpu_tree, encode

NAME=strength.FOLDER+"/KataGo实验候选"

def useful_game(path):
    moves=endgame.load(path)
    rows=[]
    for t,b,s,passes,seen,k,_ in endgame.positions(moves):
        if t in (32,72,112,152,192,232,272,312) and k!=PASS:
            legal=tuple(p for p,c in enumerate(b) if not c and play(b,p,s,seen) is not None)+(PASS,)
            rows.append((t,(b,s,passes),legal,k))
    return moves,rows

def collect(path, *, visits=64, game=None):
    moves,positions=game if game is not None else useful_game(path)
    if not positions:return []
    turns=sorted({n for t,*_ in positions for n in (t,t+1)})
    rows=kata.analyze([["B" if c==1 else "W",kata.coord(k)] for c,k in moves],turns,visits=visits)
    examples=[]
    for turn,state,legal,actual in positions:
        root=rows[turn]
        unique={}
        for choice in root["choices"]:
            move=kata.point(choice["coord"])
            if move in legal and choice["visits"]>=2:unique.setdefault(move,float(choice["visits"]))
        top=tuple(unique.items())[:3]
        if not top or actual==top[0][0]:continue
        side=state[1]
        loss=(root["lead"]-rows[turn+1]["lead"])*side
        if not math.isfinite(loss) or loss<1.5:continue
        mass=sum(x for _,x in top)
        examples.append((state,legal,tuple((k,w/mass) for k,w in top),loss))
    return examples

def split(paths):
    # Split by complete games, before querying the teacher. Not held out from historical self-play.
    return ([p for i,p in enumerate(paths) if i%3!=0],[p for i,p in enumerate(paths) if i%3==0])

def mask_for(rows):
    x=torch.zeros((len(rows),PASS+1),dtype=torch.bool)
    for i,(_,legal,*_) in enumerate(rows):x[i,list(legal)]=True
    return x

@torch.inference_mode()
def measure(model,rows):
    x=encode([r[0] for r in rows])
    logits,_=model(x)
    p=logits.masked_fill(~mask_for(rows),-1e4).softmax(1)
    masses=[sum(float(p[i,m]) for m,_ in prefs) for i,(_,_,prefs,_) in enumerate(rows)]
    hits=sum(int(p[i].argmax()) in {m for m,_ in prefs} for i,(_,_,prefs,_) in enumerate(rows))
    return {"mass":round(100*mean(masses),2),"hits":hits}

def fit(engine,base,rows):
    model=engine.new_model("cpu")
    model.load_state_dict(base["model"])
    optim=torch.optim.AdamW(model.parameters(),lr=0.00025)
    rng=random.Random(9206)
    for _ in range(5):
        shuffled=rng.sample(rows,len(rows))
        for start in range(0,len(shuffled),16):
            selected=shuffled[start:start+16]
            x=encode([r[0] for r in selected])
            mask=mask_for(selected)
            targets=torch.zeros_like(mask,dtype=torch.float32)
            for i,(_,_,prefs,_) in enumerate(selected):
                for move,weight in prefs:targets[i,move]=weight
            with torch.no_grad():old,old_value=base["_net"](x)
            model.zero_grad(set_to_none=True)
            out,new_value=model(x)
            logp=out.masked_fill(~mask,-1e4).log_softmax(1)
            previous=old.masked_fill(~mask,-1e4).softmax(1)
            loss=-(targets*logp).sum(1).mean()+0.35*F.kl_div(logp,previous,reduction="batchmean")+0.5*F.mse_loss(new_value,old_value)
            if not torch.isfinite(loss):raise ValueError("实验训练出现非有限损失，未保存候选。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
    return model

def run(engine,progress=None,*,count=12,visits=64):
    base=strength.freeze(engine)
    paths=endgame.files(engine.data,count)
    if len(paths)<6:raise ValueError("需要至少 6 份训练棋谱，才能分开教学棋局和验证棋局。")
    train,validation=split(paths)
    sets=[[],[]]; used=[0,0]; done=0
    for i,items in enumerate((train,validation)):
        for path in items:
            try:game=useful_game(path)
            except (OSError,ValueError):examples=[]
            else:examples=collect(path,visits=visits,game=game)
            if examples:sets[i].extend(examples);used[i]+=1
            done+=1
            if progress:progress(done,len(paths))
    # Do not let an identical board occur on both sides of the split.
    coached={x[0][0] for x in sets[0]}
    tests=[x for x in sets[1] if x[0][0] not in coached]
    if len(sets[0])<8 or len(tests)<4:
        raise ValueError(f"本次只找到 {len(sets[0])} 个可教、{len(tests)} 个可验证局面，未保存候选。请积累更多完整棋谱。")
    reference=engine.new_model("cpu")
    reference.load_state_dict(base["model"])
    refined=fit(engine,dict(base,_net=reference),sets[0])
    report={"id":uuid4().hex,"version":base["games"],"training_games":used[0],"validation_games":used[1],
            "train":len(sets[0]),"validation":len(tests),"visits":visits,
            "before":measure(reference,tests),"after":measure(refined,tests)}
    folder=engine.data/strength.FOLDER
    folder.mkdir(parents=True,exist_ok=True)
    ready=dict(base,model=cpu_tree(refined.state_dict()),coach_base=base["model"],coach_report=report)
    engine.write_document(NAME,ready)
    strength.write_json(folder/"KataGo教学报告.json",report)
    return report

def match(engine,progress=None):
    path=engine.path(NAME)
    if not path.is_file():raise ValueError("请先生成一份 KataGo 实验候选。")
    doc=engine.read(path)
    result=strength.test_models(engine,doc,dict(doc,model=doc["coach_base"]),progress=progress)
    result["coach_id"]=doc["coach_report"].get("id")
    strength.write_json(engine.data/strength.FOLDER/"KataGo候选对测.json",result)
    return result
