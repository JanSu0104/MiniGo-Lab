"""Experimental policy/ownership/score multi-task model. Never promotes itself."""
from dataclasses import dataclass
import math
import random
from uuid import uuid4
from statistics import mean
import torch
from torch import nn
from torch.nn import functional as F
from minigo_lab.core import endgame
from minigo_lab.evaluation import kata_engine as kata
from minigo_lab.evaluation import strength
from minigo_lab.core.board import PASS, score as area_score, play
from minigo_lab.training.model import PolicyValue, cpu_tree, encode

NAME=strength.FOLDER+"/KataGo领地目差候选"
REPORT="KataGo领地目差报告.json"
SCORE_SCALE=30.

class MultiTask(PolicyValue):
    def __init__(self):
        super().__init__()
        self.owner=nn.Conv2d(24,1,1)
        self.score_est=nn.Sequential(nn.Linear(24,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,planes):
        x=self.stem(planes).relu()
        x=(x+self.block(x)).relu()
        pooled=x.mean(dim=(2,3))
        return (torch.cat((self.points(x).flatten(1),self.pass_head(pooled)),1),self.value(pooled).flatten().tanh(),
                self.owner(x).flatten(1).tanh(),self.score_est(pooled).flatten())

@dataclass
class Label:
    state:tuple
    legal:tuple
    recommendations:tuple
    ownership:tuple
    lead:float
    area:float

def label(state,legal,row):
    values=row.get("ownership")
    if not isinstance(values,list) or len(values)!=PASS or not all(isinstance(v,(float,int)) and math.isfinite(v) and abs(v)<=1.00001 for v in values):
        raise ValueError("KataGo 没有返回有效的黑方视角领地数据。")
    lead=row["lead"]
    if not math.isfinite(lead) or abs(lead)>PASS+1:raise ValueError("KataGo 目差估计无效。")
    top={}
    for choice in row["choices"]:
        k=kata.point(choice["coord"])
        if k in legal and choice["visits"]>0:top.setdefault(k,choice["visits"])
        if len(top)>=3:break
    total=sum(top.values())
    if not total:return None
    side=state[1]
    a,b=area_score(state[0])
    return Label(state,legal,tuple((k,v/total) for k,v in top.items()),tuple(side*v for v in values),side*lead,side*(a-b))

def from_game(path,visits):
    moves=endgame.load(path)
    picks=[]
    for t,b,s,passes,seen,k,_ in endgame.positions(moves):
        if t in (40,81,120,161,200,241,280) and k!=PASS:
            legal=tuple(p for p,c in enumerate(b) if not c and play(b,p,s,seen) is not None)+(PASS,)
            picks.append((t,(b,s,passes),legal))
    if not picks:return []
    replies=kata.analyze([["B" if c==1 else "W",kata.coord(k)] for c,k in moves],
                         [t for t,*_ in picks],visits=visits,ownership=True)
    return [v for t,s,legal in picks if (v:=label(s,legal,replies[t])) is not None]

def batch(rows):
    x=encode([r.state for r in rows])
    mask=torch.zeros((len(rows),PASS+1),dtype=torch.bool)
    targets=torch.zeros_like(mask,dtype=torch.float32)
    for i,r in enumerate(rows):
        mask[i,list(r.legal)]=True
        for k,w in r.recommendations:targets[i,k]=w
    return x,mask,targets,torch.tensor([r.ownership for r in rows],dtype=torch.float32),torch.tensor([r.lead for r in rows],dtype=torch.float32),torch.tensor([r.area for r in rows],dtype=torch.float32)

def fit(engine,base,train,test):
    teacher=engine.new_model("cpu")
    teacher.load_state_dict(base["model"])
    keys=set(base["model"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40361)
        student=MultiTask()
    missing,extra=student.load_state_dict(base["model"],strict=False)
    if extra or set(missing)!=(set(student.state_dict())-keys):raise ValueError("旧模型与领地实验无法兼容。")
    optimizer=torch.optim.AdamW(student.parameters(),lr=.0009)
    rng=random.Random(6312)
    for _ in range(16):
        rows=rng.sample(train,len(train))
        for start in range(0,len(rows),16):
            x,mask,target,ownership,lead,area=batch(rows[start:start+16])
            with torch.no_grad():old_policy,old_value=teacher(x)
            policy,value,owner,delta=student(x)
            logp=policy.masked_fill(~mask,-1e4).log_softmax(1)
            old=old_policy.masked_fill(~mask,-1e4).softmax(1)
            loss=(F.smooth_l1_loss(delta,(lead-area)/SCORE_SCALE)+.8*F.mse_loss(owner,ownership)
                  -.4*(target*logp).sum(1).mean()+.45*F.kl_div(logp,old,reduction="batchmean")+.4*F.mse_loss(value,old_value))
            if not torch.isfinite(loss):raise ValueError("领地教学损失异常，未保存候选。")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(),2)
            optimizer.step()
    x,mask,_,ownership,lead,area=batch(test)
    with torch.inference_mode():
        old_policy,_=teacher(x)
        policy,_,owner,delta=student(x)
        area_mae=(area-lead).abs().mean().item()
        lead_mae=(area+delta*SCORE_SCALE-lead).abs().mean().item()
        owner_mae=(owner-ownership).abs().mean().item()
        owner_zero=ownership.abs().mean().item()
        def hit(p):
            moves=p.masked_fill(~mask,-1e4).argmax(1).tolist()
            return sum(m in dict(row.recommendations) for row,m in zip(test,moves))
        result={"area_mae":round(area_mae,2),"lead_mae":round(lead_mae,2),
                "ownership_mae":round(owner_mae,3),"ownership_neutral":round(owner_zero,3),
                "policy_before":hit(old_policy),"policy_after":hit(policy)}
    weights=cpu_tree(student.state_dict())
    return {k:v for k,v in weights.items() if k in keys},{k:v for k,v in weights.items() if k not in keys},result

def run(engine,progress=None,*,count=10,visits=48):
    base=strength.freeze(engine)
    files=endgame.files(engine.data,count)
    if len(files)<6:raise ValueError("至少需要六份训练棋谱，才能分开教学棋局和验证棋局。")
    train=[];test=[]
    for i,p in enumerate(files):
        rows=from_game(p,visits)
        (test if i%3==0 else train).extend(rows)
        if progress:progress(i+1,len(files))
    known={x.state[0] for x in train}
    test=[r for r in test if r.state[0] not in known]
    if len(train)<12 or len(test)<6:raise ValueError("可教学局面不足，没有写入实验模型。")
    main,aux,metrics=fit(engine,base,train,test)
    report=dict(metrics,id=uuid4().hex,version=base["games"],train=len(train),validation=len(test),visits=visits)
    folder=engine.data/strength.FOLDER
    folder.mkdir(parents=True,exist_ok=True)
    engine.write_document(NAME,dict(base,model=main,auxiliary=aux,coach_base=base["model"],territory_report=report,score_head="area_residual_v1"))
    strength.write_json(folder/REPORT,report)
    return report
