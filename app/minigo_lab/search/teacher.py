"""Bounded search labels for a small subset of self-play moves."""
from dataclasses import dataclass,field
import math
import os
from minigo_lab.core.board import PASS, LIMIT, score
from minigo_lab.search.gumbel_root import RootPlan

try:
    INTERVAL=max(0,int(os.environ.get("MINIGO_TEACH_EVERY","23")))
except ValueError:
    INTERVAL=23
BUDGET=8
DEPTH=3
ADAPTIVE=os.environ.get("MINIGO_TEACH_BUDGET","adaptive")!="fixed"


def due(turn, phase):
    return INTERVAL>0 and turn>=12 and (turn+phase)%INTERVAL==0


class Trail:
    def __init__(self,parent,board):
        self.parent,self.board=parent,board
    def __contains__(self,board):
        return board==self.board or board in self.parent
    def __or__(self,extra):
        # tactical_choices only unions a single trial board into history.
        for board in extra:return Trail(self, board)
        return self


@dataclass
class Node:
    board:tuple
    side:int
    seen:object
    passes:int
    turn:int
    visits:int=0
    total:float=0.
    value:float=0.
    edges:dict=field(default_factory=dict)


def expand(node, rng, root_options=None, *, wide=False):
    from minigo_lab.training.tactics import prepare_selection
    legal,bias,options=root_options or prepare_selection(node.board,node.side,node.seen,node.passes,node.turn,True,rng)
    probabilities,value=yield (node.board,node.side,node.passes,options)
    weights={k:p*math.exp(bias.get(k,0.)) for k,p in zip(options,probabilities)}
    picks=sorted(options,key=weights.__getitem__,reverse=True)[:len(options) if wide else 5]
    if node.passes and PASS in options and PASS not in picks:picks.append(PASS)
    denom=sum(weights[k] for k in picks)
    node.value=float(value)
    node.edges={k:(legal[k],weights[k]/denom if denom else 1/len(picks),None) for k in picks}
    return legal,options,probabilities


def budget(turn,phase,priors,passes):
    if not ADAPTIVE:return BUDGET,DEPTH
    strongest=max(priors,default=1.)
    focus=INTERVAL>0 and (turn+phase)//INTERVAL%3==0
    if focus and (strongest<.52 or passes):
        return 16,4
    return (6,3) if strongest>=.62 and not passes else (8,3)


@dataclass(frozen=True)
class Wave:
    requests:tuple


def search(board,side,seen,passes,turn,rng,root_options,phase=0,*,width=1,gumbel=False,fixed_budget=None):
    root=Node(board,side,seen,passes,turn)
    legal,options,priors=yield from expand(root,rng,root_options,wide=gumbel)
    pri=[edge[1] for edge in root.edges.values()]
    if gumbel:
        ordered=sorted(root.edges,key=lambda p:root.edges[p][1],reverse=True)[:5]
        if passes and PASS in root.edges and PASS not in ordered:ordered.append(PASS)
        pri=[root.edges[p][1] for p in ordered]
        total=sum(pri)
        pri=[w/total for w in pri]
    visits,depth=fixed_budget or budget(turn,phase,pri,passes)
    plan=RootPlan(root.edges,visits,rng) if gumbel else None
    done=0
    while done<visits:
        reserved={}
        pending=set()
        jobs=[]
        for _ in range(min(width,visits-done)):
            node=root; path=[root]
            forced=plan.select(reserved) if plan is not None else None
            if plan is not None and forced is None:break
            for level in range(depth):
                if node.passes==2 or node.turn>=LIMIT or not node.edges:break
                def rank(edge):
                    _,prior,child=edge
                    seen_visits=child.visits if child else 0
                    held=reserved.get(id(child),0) if child else 0
                    q=child.total/seen_visits*node.side*side if seen_visits else 0.
                    return q+1.4*prior*math.sqrt(node.visits+1)/(seen_visits+held+1)-.35*held
                k=forced if level==0 and forced is not None else max(node.edges,key=lambda p:rank(node.edges[p]))
                new,prior,child=node.edges[k]
                if child is None:
                    child=Node(new,-node.side,Trail(node.seen,new),node.passes+1 if k==PASS else 0,node.turn+1)
                    node.edges[k]=(new,prior,child)
                node=child;path.append(node)
                if not node.visits:break
            if id(node) in pending:break
            pending.add(id(node))
            for n in path:reserved[id(n)]=reserved.get(id(n),0)+1
            reply=None;branch=None;result=None
            if node.passes==2:
                a,b=score(node.board)
                result=float(((a>b)-(a<b))*side)
            elif node.turn>=LIMIT:
                result=0.
            elif not node.edges:
                branch=expand(node,rng)
                reply=next(branch)
            jobs.append((node,path,branch,reply,result))
        if not jobs:raise RuntimeError("搜索未能分配预算。")
        reqs=tuple(j[3] for j in jobs if j[3] is not None)
        if len(reqs)>1:
            replies=iter((yield Wave(reqs)))
        elif reqs:
            replies=iter(((yield reqs[0]),))
        else:
            replies=iter(())
        for node,path,branch,_,result in jobs:
            if branch is not None:
                try:branch.send(next(replies))
                except StopIteration:pass
                else:raise RuntimeError("搜索节点请求协议不匹配。")
            if result is None:result=node.value*node.side*side
            for n in path:n.visits+=1;n.total+=result
        done+=len(jobs)
        if plan is not None:plan.done=done
    counts=[root.edges[k][2].visits if k in root.edges and root.edges[k][2] else 0 for k in options]
    total=sum(counts)
    target=tuple(n/total for n in counts)
    # Choose from searched moves, with modest variety only earlier in the game.
    index=(rng.choices(range(len(options)),weights=target)[0] if turn<60 else max(range(len(options)),key=counts.__getitem__)) if plan is None else 0
    if plan is not None:
        index=options.index(plan.winner())
        target=plan.policy(options,root.value)
    return options[index],legal,((board,side,passes),root.value,options,priors,index,target)


def choose(board,side,seen,passes,turn,net,rng,phase=0,*,gumbel=False,fixed_budget=None):
    from minigo_lab.training.tactics import prepare_selection
    task=search(board,side,seen,passes,turn,rng,prepare_selection(board,side,seen,passes,turn,True,rng),phase,gumbel=gumbel,fixed_budget=fixed_budget)
    response=None
    while True:
        try:b,c,p,options=task.send(response)
        except StopIteration as done:return done.value
        _,value,probs=net.forward(b,c,p,options)
        response=(probs,value)


def sample_trace(trace,rng,limit=40):
    if len(trace)<=limit:return trace
    expert=[x for x in trace if x[-1] is not None]
    ordinary=[x for x in trace if x[-1] is None]
    expert=rng.sample(expert,min(len(expert),max(limit//3,limit-len(ordinary))))
    return expert+rng.sample(ordinary,min(len(ordinary),limit-len(expert)))
