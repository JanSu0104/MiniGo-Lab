"""Bounded policy-guided MCTS for interactive 19×19 play only."""
from dataclasses import dataclass,field
import math
from minigo_lab.core.board import PASS,LIMIT,group,score,play
from minigo_lab.training.tactics import tactical_choices

SIMS=48
DEPTH=6
EXPLORATION=1.5

@dataclass
class Node:
    board:tuple
    side:int
    seen:set
    passes:int
    turn:int
    prior:float=1.
    visits:int=0
    value:float=0.
    edges:dict=field(default_factory=dict)

def estimate(board,side,turn,finished=False):
    a,b=score(board) if finished or turn>=180 else (0.,0.)
    if finished:return ((a>b)-(a<b))*side
    material=0.;seen=set()
    for pos,c in enumerate(board):
        if not c or pos in seen:continue
        stones,lib=group(board,pos);seen.update(stones)
        # Loose stones that can be captured should not count as fully secure.
        factor=0.25 if len(lib)==1 else 0.75 if len(lib)==2 else 1.
        material+=c*len(stones)*factor
    return math.tanh(side*(material+(a-b)*0.12)/7.)

def expand(n,net,rng,*,rank_all=False):
    if rank_all:
        all_legal={PASS:n.board}
        for p,c in enumerate(n.board):
            if not c and (move:=play(n.board,p,n.side,n.seen)) is not None:
                all_legal[p]=move[0]
        all_points=list(all_legal)
        _,_,probs=net.forward(n.board,n.side,n.passes,all_points)
        priors=dict(zip(all_points,probs))
        ranked=sorted((p for p in all_points if p!=PASS),key=priors.__getitem__,reverse=True)
        # Keep varied probes rather than replacing every candidate with clustered policy picks.
        chosen=[]
        for point in ranked:
            if all(abs(point%19-q%19)+abs(point//19-q//19)>=3 for q in chosen):
                chosen.append(point)
                if len(chosen)==6:break
        other=[p for p in ranked if p not in chosen]
        picked=chosen+rng.sample(other,min(18-len(chosen),len(other)))+[PASS]
        legal,bias=tactical_choices(n.board,n.side,n.seen,n.turn,rng,allow_pass=True,
                                    passes=n.passes,shortlist={p:all_legal[p] for p in picked})
        weights=[priors[k]*math.exp(bias[k]) for k in legal]
        legal_total=len(all_points)
    else:
        legal,bias=tactical_choices(n.board,n.side,n.seen,n.turn,rng,allow_pass=True,passes=n.passes)
        _,_,p=net.forward(n.board,n.side,n.passes,list(legal))
        weights=[x*math.exp(bias[k]) for k,x in zip(legal,p)]
        legal_total=0
    norm=sum(weights)
    n.edges={k:(legal[k],w/norm,None) for k,w in zip(legal,weights)}
    return legal_total


def legal_count(board,side,seen):
    # Passing is always legal; include it in the counts beside the animation.
    return 1+sum(not c and play(board,k,side,seen) is not None for k,c in enumerate(board))

def choose(board,side,seen,passes,turn,net,rng,simulations=SIMS,depth=DEPTH,*,rank_all=False,trace=True):
    root=Node(board,side,set(seen),passes,turn)
    root_legal=expand(root,net,rng,rank_all=rank_all)
    routes={}
    for _ in range(simulations):
        n=root; path=[root]; moves=[]
        for _ in range(depth):
            if n.passes==2 or n.turn>=LIMIT:break
            if not n.edges:
                expand(n,net,rng)
                break
            def rank(edge):
                _,prior,child=edge
                count=child.visits if child else 0
                q=child.value/count*n.side*side if count else 0.
                return q+EXPLORATION*prior*math.sqrt(n.visits+1)/(1+count)
            k=max(n.edges,key=lambda k:rank(n.edges[k]))
            next_board,prior,child=n.edges[k]
            if child is None:
                child=Node(next_board,-n.side,n.seen|{next_board},n.passes+1 if k==PASS else 0,n.turn+1,prior)
                n.edges[k]=(next_board,prior,child)
            n=child;path.append(n);moves.append(k)
            if n.visits==0:break
        if moves:routes[tuple(moves)]=(routes.get(tuple(moves),0)+1)
        if n.turn>=LIMIT and n.passes<2:
            value=0.
        elif n.passes==2 or not hasattr(net,"position_value"):
            value=estimate(n.board,side,n.turn,n.passes==2)
        else:
            value=net.position_value(n.board,n.side,n.passes)*n.side*side
        for node in path:node.visits+=1;node.value+=value
    def final_rank(k):
        _,prior,child=root.edges[k]
        return (child.visits if child else 0, prior)
    k=max(root.edges,key=final_rank)
    b,_,selected=root.edges[k]
    if not trace:return k,b,{}
    ordered=sorted(routes,key=lambda route:(len(route),routes[route]),reverse=True)
    by_root={}
    for route in ordered:by_root.setdefault(route[0],route)
    examples=list(by_root.values())
    if k in by_root:
        examples=[route for route in examples if route[0]!=k][:4]+[by_root[k]]
    occupied=sum(len(seq)>1 and seq[0]==k for seq in routes)
    reply_routes={seq[1] for seq in routes if len(seq)>1 and seq[0]==k}
    return k,b,{"simulations":root.visits,"depth_limit":depth,"candidates":len(root.edges),
                "visits":selected.visits if selected else 0,"legal":root_legal or legal_count(board,side,seen),
                "next_legal":0 if selected and (selected.passes==2 or selected.turn>=LIMIT) else legal_count(b,-side,seen|{b}),
                "distinct":len(routes),"traced_starts":len(by_root),"traced_replies":len(reply_routes),
                "examples":[list(seq) for seq in examples[:5]],"chosen":k}
