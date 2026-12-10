"""固定基准、一步战术预判、候选模型和晋级门槛（19×19）。"""
import json,math
from minigo_lab.core import game as ai
from minigo_lab.core import endgame
from minigo_lab.core.fast_rules import endangered
from minigo_lab.core.board import PASS,NEAR,group,group_up_to,play

GATE_EVERY=200
GATE_GAMES=40
GATE_WINS=24


def tactical_choices(board,side,seen,turn,rng,*,allow_pass=False,passes=0, shortlist=None,tactics=None):
    attacks,saves=endangered(board,side)
    if tactics is not None:tactics.extend((attacks,saves))
    details={}
    legal=dict(shortlist) if shortlist is not None else ai.candidates(board,side,seen,turn,rng,allow_pass=allow_pass,details=details)
    for k in attacks.keys()|saves.keys():
        if k in legal:continue
        r=play(board,k,side,seen)
        if r is not None:legal[k]=r[0];details[k]=r[1]
    biases={}
    for k,b in legal.items():
        if k==PASS:
            biases[k]=-3.5 if allow_pass and turn<240 and not passes else -0.75
            continue
        features=details.get(k)
        in_atari=bool(features[3]) if features is not None else len(group_up_to(b,k,2)[1])==1
        capture=attacks.get(k,0)
        rescue=saves.get(k,0) if not in_atari else 0
        # The obvious opponent reply: play the group's only liberty and take it.
        danger=0
        if in_atari:
            own,libs=group_up_to(b,k,2)
            reply=play(b,next(iter(libs)),-side,seen|{b})
            if reply is not None and reply[0][k]==0:danger=len(own)
        biases[k]=0.75*min(capture,4)+0.4*min(rescue,4)-0.85*min(danger,5)
    return legal,endgame.adjust(board,side,biases,turn,passes,attacks,saves)

def late_policy(board,side,legal,bias,turn,passes,tactics=None):
    if PASS not in legal or turn<320 or board.count(0)>115:return bias
    empties={i for i,x in enumerate(board) if not x}
    seen=set()
    own=set()
    for k in empties:
        if k in seen:continue
        region={k}
        stack=[k]
        shore=set()
        while stack:
            for n in NEAR[stack.pop()]:
                c=board[n]
                if c:shore.add(c)
                elif n not in region:region.add(n);stack.append(n)
        seen.update(region)
        # A small pocket bordered only by our stones usually needs no extra stone.
        if shore=={side} and len(region)<=8:own.update(region)
    attack,save=tactics if tactics is not None else endangered(board,side)
    urgent=any(k in legal and (attack.get(k,0)>=2 or save.get(k,0)>=3) for k in attack.keys()|save.keys())
    quiet=0
    changed=dict(bias)
    for k in legal:
        if k==PASS:continue
        if k in own and k not in attack and k not in save:
            changed[k]-=2.4
        elif changed[k]>=-.3:
            quiet+=1
    if not urgent:
        if quiet==0:
            changed[PASS]+=2.5+(.9 if passes else 0)
        elif turn>=500 and len(empties)<=75 and quiet<=3:
            changed[PASS]+=1.7+(.8 if passes else 0)
    return changed

def prepare_selection(board,side,seen,passes,turn,tactical,rng,*,allow_pass=False):
    rules=[] if tactical else None
    if tactical:
        legal,bias=tactical_choices(board,side,seen,turn,rng,allow_pass=allow_pass,passes=passes,tactics=rules)
    else:
        legal=ai.candidates(board,side,seen,turn,rng,allow_pass=allow_pass);bias={}
    if bias and not allow_pass:
        bias=late_policy(board,side,legal,bias,turn,passes,tactics=rules)
        bias=endgame.training_close(board,side,legal,bias,turn,passes)
    return legal,bias,list(legal)


def pick_selection(state,value,probs,bias,options,rng):
    if bias:
        adjusted=[w*math.exp(bias[k]) for k,w in zip(options,probs)]
        total=sum(adjusted)
        probs=[w/total for w in adjusted]
    j=rng.choices(range(len(options)),weights=probs)[0]
    return options[j],(state,value,options,probs,j)


def select(board,side,seen,passes,turn,net,rng,*,allow_pass=False):
    legal,bias,options=prepare_selection(board,side,seen,passes,turn,
                                         net is not None and getattr(net,"tactical",False),
                                         rng,allow_pass=allow_pass)
    if net is None:return rng.choice(options),legal,None
    state,value,probs=net.forward(board,side,passes,options)
    move,record=pick_selection(state,value,probs,bias,options,rng)
    return move,legal,record




def brief(x):
    return f'{x["won"]} 胜 / {x["lost"]} 负 / {x["draw"]} 和 / {x.get("timeout",0)} 超上限'


def previous_gate(data):
    p=data/"last_gate.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
