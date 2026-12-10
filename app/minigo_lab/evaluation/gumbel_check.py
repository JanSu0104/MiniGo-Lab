"""Small fixed-opening comparison under identical sampling/search budgets."""
import random
from minigo_lab.core.board import EMPTY, LIMIT, PASS, play, score
from minigo_lab.evaluation import strength
from minigo_lab.search import teacher
from minigo_lab.training.tactics import select

def run(engine,progress=None):
    if not teacher.INTERVAL:raise ValueError("搜索老师已关闭，无法对测 Gumbel。")
    base=strength.freeze(engine)
    model=strength.Frozen(engine,base).policy
    games=[]
    for i,opening in enumerate(strength.OPENINGS):
        seed=9031+13*i
        for gumbel_side in (1,-1):
            rng={1:random.Random(seed),-1:random.Random(seed+1)}
            board=EMPTY;seen={board};side=1;passes=0
            for k in opening:
                board=play(board,k,side,seen)[0];seen.add(board);side=-side
            calls={1:0,-1:0}
            for turn in range(len(opening),LIMIT):
                if teacher.due(turn,seed):
                    k,legal,_=teacher.choose(board,side,seen,passes,turn,model,rng[side],seed,gumbel=side==gumbel_side,fixed_budget=(8,3))
                    calls[side]+=1
                else:
                    k,legal,_=select(board,side,seen,passes,turn,model,rng[side])
                board=legal[k];seen.add(board)
                passes=passes+1 if k==PASS else 0
                if passes==2:break
                side=-side
            a,b=score(board)
            result=None if passes<2 else ((a>b)-(a<b))*gumbel_side
            games.append({"color":gumbel_side,"moves":turn+1,"result":result,
                          "gumbel_samples":calls[gumbel_side],"regular_samples":calls[-gumbel_side]})
            if progress:progress(len(games),2*len(strength.OPENINGS))
    report={"version":base["games"],"visits":8,"games":games,"won":sum(g["result"]==1 for g in games),
            "lost":sum(g["result"]==-1 for g in games),"draw":sum(g["result"]==0 for g in games),
            "timeout":sum(g["result"] is None for g in games)}
    strength.write_json(engine.data/strength.FOLDER/"Gumbel换色对测.json",report)
    return report
