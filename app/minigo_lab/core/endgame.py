"""Conservative endgame features and an audit of native self-play records."""
import re
from statistics import median
from minigo_lab.core.board import EMPTY, NEAR, PASS, LIMIT, group, play, score

MIN_TURN=165
MAX_EMPTY=145
MOVE=re.compile(r";([BW])\[([a-s]{2}|)\]")
TRAIN_NAME=re.compile(r"training-\d{8}\.sgf")

def own_safe_eyes(board,side,points):
    """Only recognize singleton eyes enclosed by one chain with two such eyes."""
    safe=set(); checked=set()
    for k in points:
        if board[k] or any(board[q]!=side for q in NEAR[k]):continue
        origin=NEAR[k][0]
        if origin in checked:continue
        chain,libs=group(board,origin)
        checked.update(chain)
        eyes={p for p in libs if all(q in chain for q in NEAR[p])}
        if len(eyes)>=2:safe.update(eyes)
    return safe

def adjust(board,side,bias,turn,passes,attacks,saves):
    if turn<MIN_TURN or board.count(0)>MAX_EMPTY or PASS not in bias:return bias
    safe=own_safe_eyes(board,side,(k for k in bias if k!=PASS))
    if not safe:return bias
    updated=dict(bias)
    for k in safe.intersection(bias):
        if k not in attacks and k not in saves:updated[k]-=3.0
    # Never infer the entire board is settled from a random shortlist.
    if passes and not attacks and not saves:
        empty={k for k,c in enumerate(board) if not c}
        if empty<=safe|own_safe_eyes(board,side,empty)|own_safe_eyes(board,-side,empty):
            black,white=score(board)
            if (black-white)*side>0:updated[PASS]+=3.5
    return updated

def files(data, count=12, *, low=0, high=None):
    names=sorted((p for p in (data/"棋谱").glob("training-*.sgf")
                  if TRAIN_NAME.fullmatch(p.name) and low<=int(p.stem[9:]) and (high is None or int(p.stem[9:])<=high)),
                 key=lambda p:p.name,reverse=True)
    return names[:count]

def load(path):
    raw=path.read_text(encoding="utf-8")
    if len(raw)>100000 or "SZ[19]" not in raw or "KM[0.5]" not in raw:
        raise ValueError(f"{path.name} 不是可比较的 19 路 MiniGo 棋谱。")
    moves=[(1 if color=="B" else -1, (ord(at[1])-97)*19+ord(at[0])-97 if at else PASS)
           for color,at in MOVE.findall(raw)]
    if not moves or len(moves)>LIMIT or len(moves)!=len(re.findall(r";[BW]\[",raw)):
        raise ValueError(f"{path.name} 走子记录无效。")
    return moves

def positions(moves):
    board=EMPTY;seen={board};side=1;passes=0
    for turn,(color,k) in enumerate(moves):
        if color!=side or passes>=2:raise ValueError("棋谱轮次不一致。")
        result=play(board,k,side,seen) if k!=PASS else (board,None)
        if result is None:raise ValueError(f"棋谱第 {turn+1} 手不合法。")
        new=result[0]
        yield turn,board,side,passes,seen,k,new
        board=new;seen.add(board);side=-side
        passes=passes+1 if k==PASS else 0

def audit(data,paths=None):
    paths=files(data) if paths is None else list(paths)
    if not paths:raise ValueError("没有可复核的自我训练棋谱。")
    report=[];invalid=0
    for path in paths:
        try:
            moves=load(path)
            filled=0; pass_skips=0
            for turn,board,side,passes,_,k,new in positions(moves):
                if turn>=MIN_TURN and k!=PASS:
                    if k in own_safe_eyes(board,side,(k,)):filled+=1
                    if passes:pass_skips+=1
            report.append({"file":path.name,"moves":len(moves),"eyes":filled,
                           "after_pass":pass_skips,"ended":len(moves)>=2 and moves[-1][1]==moves[-2][1]==PASS})
        except (OSError,ValueError):invalid+=1
    if not report:raise ValueError("抽查棋谱均无法重放，未计算收官指标。")
    return {"games":len(report),"invalid":invalid,"ended":sum(r["ended"] for r in report),
            "eyes":sum(r["eyes"] for r in report),"after_pass":sum(r["after_pass"] for r in report),
            "median_moves":median(r["moves"] for r in report),"longest":max(r["moves"] for r in report)}

def training_close(board,side,legal,bias,turn,passes):
    """Encourage matching a late pass when ahead on area with no obvious urgent move."""
    if passes!=1 or turn<280 or PASS not in bias or board.count(0)>120:
        return bias
    # Tactical scores of +1.5 or greater include winning multiple stones.
    if any(v>=1.5 for k,v in bias.items() if k!=PASS):return bias
    a,b=score(board)
    margin=(a-b)*side
    if margin<4:return bias
    visited=set()
    for k,color in enumerate(board):
        if color==side and k not in visited:
            chain,lib=group(board,k)
            visited.update(chain)
            if len(lib)<=1:margin-=2*len(chain)
    if margin<4:return bias
    return dict(bias)|{PASS:bias[PASS]+3.8}
