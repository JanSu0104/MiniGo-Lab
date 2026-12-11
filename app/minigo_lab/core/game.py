"""MiniGo Lab 19×19：神经网络自我对弈、人机对弈和 SGF 棋谱。"""
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
import time
from minigo_lab.core.board import EMPTY, N, PASS, LIMIT, play, score, print_board

COLS = "ABCDEFGHJKLMNOPQRST"


def label(k):
    return "停一手" if k==PASS else f"{COLS[k%N]}{k//N+1}"

def candidates(b,side,seen,turn,rng,*,allow_pass=False,details=None):
    # Every human move is checked directly. Search a random subset for fast self-play.
    empty=[p for p,v in enumerate(b) if not v]
    if len(empty)>18:rng.shuffle(empty)
    from minigo_lab.core.fast_rules import native_candidates
    moves=native_candidates(b,side,seen,empty,18,details)
    if moves is None:
        moves={}
        for p in empty:
            r=play(b,p,side,seen)
            if r is not None:
                moves[p]=r[0]
                if details is not None:details[p]=r[1]
            if len(moves)==18:break
    if allow_pass or not moves or turn>=240:moves[PASS]=b
    return moves

def match(black,white,rng,*,training=False,visible=False,human=False,delay=0.,on_move=None,teacher_phase=None,teacher_side=None,gumbel=False):
    b=EMPTY;seen={b};side=1;passes=0;turns=[];records={1:[],-1:[]}
    if visible:print_board(b)
    for _ in range(LIMIT):
        from minigo_lab.training.tactics import select
        net=black if side==1 else white
        from minigo_lab.search.teacher import choose as teach_move, due
        if training and net is not None and teacher_phase is not None and teacher_side in (None,side) and due(len(turns),teacher_phase):
            k,moves,record=teach_move(b,side,seen,passes,len(turns),net,rng,teacher_phase,gumbel=gumbel)
        else:
            k,moves,record=select(b,side,seen,passes,len(turns),net,rng)
            if training and record is not None:record=(*record,None)
        if training and record is not None:records[side].append(record)
        b=moves[k];seen.add(b);turns.append((side,k))
        passes=passes+1 if k==PASS else 0
        if on_move:on_move(b,len(turns),side,k,passes==2 or len(turns)>=LIMIT)
        if visible:
            player=("你" if side==1 else "AI") if human else ("AI 黑" if side==1 else "AI 白")
            print(f"{len(turns):>3}. {player}：{label(k)}",flush=True)
            print_board(b)
            if delay: time.sleep(delay)
        if passes==2:break
        side=-side
    a,z=score(b)
    return ((1 if a>z else -1 if z>a else 0) if passes==2 else None),(a,z),turns,records





def sgf(folder, result, human, *, training_game=None, dead=(), bundle_token=None):
    winner,(a,z),moves,_=result
    re="Void" if winner is None else "0" if winner==0 else f"{'B' if winner==1 else 'W'}+{abs(a-z):g}"
    reason="C[Move limit reached; no result.]" if winner is None and not bundle_token else ""
    nodes="".join(f";{'B' if side==1 else 'W'}[{'' if k==PASS else chr(97+k%N)+chr(97+k//N)}]" for side,k in moves)
    if dead:
        points="".join(f"[{chr(97+k%N)}{chr(97+k//N)}]" for k in sorted(dead))
        nodes+=f";AE{points}C[Dead stones removed during scoring.]"
    folder.mkdir(parents=True,exist_ok=True)
    name=(f"training-{training_game:08d}" if training_game is not None
          else datetime.now().strftime("%Y%m%d-%H%M%S-%f")+("-play" if human else "-watch"))
    file=folder/(name+".sgf")
    metadata=f"GN[Training #{training_game}]" if training_game is not None else ""
    if bundle_token:metadata+=f"C[B{bundle_token}]"
    payload=f"(;FF[4]GM[1]CA[UTF-8]SZ[19]KM[0.5]{metadata}{reason}PB[{'Human' if human else 'MiniGo AI'}]PW[MiniGo AI]RE[{re}]{nodes})\n"
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",dir=folder,prefix=".sgf-",suffix=".tmp",encoding="utf-8",delete=False) as f:
            tmp=Path(f.name)
            f.write(payload)
        # If checkpointing was interrupted, preserve the pre-existing SGF.
        try:
            file.hardlink_to(tmp)
        except FileExistsError:
            file=folder/(name+"-保留-"+uuid4().hex+".sgf")
            file.hardlink_to(tmp)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return file
