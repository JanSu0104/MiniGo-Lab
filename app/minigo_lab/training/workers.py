"""Lightweight CPU workers that send neural inference to one GPU owner."""
from concurrent.futures import ProcessPoolExecutor, Future
from multiprocessing import get_context
from multiprocessing.connection import wait
from array import array
from struct import Struct, error as StructError
from minigo_lab.core.board import PASS
from threading import Thread
import math
import os
import random
from pathlib import Path
from time import monotonic
import json

from minigo_lab.core import game as ai
from minigo_lab.search.teacher import sample_trace

# One direct duplex pipe per worker; no queue-feeder thread per move.
_ROLES=("trial","champion","challenger","benchmark","baseline")
_ROLE_IDS={name:i for i,name in enumerate(_ROLES)}
_HEADER=Struct("=IbB")

def wire_role(name):
    return _ROLE_IDS[name] if name in _ROLE_IDS else len(_ROLES)+int(name.split(":")[1])

def model_role(code):
    return _ROLES[code] if code<len(_ROLES) else f"lane:{code-len(_ROLES)}"
_worker_pipe=_eval_stop=None

def init_worker(tags, children, eval_stop):
    global _worker_pipe,_eval_stop
    index=tags.get(timeout=30)
    _worker_pipe=children[index]
    _eval_stop=eval_stop
    for i,child in enumerate(children):
        if i!=index:child.close()

class RemotePolicy:
    tactical = True

    def __init__(self, role):
        self.role = role

    def forward(self, b, side, passes, legal):
        state = (b, side, passes)
        # 361 bytes instead of a pickled tuple plus 361 Python objects.
        packet=_HEADER.pack(wire_role(self.role),side,passes)+bytes(v+1 for v in b)+array("H",legal).tobytes()
        _worker_pipe.send_bytes(packet)
        if not _worker_pipe.poll(60):
            raise TimeoutError("等待本机模型评分超时。")
        response=_worker_pipe.recv_bytes()
        if response[:1]!=b"\x00":
            raise RuntimeError(response[1:].decode("utf-8",errors="replace"))
        scores=array("f")
        scores.frombytes(response[1:])
        if len(scores)!=len(legal)+1:
            raise RuntimeError("模型回复长度不匹配，未继续该局。")
        value,logits=scores[0],scores[1:]
        # Logits are only needed at the locally determined legal moves.
        top = max(logits)
        exp = [math.exp(x-top) for x in logits]
        denom = sum(exp)
        return state, value, [w/denom for w in exp]

def live_publisher(path, clock=monotonic, interval=.25):
    """The live board is expendable; SGF and the final board are not."""
    path=Path(path)
    next_frame=0.0

    def publish(board,n,color,move,done):
        nonlocal next_frame
        now=clock()
        if n!=1 and not done and now<next_frame:
            return
        next_frame=now+interval
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps({"board":"".join(str(v+2) if v else "0" for v in board),
                                    "moves":n,"last":move,"done":done,"pid":os.getpid()}),encoding="utf-8")
        temp.replace(path)
    return publish


def play_game(mode, side, seed, live_file, candidate_role="trial", opponent_role=None,gumbel=False):
    rng = random.Random(seed)
    candidate = RemotePolicy(candidate_role)
    opponent = RemotePolicy(opponent_role or "champion") if mode == "champion" else candidate
    path = Path(live_file)

    publish=live_publisher(path)

    black,white = (candidate,opponent) if side == 1 else (opponent,candidate)
    win,scores,moves,records = ai.match(black,white,rng,training=True,on_move=publish,teacher_phase=seed,teacher_side=None if opponent is candidate else side,gumbel=gumbel)
    samples = []
    if win is not None:
        for color in (1,-1):
            if color != side and opponent is not candidate:
                continue
            trace=sample_trace(records[color],rng)
            for state,_,legal,_,j,target in trace:
                reward = float(win*color)
                samples.append((state,tuple(legal),legal[j],reward,reward>0,target))
    return win,scores,moves,samples,os.getpid()

class _StopEvaluation(Exception):
    pass

def evaluate_game(candidate, opponent, color, seed):
    def check(*_):
        if _eval_stop.is_set():raise _StopEvaluation()
    left,right=RemotePolicy(candidate),RemotePolicy(opponent)
    black,white=(left,right) if color==1 else (right,left)
    try:
        check()
        winner=ai.match(black,white,random.Random(seed),on_move=check)[0]
    except _StopEvaluation:
        return "cancelled"
    return "timeout" if winner is None else "draw" if winner==0 else "won" if winner==color else "lost"

class Workers:
    def __init__(self, n, engine):
        self.engine = engine
        ctx = get_context("spawn")
        self.eval_stop = ctx.Event()
        self.tags=ctx.Queue()
        links=[ctx.Pipe() for _ in range(n)]
        self.parents=tuple(a for a,_ in links)
        self.children=tuple(b for _,b in links)
        self.control_r,self.control_w=ctx.Pipe(duplex=False)
        for i in range(n):
            self.tags.put(i)
        self.pool=ProcessPoolExecutor(max_workers=n,mp_context=ctx,initializer=init_worker,
                                      initargs=(self.tags,self.children,self.eval_stop))
        self.bridge=Thread(target=self._serve,daemon=True,name="minigo-mps-dispatch")
        self.bridge.start()

    def _serve(self):
        sockets=[self.control_r,*self.parents]
        while True:
            for channel in wait(sockets):
                if channel is self.control_r:
                    return
                try:
                    packet=channel.recv_bytes(maxlength=_HEADER.size+PASS+2*(PASS+1))
                except (EOFError,OSError):
                    sockets.remove(channel)
                    continue
                try:
                    role,side,passes=_HEADER.unpack_from(packet)
                    offset=_HEADER.size
                    packed=packet[offset:offset+PASS]
                    legal=array("H")
                    legal.frombytes(packet[offset+PASS:])
                    if len(packed)!=PASS or not legal:
                        raise ValueError("评分请求格式错误。")
                except (ValueError,IndexError,StructError) as exc:
                    try:channel.send_bytes(b"\x01"+str(exc).encode())
                    except (OSError,EOFError):pass
                    continue
                result=Future()
                def deliver(f, channel=channel):
                    try:
                        logits,value=f.result()
                        payload=b"\x00"+array("f",[value,*logits]).tobytes()
                    except Exception as exc:
                        payload=b"\x01"+str(exc).encode()
                    try:channel.send_bytes(payload)
                    except (OSError,EOFError):pass
                result.add_done_callback(deliver)
                self.engine.submit_inference([(model_role(role),(packed,side,passes),result,tuple(legal))])

    def submit(self,*args):
        return self.pool.submit(play_game,*args)

    def submit_eval(self,*args):
        return self.pool.submit(evaluate_game,*args)

    def stop_evaluation(self):
        self.eval_stop.set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.pool.shutdown(wait=True,cancel_futures=True)
        finally:
            self.control_w.send_bytes(b"stop")
            self.bridge.join()
            for channel in (self.control_r,self.control_w,*self.parents,*self.children):
                channel.close()
            self.tags.close()
            self.tags.join_thread()
