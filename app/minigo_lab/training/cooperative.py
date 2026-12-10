"""Cooperative self-play for >64 active games: a few processes share MPS."""
from array import array
from collections import deque
from concurrent.futures import Future
from multiprocessing import get_context
from queue import Empty
from threading import Lock, Thread
from time import monotonic
import math
import os
import random

from minigo_lab.core.board import EMPTY, LIMIT, PASS, score
from minigo_lab.training.workers import live_publisher


class History:
    def __init__(self):
        self.boards={array("b",EMPTY).tobytes()}

    def add(self,board):self.boards.add(array("b",board).tobytes())
    def __contains__(self,board):return array("b",board).tobytes() in self.boards
    def __or__(self,extra):return HistoryView(self,extra)


class HistoryView:
    def __init__(self,history,extra):self.history,self.extra=history,extra
    def __contains__(self,board):return board in self.extra or board in self.history


def play_stream(kind,args,stop,interval,wave_width=1):
    from minigo_lab.training.tactics import prepare_selection, pick_selection
    from minigo_lab.search.teacher import Wave, due, search
    is_gate=kind=="gate"
    if is_gate:
        candidate,opponent,color,seed=args
        writer=None
    else:
        mode,color,seed,path,candidate,champion,gumbel=args
        opponent=champion if mode=="champion" else candidate
        writer=live_publisher(path,interval=interval)
    rng=random.Random(seed)
    trace_rng=random.Random(seed^0xBE4B5219)
    roles={color:candidate,-color:opponent}
    board=EMPTY;seen=History();side=1;passes=0;moves=[]
    samples={(side,teacher):[] for side in (1,-1) for teacher in (False,True)}
    counts=dict.fromkeys(samples,0)
    def packet(role,position,turn_side,prior_pass,options):
        return role,bytes(x+1 for x in position),turn_side,prior_pass,tuple(options)
    def normalize(reply):
        logits,value=reply
        top=max(logits)
        weights=[math.exp(x-top) for x in logits];total=sum(weights)
        return [w/total for w in weights],value
    def infer(role,position,turn_side,prior_pass,options):
        return normalize((yield packet(role,position,turn_side,prior_pass,options)))
    for turn in range(LIMIT):
        if is_gate and stop.is_set():return "cancelled"
        legal,bias,options=prepare_selection(board,side,seen,passes,turn,True,rng)
        teacher=not is_gate and (side==color or opponent==candidate) and due(turn,seed)
        if teacher:
            steps=search(board,side,seen,passes,turn,rng,(legal,bias,options),seed,width=wave_width,gumbel=gumbel)
            response=None
            while True:
                try:request=steps.send(response)
                except StopIteration as done:
                    move,_,record=done.value
                    target=record[-1]
                    break
                if isinstance(request,Wave):
                    replies=yield tuple(packet(roles[side],*item) for item in request.requests)
                    response=tuple(normalize(item) for item in replies)
                else:
                    response=yield from infer(roles[side],*request)
        else:
            probs,value=yield from infer(roles[side],board,side,passes,options)
            move,_=pick_selection(None,value,probs,bias,options,rng)
            target=None
        if not is_gate and (side==color or opponent==candidate):
            bucket=(side,teacher)
            records=samples[bucket]
            limit=12 if teacher else 28
            counts[bucket]+=1
            j=len(records) if len(records)<limit else trace_rng.randrange(counts[bucket])
            if j<limit:
                row=((bytes(x+1 for x in board),side,passes),tuple(options),move,target)
                if j==len(records):records.append(row)
                else:records[j]=row
        board=legal[move]; seen.add(board); moves.append((side,move))
        passes=passes+1 if move==PASS else 0
        done=passes==2 or turn+1==LIMIT
        if writer:writer(board,turn+1,side,move,done)
        if done:break
        side=-side
    points=score(board)
    winner=None if passes!=2 else (1 if points[0]>points[1] else -1 if points[0]<points[1] else 0)
    if is_gate:
        return "timeout" if winner is None else "draw" if winner==0 else "won" if winner==color else "lost"
    rows=[]
    if winner is not None:
        for (side,_),trace in samples.items():
            reward=float(winner*side)
            rows.extend((state,legal,move,reward,reward>0,target) for state,legal,move,target in trace)
    return winner,points,moves,rows,os.getpid()


def shard_main(idx,inbox,outbox,stop,interval,credits,wave_width):
    ready=deque();waiting={}
    def receive(msg):
        if msg is None:return False
        kind,token,payload=msg
        if kind=="score":
            gen=waiting.pop(token)
            success,value=payload
            if success:ready.append((token,gen,value))
            else:
                gen.close()
                outbox.put(("error",idx,token,value))
        else:
            ready.append((token,play_stream(kind,payload,stop,interval,wave_width),None))
        return True
    while True:
        for _ in range(128):
            try:msg=inbox.get_nowait()
            except Empty:break
            if not receive(msg):return
        if not ready or len(waiting)>=credits:
            if not receive(inbox.get()):return
            continue
        token,gen,value=ready.popleft()
        try:
            request=gen.send(value)
            waiting[token]=gen
            outbox.put(("wave" if isinstance(request[0],tuple) else "infer",idx,token,request))
        except StopIteration as exc:
            outbox.put(("done",idx,token,exc.value))
        except Exception as exc:
            outbox.put(("error",idx,token,str(exc)))


class FiberWorkers:
    def __init__(self,n,engine,cpu,*,wave_width=1):
        self.wave_width=wave_width
        self.engine=engine
        self.ctx=get_context("spawn")
        self.stop=self.ctx.Event()
        self.out=self.ctx.Queue()
        count=max(1,min(12,cpu,n))
        self.queues=[self.ctx.Queue() for _ in range(count)]
        self.procs=[]
        self.interval=max(.25,n/400)
        self.lock=Lock()
        self.waiting={}
        self.failed=None
        self.seq=0
        self.closing=False

    def __enter__(self):
        try:
            for i,q in enumerate(self.queues):
                proc=self.ctx.Process(target=shard_main,args=(i,q,self.out,self.stop,self.interval,8,self.wave_width))
                proc.start()
                self.procs.append(proc)
        except BaseException:
            self._shutdown()
            raise
        self.thread=Thread(target=self._serve,daemon=True,name="minigo-cooperative")
        self.thread.start()
        return self

    def _fail(self,message):
        with self.lock:
            self.failed=message
            pending=list(self.waiting.values())
            self.waiting.clear()
        for f in pending:
            if not f.cancelled():f.set_exception(RuntimeError(message))

    def _serve(self):
        check_at=0
        while not self.closing:
            now=monotonic()
            if now>=check_at:
                if any(p.exitcode is not None for p in self.procs) and not self.closing:
                    self._fail("一组训练进程意外退出；已停止本轮，已保存进度不受影响。")
                    return
                check_at=now+.25
            try:msg=self.out.get(timeout=.25)
            except Empty:continue
            if msg is None:return
            kind,idx,token,payload=msg
            if kind in ("infer","wave"):
                self._inference(idx,token,(payload,) if kind=="infer" else payload,kind=="wave")
                continue
            with self.lock:
                f=self.waiting.pop(token,None)
            if f and not f.cancelled():
                if kind=="done":f.set_result(payload)
                else:f.set_exception(RuntimeError(payload))

    def _inference(self,idx,token,requests,wave):
        results=[None]*len(requests)
        errors=[]
        remaining=len(results)
        def report(f,i):
            # All callbacks complete on the single owner inference thread.
            nonlocal remaining
            if self.closing:return
            try:results[i]=f.result()
            except Exception as exc:errors.append(str(exc))
            remaining-=1
            if remaining==0:
                reply=(False,errors[0]) if errors else (True,tuple(results) if wave else results[0])
                self.queues[idx].put(("score",token,reply))
        pending=[]
        for i,(role,board,side,passes,legal) in enumerate(requests):
            f=Future()
            f.add_done_callback(lambda future,i=i:report(future,i))
            pending.append((role,(board,side,passes),f,legal))
        self.engine.submit_inference(pending,wave=wave)

    def _submit(self,kind,args):
        future=Future()
        future.set_running_or_notify_cancel()
        with self.lock:
            if self.failed:
                future.set_exception(RuntimeError(self.failed))
                return future
            token=self.seq
            self.seq+=1
            self.waiting[token]=future
        self.queues[token%len(self.queues)].put((kind,token,args))
        return future

    def submit(self,*args):return self._submit("play",args)
    def submit_eval(self,*args):return self._submit("gate",args)
    def stop_evaluation(self):self.stop.set()

    def _shutdown(self):
        self.closing=True
        for q in self.queues:q.put(None)
        until=monotonic()+3
        for p in self.procs:p.join(timeout=max(0,until-monotonic()))
        for p in self.procs:
            if p.is_alive():p.terminate()
        for p in self.procs:p.join()
        for q in self.queues:
            q.cancel_join_thread()
            q.close()
        self.out.close()

    def __exit__(self,*exc):
        self.closing=True
        self.out.put(None)
        self.thread.join(timeout=3)
        self._shutdown()
