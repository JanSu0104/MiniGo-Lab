"""Rolling self-play and parallel, ordered qualification."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
from pathlib import Path
from threading import Event
from time import monotonic
from minigo_lab.training.persistence import save_bundle, recover_pending
import json
import os
import random
import resource

from minigo_lab.core import game as ai
from minigo_lab.search.teacher import sample_trace
from minigo_lab.training import tactics as v2
from minigo_lab.training.model import Adapter, Sample
from minigo_lab.training.workers import Workers, live_publisher

MODES=(1,2,4,8,12,16,20,24,32,48,54,64)


def worker_manager(n,engine,cpu,*,cooperative=False,wave_width=1):
    """Match the inherited desktop descriptor limit, not the developer shell."""
    if not cooperative:
        needed=6*n+96
        soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft!=resource.RLIM_INFINITY and soft<needed:
            target=1024 if hard==resource.RLIM_INFINITY else min(hard,1024)
            if target>=needed:
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE,(target,hard))
                    soft,_=resource.getrlimit(resource.RLIMIT_NOFILE)
                except (OSError,ValueError):
                    pass
        if soft==resource.RLIM_INFINITY or soft>=needed:
            return Workers(n,engine)
    from minigo_lab.training.cooperative import FiberWorkers
    return FiberWorkers(n,engine,cpu,wave_width=wave_width)

def gate_width(workers, cpu, waiting, *, use_mps, process):
    if not process:return 1
    cap=min(12,cpu*3//2) if use_mps and workers>=32 and waiting>=2 else min(8,cpu)
    return min(v2.GATE_GAMES,max(1,cap),max(2,workers//2))


def dump(path, payload):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)

def previous_gate(data):
    return v2.previous_gate(data)

def game(engine, old, side, seed, path, candidate_role="trial",gumbel=False):
    rng=random.Random(seed)
    candidate=Adapter(engine,candidate_role)
    opponent=old or candidate
    live=live_publisher(path)
    black,white=(candidate,opponent) if side==1 else (opponent,candidate)
    win,scores,moves,records=ai.match(black,white,rng,training=True,on_move=live,teacher_phase=seed,teacher_side=None if old is None else side,gumbel=gumbel)
    samples=[]
    if win is not None:
        for color in (1,-1):
            if color!=side and old is not None:continue
            trace=sample_trace(records[color],rng)
            for state,_,legal,_,j,target in trace:
                reward=float(win*color)
                samples.append(Sample(state,tuple(legal),legal[j],reward,reward>0,target))
    return win,scores,moves,samples,os.getpid()

class CancelledGate(Exception):
    pass

def eval_local(engine, candidate, opponent, color, seed, cancelled):
    def check(*_):
        if cancelled():raise CancelledGate()
    a,b=Adapter(engine,candidate),Adapter(engine,opponent)
    black,white=(a,b) if color==1 else (b,a)
    try:
        check()
        win=ai.match(black,white,random.Random(seed),on_move=check)[0]
    except CancelledGate:
        return "cancelled"
    return result_for(win,color)

def result_for(win,color):
    return "timeout" if win is None else "draw" if win==0 else "won" if win==color else "lost"

def eval_args(i, seed):
    # Both colors are tested from the same random stream for each pairing.
    return (1 if i%2==0 else -1, seed+7919*(i//2))

def run(engine,workers,rng,live_dir,active,on_dispatch,on_result,on_gate,reserve,on_finished):
    data=engine.data
    last=max(engine.champion_version,(previous_gate(data) or {}).get("version",0))
    queued=deque((int(p.stem.split("-")[1]),p) for p in sorted(data.glob("qualification-*.pt"))
                 if p.stem.split("-")[1].isdigit() and int(p.stem.split("-")[1])>last)
    target=max([last]+[v for v,_ in queued])+v2.GATE_EVERY
    serial=engine.games
    games={}
    replay=[]
    bank=list(getattr(engine,"rescue_bank",()))
    exposure={id(sample):0 for sample in bank}
    pending=deque()
    ready=deque()
    stalled=set()
    learner=writer=None
    game_no=engine.games
    latest_doc=None
    cohort_size=max(24,workers*2)
    sid=0
    snapshots={}
    trial_role=champ_role=None
    gate=None
    stop_gate=Event()
    process=engine.workers_mode=="process"
    cpu=os.cpu_count() or 1
    def widths(waiting):
        return gate_width(workers,cpu,waiting,use_mps=engine.device=="mps",process=process)
    gate_capacity=widths(2)
    engine.configure_batching(workers+gate_capacity)
    use_gumbel=getattr(engine,"gumbel",False)
    mode=getattr(engine,"wave_setting",os.environ.get("MINIGO_MCTS_BATCH","off"))
    enable_wave=engine.device=="mps" and workers>=32 and mode=="on"
    engine.current_wave_width=3 if enable_wave and process else 1
    if process:
        manager=worker_manager(workers+gate_capacity,engine,cpu,cooperative=workers>64 or enable_wave,wave_width=engine.current_wave_width)
    else:
        manager=ThreadPoolExecutor(max_workers=workers+gate_capacity,thread_name_prefix="minigo")
    with manager as pool, ThreadPoolExecutor(max_workers=1) as learn_pool, ThreadPoolExecutor(max_workers=1) as disk_pool:
        def snapshot(net):
            nonlocal sid
            sid+=1
            key=f"lane:{sid}"
            with engine.lock:engine.models[key]=net
            snapshots[key]=0
            return key

        def prune():
            for k,n in list(snapshots.items()):
                if n==0 and k not in (trial_role,champ_role):
                    with engine.lock:engine.models.pop(k,None)
                    snapshots.pop(k)

        trial_role=snapshot(engine.preview)
        champ_role=snapshot(engine.champion)

        def learn_batch(items,end):
            valid=0
            for _,samples in items:
                if samples:
                    replay.extend(samples)
                    valid+=1
            if valid:
                if len(replay)>4096:del replay[:-4096]
                br=random.Random(499+end)
                for _ in range((valid+1)//2):
                    batch=br.sample(replay,min(256,len(replay)))
                    if bank and engine.updates%4==0:
                        from minigo_lab.evaluation.rescue_curriculum import mix
                        available=[sample for sample in bank if exposure[id(sample)]<24]
                        batch=mix(batch,available,br)
                        for sample in batch:
                            if not sample.learn_value:exposure[id(sample)]+=1
                    engine.train(batch)
            return engine.document(engine.trial,end,optimizer=True)

        def queue_learning(force=False):
            nonlocal learner
            if learner or not pending or ready:return
            if len(pending)<4 and not force and monotonic()-pending[0][0]<.20:return
            items=[]
            while pending and len(items)<4:
                _,record,samples=pending.popleft()
                items.append((record,samples))
                if record["version"]%v2.GATE_EVERY==0:break
            end=items[-1][0]["version"]
            learner=(learn_pool.submit(learn_batch,items,end),items,end%v2.GATE_EVERY==0)

        def queue_write():
            nonlocal writer
            if writer or not ready:return
            doc,records,boundary=ready.popleft()
            def save():
                started=monotonic()
                result=save_bundle(engine,doc,records,boundary)
                engine.save_seconds+=monotonic()-started
                engine.save_count+=1
                return result
            writer=(disk_pool.submit(save),doc["games"],boundary)

        def publish(doc,force=False):
            nonlocal trial_role
            if not force and doc["games"]-engine.preview_version<cohort_size:return
            if doc["updates"]==getattr(engine,"preview_updates",None):return
            updated=engine.new_model()
            updated.load_state_dict(doc["model"])
            with engine.lock:
                engine.preview=updated
                engine.preview_version=doc["games"]
                engine.preview_updates=doc["updates"]
                engine.models["trial"]=updated
            trial_role=snapshot(updated)
            prune()
        def submit(lane):
            def launch():
                nonlocal serial
                serial+=1
                path=Path(live_dir)/f"lane-{lane}-{serial}.json"
                opponent="champion" if serial%2==0 else "self"
                side,seed=1 if serial%4<2 else -1,rng.getrandbits(64)
                if process:
                    f=pool.submit(opponent,side,seed,str(path),trial_role,champ_role,use_gumbel)
                else:
                    f=pool.submit(game,engine,Adapter(engine,champ_role) if opponent=="champion" else None,side,seed,path,trial_role,use_gumbel)
                keys=(trial_role,champ_role) if opponent=="champion" else (trial_role,)
                for key in keys:snapshots[key]+=1
                games[f]=(lane,serial,keys)
                on_dispatch(lane,serial,path)
            reserve(launch)

        def stop_evaluation():
            stop_gate.set()
            if process:pool.stop_evaluation()
            if gate:
                for f in gate["tasks"]:f.cancel()

        def fill_gate():
            def launch():
                while gate["sent"]<v2.GATE_GAMES and len(gate["tasks"])<gate["lanes"]:
                    color,seed=eval_args(gate["sent"],1930+gate["version"])
                    if process:
                        f=pool.submit_eval("challenger","champion",color,seed)
                    else:
                        f=pool.submit(eval_local,engine,"challenger","champion",color,seed,stop_gate.is_set)
                    gate["tasks"].add(f)
                    gate["sent"]+=1
            if gate and not stop_gate.is_set():reserve(launch)

        def start_gate():
            def launch():
                nonlocal gate
                version,path=queued.popleft()
                net=engine.new_model()
                net.load_state_dict(engine.read(path)["model"])
                with engine.lock:engine.models["challenger"]=net
                gate={"version":version,"path":path,"model":net,"tasks":set(),"sent":0,"lanes":widths(len(queued)),
                      "report":dict(won=0,lost=0,draw=0,timeout=0,games=v2.GATE_GAMES)}
                on_gate(version,0,gate["lanes"],len(queued))
            if gate is None and queued and not stop_gate.is_set():
                reserve(launch)
                fill_gate()

        def queue_gate():
            nonlocal target
            if engine.games<target:return
            name=f"qualification-{engine.games:08d}"
            engine.save(name,engine.trial,engine.games)
            queued.append((engine.games,engine.path(name)))
            target=engine.games+v2.GATE_EVERY

        def finish_gate():
            nonlocal gate,champ_role
            version,net,report=gate["version"],gate["model"],gate["report"]
            if report["won"]+report["lost"]+report["draw"]+report["timeout"]==v2.GATE_GAMES:
                promoted=report["won"]>=v2.GATE_WINS
                if promoted:
                    engine.save("champion",net,version)
                    with engine.lock:
                        engine.champion=net
                        engine.models["champion"]=net
                        engine.champion_version=version
                    champ_role=snapshot(net)
                    prune()
                dump(data/"last_gate.json",{"version":version,"result":v2.brief(report),"promoted":promoted})
                gate["path"].unlink()
            with engine.lock:engine.models.pop("challenger",None)
            gate=None
            on_gate(None,None,widths(len(queued)),len(queued))

        try:
            queue_gate()
            for lane in range(workers):submit(lane)
            start_gate()
            while games or gate or pending or learner or writer or ready:
                if not active():stop_evaluation()
                queue_learning(force=not active() or not games)
                queue_write()
                current=set(games)
                if learner:current.add(learner[0])
                if writer:current.add(writer[0])
                if gate:current.update(gate["tasks"])
                finished,_=wait(current,timeout=.25,return_when=FIRST_COMPLETED)
                if writer and writer[0] in finished:
                    future,version,boundary=writer
                    finished.remove(future)
                    records=future.result()
                    engine.games=version
                    if boundary and version>=target:
                        queued.append((version,engine.path(f"qualification-{version:08d}")))
                        target=version+v2.GATE_EVERY
                    for record in records:on_result(record["lane"],record)
                    writer=None
                    queue_write()
                    start_gate()
                if learner and learner[0] in finished:
                    future,items,boundary=learner
                    finished.remove(future)
                    doc=future.result()
                    latest_doc=doc
                    publish(doc)
                    ready.append((doc,[row for row,_ in items],boundary))
                    learner=None
                    queue_write()
                if gate:
                    completed=gate["tasks"]&finished
                    finished-=completed
                    for f in completed:
                        gate["tasks"].remove(f)
                        outcome="cancelled" if f.cancelled() else f.result()
                        if outcome!="cancelled":gate["report"][outcome]+=1
                    if completed:
                        done=sum(gate["report"][r] for r in ("won","lost","draw","timeout"))
                        on_gate(gate["version"],done,gate["lanes"],len(queued))
                    fill_gate()
                    if not gate["tasks"]:
                        finish_gate()
                        start_gate()
                for f in sorted(finished,key=lambda f:games[f][1]):
                    lane,tag,keys=games.pop(f)
                    win,scores,moves,samples,pid=f.result()
                    for key in keys:snapshots[key]-=1
                    prune()
                    if process:samples=[Sample(*entry) for entry in samples]
                    game_no+=1
                    record=dict(version=game_no,game_id=tag,winner=win,score=scores,moves=moves,pid=pid,lane=lane)
                    pending.append((monotonic(),record,samples))
                    on_finished(lane,tag)
                    if len(pending)<max(8,workers*2):submit(lane)
                    else:stalled.add(lane)
                if active() and len(pending)<max(8,workers):
                    for lane in sorted(stalled):submit(lane)
                    stalled.clear()
            if latest_doc is not None:publish(latest_doc,force=True)
            result_total=engine.games
        finally:
            stop_evaluation()
    with engine.lock:
        for key in snapshots:engine.models.pop(key,None)
    return result_total

def evaluate(engine):
    model=engine.new_model()
    with engine.lock:
        model.load_state_dict(engine.trial.state_dict())
        engine.models.update(benchmark=model,baseline=engine.new_model())
    try:
        def contest(opponent,seed):
            counts=dict(won=0,lost=0,draw=0,timeout=0,games=12)
            if engine.workers_mode=="process":
                n=min(8,os.cpu_count() or 1)
                engine.configure_batching(n)
                with worker_manager(n,engine,os.cpu_count() or 1) as pool:
                    jobs=[pool.submit_eval("benchmark",opponent,*eval_args(i,seed)) for i in range(12)]
                    for f in jobs:counts[f.result()]+=1
            else:
                for i in range(12):counts[eval_local(engine,"benchmark",opponent,*eval_args(i,seed),lambda:False)]+=1
            return v2.brief(counts)
        return {"version":engine.games,"baseline_version":engine.champion_version,
                "baseline":contest("champion",71619),"initial":contest("baseline",701)}
    finally:
        with engine.lock:
            engine.models.pop("benchmark",None)
            engine.models.pop("baseline",None)
