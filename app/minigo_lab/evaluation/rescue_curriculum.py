"""Small, conservative rescue-of-atari curriculum with immutable holdout."""
from hashlib import blake2b
import math
import random
from uuid import uuid4

from minigo_lab.core import endgame
from minigo_lab.evaluation import kata_engine as kata
from minigo_lab.core.board import PASS, NEAR, group, play
from minigo_lab.core import game as ai
from minigo_lab.evaluation import strength
from minigo_lab.training.symmetry import INVERSE

FOLDER="错题库"
BANK="漏救棋.json"
REPORT="验证报告.json"
VISITS=(24,48)
MIN_GAIN=1.5
MAX_BOOK=32
SCHEMA=1

def key(state):
    b,s,p=state
    norm=bytes((c*s)+1 for c in b)
    return blake2b(min(bytes(norm[i] for i in perm) for perm in INVERSE)+bytes([bool(p)]),digest_size=16).hexdigest()

def candidates(board,side,seen,missed,reply,after):
    if reply==PASS:return None
    changed=[i for i,v in enumerate(board) if v==side and not after[i]]
    checked=set()
    best=None
    for i in changed:
        if i in checked:continue
        stones,libs=group(board,i)
        checked.update(stones)
        if len(stones)<2 or len(libs)!=1 or not all(not after[k] for k in stones):continue
        attempts=set(libs)
        opposite=set()
        for k in stones:
            for n in NEAR[k]:
                if board[n]!=-side or n in opposite:continue
                chain,other=group(board,n);opposite.update(chain)
                if len(other)==1:attempts.update(other)
        good=[]
        for k in sorted(attempts-{missed}):
            result=play(board,k,side,seen)
            if result is None:continue
            updated=result[0]
            _,breath=group(updated,i)
            if len(breath)>=2 and all(updated[x]==side for x in stones):
                good.append((k,len(breath)))
        good.sort(key=lambda x:(-x[1],x[0]))
        if good and (best is None or len(stones)>len(best[0])):best=(stones,[k for k,_ in good[:2]])
    return best

def mine(path):
    moves=endgame.load(path)
    output=[]
    for turn,board,side,passes,seen,missed,after_move in endgame.positions(moves):
        if turn<24 or turn>=380 or turn+1>=len(moves):continue
        color,reply=moves[turn+1]
        if color!=-side or reply==PASS:continue
        capture=play(after_move,reply,color,seen|{after_move})
        if capture is None or not capture[1][1]:continue
        found=candidates(board,side,seen,missed,reply,capture[0])
        if not found:continue
        stones,good=found
        legal=[p for p,c in enumerate(board) if not c and play(board,p,side,seen) is not None]+[PASS]
        state=(board,side,passes)
        output.append({"file":path.name,"turn":turn,"state":state,"key":key(state),
                       "missed":missed,"reply":reply,"stones":len(stones),"moves":moves[:turn],
                       "candidates":good,"legal":legal})
    return sorted(output,key=lambda x:(-x["stones"],x["turn"]))

def split_for(file):
    return "validation" if blake2b(file.encode(),digest_size=1).digest()[0]%3==0 else "train"

def check_teacher(row,session,visits=VISITS,threshold=MIN_GAIN):
    s=row["state"][1]
    history=[["B" if c==1 else "W",kata.coord(k)] for c,k in row["moves"]]
    misses=[session.single_lead(history,s,row["missed"],v)*s for v in visits]
    winners=[]
    for move in row["candidates"]:
        gains=[session.single_lead(history,s,move,v)*s-bad for v,bad in zip(visits,misses)]
        if all(math.isfinite(x) and x>=threshold for x in gains):
            winners.append((move,round(min(gains),2)))
    if not winners:return None
    winners.sort(key=lambda x:(-x[1],x[0]))
    total=sum(x for _,x in winners)
    return {k:v for k,v in row.items() if k not in ("moves","candidates")}|{
        "prefs":[[k,gain/total] for k,gain in winners],"gain":winners[0][1]}

def balanced_pick(data,count):
    candidates_by_split={"train":[],"validation":[]}
    seen=set()
    scanned=0
    for path in endgame.files(data,count):
        scanned+=1
        try:rows=mine(path)
        except (ValueError,OSError):continue
        for row in rows[:2]:
            if row["key"] in seen:continue
            seen.add(row["key"]);candidates_by_split[split_for(path.name)].append(row)
    for k,rows in candidates_by_split.items():rows.sort(key=lambda x:(-x["stones"],x["file"],x["turn"]))
    return candidates_by_split,scanned

def build(engine,progress=None,*,count=40,cap=MAX_BOOK,visits=VISITS):
    proposed,scanned=balanced_pick(engine.data,count)
    chosen=proposed["train"][:cap*2//3]+proposed["validation"][:cap-cap*2//3]
    if not chosen:raise ValueError("近期棋谱里未发现符合规则的漏救局面，原错题库未改动。")
    verified={"train":[],"validation":[]}
    if progress:progress(0,len(chosen))
    with kata.Session() as session:
        for i,row in enumerate(chosen,1):
            good=check_teacher(row,session,visits=visits)
            if good:verified[split_for(row["file"])].append(good)
            if progress:progress(i,len(chosen))
    train,test=verified["train"],verified["validation"]
    if len(train)<3 or len(test)<2:
        raise ValueError(f"只有 {len(train)} 道训练题、{len(test)} 道验证题通过双重确认，未覆盖原错题库。")
    public={"id":uuid4().hex,"scanned":scanned,"reviewed":len(chosen),"train":len(train),"validation":len(test),
            "example":[{"file":x["file"],"turn":x["turn"]+1,"missed":ai.label(x["missed"]),
                        "reply":ai.label(x["reply"]),"save":ai.label(x["prefs"][0][0]),
                        "stones":x["stones"],"gain":x["gain"]} for x in sorted(train,key=lambda r:-r["gain"])[:3]],
            "visits":list(visits)}
    strength.write_json(engine.data/FOLDER/BANK,{"schema":SCHEMA,"report":public,"train":train,"validation":test})
    return public

def read(data):
    doc=strength.read_json(data/FOLDER/BANK)
    if doc is None:raise ValueError("请先生成可用的漏救棋错题库。")
    if not isinstance(doc,dict) or doc.get("schema")!=SCHEMA:raise ValueError("错题库文件不兼容。")
    report=doc.get("report")
    if not isinstance(report,dict) or not isinstance(report.get("id"),str):
        raise ValueError("错题库报告不存在或格式不正确。")
    sets=[]
    for name in ("train","validation"):
        rows=doc.get(name)
        if not isinstance(rows,list) or not 1<=len(rows)<=MAX_BOOK or report.get(name)!=len(rows):
            raise ValueError("错题库数量不正确。")
        if any(not isinstance(r,dict) or not isinstance(r.get("file"),str) or not isinstance(r.get("key"),str)
               or not isinstance(r.get("state"),list) or not isinstance(r.get("legal"),list)
               or not isinstance(r.get("prefs"),list) for r in rows):
            raise ValueError("错题库局面格式不正确。")
        grouped={r["file"] for r in rows}
        keys={r["key"] for r in rows}
        if len(keys)!=len(rows) or any(split_for(f)!=name for f in grouped):raise ValueError("错题库重复或分组不正确。")
        sets.append((grouped,keys))
    if sets[0][0]&sets[1][0] or sets[0][1]&sets[1][1]:raise ValueError("训练和验证题重合。")
    return doc

def take_training(data):
    from minigo_lab.training.model import Sample
    doc=read(data)
    picked=[]
    for r in doc["train"]:
        board,s,p=r["state"]
        if len(board)!=PASS or s not in (1,-1) or p not in (0,1) or any(v not in (-1,0,1) for v in board):
            raise ValueError("错题局面格式错误。")
        legal=tuple(r["legal"])
        target=dict(r["prefs"])
        if (not legal or len(set(legal))!=len(legal) or any(type(k) is not int or not 0<=k<=PASS for k in legal)
                or not target or not set(target)<=set(legal) or not all(math.isfinite(v) and v>0 for v in target.values())
                or not math.isclose(sum(target.values()),1.)):
            raise ValueError("错题走子或概率错误。")
        picked.append(Sample((tuple(board),s,p),legal,max(target,key=target.__getitem__),0.,True,tuple(target.get(k,0.) for k in legal),False))
    return picked,doc["report"]


def mix(ordinary,tactical,rng):
    # At most 1/16 of a normal minibatch. Never increases update size.
    n=min(len(ordinary)//16,len(tactical),16)
    return list(ordinary[:-n])+rng.sample(tactical,n) if n else ordinary

def ordinary_replay(data,validation_keys,*,count=28):
    from minigo_lab.training.model import Sample
    output=[]
    for path in endgame.files(data,count):
        if split_for(path.name)!="train":continue
        try:
            moves=endgame.load(path)
            if not (len(moves)>2 and moves[-1][1]==moves[-2][1]==PASS):continue
            last=None
            stash=[]
            for t,b,s,p,history,k,new in endgame.positions(moves):
                last=new
                if t%11!=0:continue
                state=(b,s,p)
                if key(state) in validation_keys:continue
                legal=tuple(point for point,c in enumerate(b) if not c and play(b,point,s,history) is not None)+(PASS,)
                stash.append((state,legal,k,s))
            from minigo_lab.core.board import score
            a,z=score(last)
            win=(a>z)-(a<z)
            output.extend(Sample(state,legal,k,float(s*win),s*win>0) for state,legal,k,s in stash)
        except (OSError,ValueError):continue
    return output

def verify(engine,progress=None,*,updates=24):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from minigo_lab.training.model import Backend
    from minigo_lab.evaluation.kata_coach import measure
    doc=read(engine.data)
    bank,_=take_training(engine.data)
    test=[]
    for r in doc["validation"]:
        b,s,p=r["state"]
        test.append(((tuple(b),s,p),tuple(r["legal"]),tuple(tuple(v) for v in r["prefs"]),r["gain"]))
    if len(bank)<3 or len(test)<2:raise ValueError("错题样本不足，无法验证。")
    ordinary=ordinary_replay(engine.data,{r["key"] for r in doc["validation"]})
    if len(ordinary)<64:raise ValueError("需要更多完整的训练对局来做普通样本对照。")
    baseline=strength.freeze(engine)
    snapshots=[]
    mixed_count=0
    with TemporaryDirectory(prefix="minigo-rescue-check-") as tmp:
        for i in range(2):
            trainer=Backend(Path(tmp)/str(i),"cpu")
            try:
                trainer.trial.load_state_dict(baseline["model"])
                for step in range(updates):
                    rng=random.Random(1729+step)
                    batch=rng.sample(ordinary,min(128,len(ordinary)))
                    if i and (baseline["updates"]+step)%4==0:
                        batch=mix(batch,bank,rng)
                        mixed_count+=sum(not x.learn_value for x in batch)
                    trainer.train(batch)
                snapshots.append(trainer.document(trainer.trial,baseline["games"]))
            finally:trainer.close()
        models=[strength.Frozen(engine,x).model for x in snapshots]
        report={"bank":doc["report"]["id"],"version":baseline["games"],"test":len(test),
               "ordinary":len(ordinary),"updates":updates,"mixed":mixed_count,
               "control":measure(models[0],test),"mixed_policy":measure(models[1],test)}
        games=strength.test_models(engine,snapshots[1],snapshots[0],progress=progress)
        report["games"]={k:games[k] for k in ("won","lost","draw","timeout","visits")}
    strength.write_json(engine.data/FOLDER/REPORT,report)
    return report
