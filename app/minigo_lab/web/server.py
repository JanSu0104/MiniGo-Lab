"""MiniGo Lab：只在本机回环地址提供棋盘网页。"""
import argparse,json,random,secrets,webbrowser,threading,time,fcntl,re,tempfile,os
from collections import OrderedDict, deque
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from minigo_lab.core import game as ai
from minigo_lab.training import tactics as v2
from minigo_lab.search import mcts
from minigo_lab.evaluation import strength
from minigo_lab.evaluation import rescue_curriculum as rescue
from minigo_lab.core.board import EMPTY,N,PASS,LIMIT,group,play,score

from minigo_lab.paths import DATA_ROOT, LEGACY_DATA
from minigo_lab.web import jobs,static

DATA=DATA_ROOT
ENGINE=None
GAME_LOCK=threading.RLock()
WORK_LOCK=threading.RLock()
JOB={"busy":False,"error":"","bench":None,"auto":False,"revision":0,"workers":1}
KEY=secrets.token_urlsafe(24)
RNG=random.Random()
GAMES=OrderedDict()
MAX_GAMES=24
LIVE=None
JOB_THREAD=None
SPEED_REVISION=13
MAX_LANES=1024
LIVE_PAGE_SIZE=64
ACTIVE_CAP=64

def fresh(mode):
    with ENGINE.lock:
        net=Adapter(ENGINE,ENGINE.champion)
        _=ENGINE.champion_version
        if not _ and ENGINE.updates:
            net=Adapter(ENGINE,ENGINE.preview)
            _=ENGINE.preview_version
    return {"mode":mode,"board":EMPTY,"seen":{EMPTY},"passes":0,"side":1,"moves":[],"net":net,"version":_,"done":False,"dead":None,"note":"你执黑，点击交叉点落子。" if mode=="play" else "两个 AI 使用同一个版本的策略。","saved":""}

def one(g,k=None,think=False,rank_all=False):
    if g["done"] or g["dead"] is not None:return
    s=g["side"]; b=g["board"]
    if k is None:
        if think and g["mode"]=="play":
            start=time.perf_counter()
            k,new,result=mcts.choose(b,s,g["seen"],g["passes"],len(g["moves"]),g["net"],RNG,rank_all=rank_all)
            g["search"]={**result,"ms":round((time.perf_counter()-start)*1000)}
        else:
            k,legal,_=v2.select(b,s,g["seen"],g["passes"],len(g["moves"]),g["net"],RNG,allow_pass=g["mode"]=="play")
            new=legal[k];g["search"]=None
    elif k==PASS:new=b
    elif 0<=k<PASS and (r:=play(b,k,s,g["seen"])) is not None:new=r[0]
    else:raise ValueError("这个点不能下。")
    if g["mode"]=="play" and s==1:g["search"]=None
    g["board"]=new;g["seen"].add(new)
    g["moves"].append((s,k));g["passes"]=g["passes"]+1 if k==PASS else 0
    g["side"]=-s;g["note"]=f"{'黑棋' if s==1 else '白棋'}：{ai.label(k)}"
    if g["passes"]==2 and g["mode"]=="play":
        g["dead"]=set()
        scoring_note(g)
    elif g["passes"]==2 or len(g["moves"])>=LIMIT:
        finish(g)

def scoring_board(g):
    return tuple(0 if i in g["dead"] else stone for i,stone in enumerate(g["board"]))

def scoring_note(g):
    a,b=score(scoring_board(g))
    g["note"]=f"双方停一手 · 点击一组棋子标记或取消死子。预估黑 {a:g} ／ 白 {b:g}"

def finish(g):
    dead=g["dead"]
    board=scoring_board(g) if dead is not None else g["board"]
    a,b=score(board)
    win=(1 if a>b else -1 if b>a else 0) if g["passes"]==2 else None
    saved=ai.sgf(DATA/"棋谱",(win,(a,b),g["moves"],None),g["mode"]=="play",dead=dead or ()).name
    note=f"{'黑' if win==1 else '白'}胜 · 黑 {a:g} ／ 白 {b:g}" if win else "达到手数上限，未判胜负。" if win is None else "和棋。"
    g.update(board=board,done=True,dead=None,note=note,saved=saved)

def copy_position(g):
    return dict(g,seen=set(g["seen"]),moves=list(g["moves"]))

def stats():
    return ENGINE.games

def replay_frames(moves):
    board=EMPTY;seen={board}
    frames=["".join("0" for _ in board)]
    for side,k in moves:
        if k!=PASS:
            board=play(board,k,side,seen)[0]
            seen.add(board)
        frames.append("".join(str(v+2) if v else "0" for v in board))
    return frames

def lane_deltas(moves):
    board=EMPTY;seen={board}
    seq=[]
    for side,k in moves:
        new=board
        if k!=PASS:
            new=play(board,k,side,seen)[0]
            seen.add(new)
        seq.append([(i,v) for i,v in enumerate(new) if v!=board[i]])
        board=new
    return seq

def live_snapshot(page=0):
    with WORK_LOCK:
        run=LIVE
        if not run:return None
        rows=[]
        total=len(run["slots"])
        page=min(page,(total-1)//LIVE_PAGE_SIZE)
        offset=page*LIVE_PAGE_SIZE
        for slot in run["slots"][offset:offset+LIVE_PAGE_SIZE]:
            default={"board":"0"*PASS,"moves":0,"last":None,"done":False}
            try:row=json.loads(slot["path"].read_text(encoding="utf-8")) if slot["path"] else default
            except FileNotFoundError:row=default
            rows.append(dict(row,game_id=slot["tag"],version=slot["version"],
                             played=slot["played"],saved=slot["saved"],active=slot["active"],
                             interrupted=bool(JOB.get("error")) and not JOB["busy"]))
        return {"id":run["id"],"lanes":rows,"page":page,"offset":offset,
                "total_lanes":total,"page_size":LIVE_PAGE_SIZE,"saved_total":run["saved"]}

def training_speed():
    try:
        record=json.loads((DATA/"training_speed.json").read_text(encoding="utf-8"))
        if record.get("profile")==speed_profile():
            return record
    except (OSError,ValueError,AttributeError):pass
    return {"latest":None,"modes":{}}

def speed_profile():
    from minigo_lab.core.fast_rules import native_available
    return f"{ENGINE.device}:{ENGINE.workers_mode}:{SPEED_REVISION}:{os.environ.get('MINIGO_AUGMENT','1')}:{os.environ.get('MINIGO_TEACH_BUDGET','adaptive')}:{getattr(ENGINE,'wave_setting','off')}:{int(getattr(ENGINE,'gumbel',False))}:{int(ENGINE.cache_enabled)}:{int(bool(getattr(ENGINE,'rescue_bank',())))}:{int(native_available())}:{ENGINE.cpu_batch_max}"

def json_atomic(name,value):
    p=DATA/name;tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,separators=(",",":")),encoding="utf-8")
    tmp.replace(p)

def record_speed(workers,games,seconds,valid,partial=False):
    perf=training_speed()
    modes=perf.get("modes",{}) if perf.get("continuous") else {}
    valid_modes=perf.get("valid_modes",{})
    latest={"workers":workers,"batch":games,"seconds":round(seconds,2),
            "rate":round(60*games/max(seconds,.001),1),"valid":valid,"valid_rate":round(60*valid/max(seconds,.001),1),"continuous":True,"partial":partial}
    if not partial:
        valid_modes[str(workers)]=(valid_modes.get(str(workers),[])+[latest["valid_rate"]])[-5:]
        modes[str(workers)]=(modes.get(str(workers),[])+[latest["rate"]])[-5:]
    json_atomic("training_speed.json",{"latest":latest,"modes":modes,"valid_modes":valid_modes,"continuous":True,"profile":speed_profile()})

def set_training(enabled,workers=1,*,wave=False,gumbel=False,cache=False,rescue_ready=False):
    with WORK_LOCK:
        if enabled and JOB["busy"]:
            raise ValueError("上一项任务还在运行，请先停止并等它收尾。")
        bank=()
        if enabled and rescue_ready:
            bank,summary=rescue.take_training(DATA)
            if len(bank)<3:raise ValueError("复核后的训练错题太少。")
            JOB["rescue_summary"]=summary
        JOB["auto"]=enabled
        JOB["revision"]+=1
        if enabled:
            ENGINE.wave_setting="on" if wave else "off"
            ENGINE.gumbel=gumbel
            ENGINE.rescue_bank=bank
            ENGINE.cache_enabled=cache
            JOB.update(workers=workers,error="",wave=wave,gumbel=gumbel,cache=cache,rescue=rescue_ready)

def training_loop(workers):
    global LIVE
    folder=tempfile.TemporaryDirectory(prefix="minigo-live-")
    capacity=min(workers,MAX_LANES if ENGINE.workers_mode=="process" else 16)
    idle=deque(range(workers))
    routes={}
    with WORK_LOCK:
        if LIVE:LIVE["dir"].cleanup()
        LIVE={"dir":folder,"slots":[dict(tag=None,path=None,played=0,version=None,saved=None,active=False) for _ in range(workers)],"saved":0,
              "id":secrets.token_hex(8)}
    rolling=OrderedDict();latest=None;saved_at=0;speed_start=time.perf_counter();count=valid=0
    def active():
        with WORK_LOCK:return JOB["auto"]
    def reserve(fn):
        with WORK_LOCK:
            if not JOB["auto"]:return False
            fn()
            return True
    def dispatch(_runner,tag,path):
        with WORK_LOCK:
            lane=idle.popleft()
            routes[tag]=lane
            slot=LIVE["slots"][lane];old=slot["path"]
            slot.update(tag=tag,path=path,version=None,saved=None,active=True)
            JOB["lanes_active"]+=1
        if old:old.unlink(missing_ok=True)
    def flush(force=False):
        nonlocal saved_at,speed_start,count,valid
        now=time.perf_counter()
        if latest and (force or now-saved_at>=1):
            # A bounded in-memory latest-game-per-lane window; each SGF is already on disk.
            rows=[rolling[k] for k in sorted(rolling)]
            json_atomic("latest_training.json",dict(latest,lanes=rows))
            saved_at=now
        if count and (now-speed_start>=5 or force):
            try:record_speed(workers,count,now-speed_start,valid,partial=now-speed_start<5)
            except OSError:pass
            speed_start=now;count=valid=0
    def result(_runner,record):
        nonlocal latest,count,valid
        with WORK_LOCK:
            lane=routes.pop(record["game_id"])
            slot=LIVE["slots"][lane]
            slot["played"]+=1
            LIVE["saved"]+=1
            if slot["tag"]==record["game_id"]:
                slot.update(version=record["version"],saved=record["saved"])
            JOB["pending_save"]=max(0,JOB.get("pending_save",0)-1)
            JOB["batch"]=(JOB["batch"] or 0)+1
            JOB["total"]=record["version"]
        # Store a per-lane replay; build once per game using its authoritative moves.
        replay=dict(record,lane=lane)
        rolling[lane]=replay
        rolling.move_to_end(lane)
        if len(rolling)>LIVE_PAGE_SIZE:rolling.popitem(last=False)
        latest=replay;count+=1
        valid+=int(record["winner"] is not None)
        flush()
    def finished(_runner,tag):
        with WORK_LOCK:
            lane=routes[tag]
            LIVE["slots"][lane]["active"]=False
            idle.append(lane)
            JOB["lanes_active"]=max(0,JOB["lanes_active"]-1)
            JOB["pending_save"]=JOB.get("pending_save",0)+1
    def gate(version,completed,lanes,waiting):
        with WORK_LOCK:
            JOB["qualification"]={"version":version,"completed":completed,"total":v2.GATE_GAMES,
                                  "lanes":lanes,"waiting":waiting} if version is not None else None
    try:
        ct.run(ENGINE,capacity,random.Random(),Path(folder.name),active,dispatch,result,gate,reserve,finished)
    finally:
        flush(force=True)

def job(kind):
    global JOB_THREAD
    with WORK_LOCK:
        if kind=="train" and (JOB["busy"] or not JOB["auto"]):return
        if kind!="train" and (JOB["busy"] or JOB["auto"]):
            raise ValueError("请先等当前任务收尾，再开始复盘或测棋力。")
        workers=JOB["workers"]
        JOB.update(busy=True,error="",kind=kind,phase=kind,batch=None,lanes_active=0,pending_save=0,qualification=None,total=None)
    def run():
        guard=None
        try:
            if kind=="train":
                DATA.mkdir(parents=True,exist_ok=True)
                guard=(DATA/".training.lock").open("a")
                try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    with WORK_LOCK:JOB.update(auto=False,error="另一个 MiniGo 进程正在训练。先停掉旧窗口里的训练，再重试。")
                    return
                ct.recover_pending(ENGINE)
                ENGINE.reload()
                with WORK_LOCK:JOB["total"]=stats()
                try:training_loop(workers)
                except Exception:
                    ENGINE.reload()
                    raise
            else:
                def notify(key,done,total):
                    with WORK_LOCK:JOB[key]=[done,total]
                key,report=jobs.run(kind,ENGINE,DATA,notify)
                with WORK_LOCK:JOB[key]=report
        except Exception as exc:
            with WORK_LOCK:JOB.update(auto=False,error="任务中断："+str(exc))
        finally:
            if guard is not None:guard.close()
            with WORK_LOCK:JOB.update(busy=False,auto=False,lanes_active=0,pending_save=0,qualification=None)
    JOB_THREAD=threading.Thread(target=run,name=f"minigo-{kind}",daemon=False)
    JOB_THREAD.start()

def current_total():
    with WORK_LOCK:
        if JOB.get("busy") and JOB.get("kind")=="train" and JOB.get("total") is not None:return JOB["total"]
    return stats()

def snapshot():
    from minigo_lab.core.fast_rules import native_available
    with WORK_LOCK:
        return dict(JOB,native_rules=native_available(),gate=ct.previous_gate(DATA),speed=training_speed(),device=ENGINE.device,
                    learner_device=ENGINE.learn_device,preview_version=ENGINE.preview_version,model_updates=ENGINE.updates,loss=ENGINE.last_loss,champion_version=ENGINE.champion_version,
                    workers_mode=ENGINE.workers_mode,capacity=MAX_LANES if ENGINE.workers_mode=="process" else 16,cooperative_from=ACTIVE_CAP+1,
                    teacher_samples=ENGINE.teacher_samples,rescue_samples=ENGINE.rescue_samples,inference=ENGINE.inference_stats(),wave_width=getattr(ENGINE,"current_wave_width",1),
                    infer_batch=round(ENGINE.batch_samples/max(ENGINE.batch_count,1),2))

def view(g):
    return {"search":g.get("search"),"version":g["version"],"mode":g["mode"],"board":g["board"],"done":g["done"],"dead":sorted(g["dead"]) if g["dead"] is not None else None,"note":g["note"],"saved":g["saved"],"last":g["moves"][-1][1] if g["moves"] else None,"moves":len(g["moves"])}

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def allowed(self):return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
    def send(self,body,kind,status=200):
        self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.send_header("X-Frame-Options","DENY");self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'");self.end_headers();self.wfile.write(body)
    def reply(self,obj,status=200):self.send(json.dumps(obj,ensure_ascii=False).encode(),"application/json; charset=utf-8",status)
    def do_GET(self):
        if not self.allowed():return self.reply({"error":"仅限本机访问。"},403)
        item=static.asset(self.path,KEY)
        if item is None:return self.reply({"error":"没有这个页面。"},404)
        return self.send(*item)
    def do_POST(self):
        host=f"127.0.0.1:{self.server.server_port}"
        if not self.allowed() or self.headers.get("Origin")!="http://"+host or self.headers.get("X-MiniGo-Key")!=KEY:
            return self.reply({"error":"请从本机 MiniGo Lab 页面访问。"},403)
        with GAME_LOCK:return self.route()
    def route(self):
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=1024 or self.headers.get_content_type()!="application/json":return self.reply({"error":"请求格式不对。"},400)
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict):raise ValueError("请求格式不对。")
            action=data.get("action")
            if action=="training-live":
                page=data.get("page",0)
                if type(page) is not int or not 0<=page<(MAX_LANES//LIVE_PAGE_SIZE):raise ValueError("直播页码无效。")
                return self.reply({"job":snapshot(),"total":current_total(),"live":live_snapshot(page)})
            if action=="training-replay":
                path=DATA/"latest_training.json"
                return self.reply({"replay":json.loads(path.read_text(encoding="utf-8")) if path.exists() else None})
            if action=="train-start":
                workers=data.get("workers",1)
                if type(workers) is not int or not 1<=workers<=MAX_LANES:raise ValueError("训练路数须为 1–1024 的整数。")
                experimental=data.get("wave",False)
                if type(experimental) is not bool:raise ValueError("合批选项不正确。")
                if experimental and (workers<32 or ENGINE.device!="mps" or ENGINE.workers_mode!="process"):
                    raise ValueError("实验合批要求 MPS、多进程及至少 32 路。")
                gumbel,cache=data.get("gumbel",False),data.get("cache",False)
                if type(gumbel) is not bool or type(cache) is not bool:
                    raise ValueError("搜索老师或评分缓存选项不正确。")
                rescue_ready=data.get("rescue",False)
                if type(rescue_ready) is not bool:raise ValueError("错题训练选项不正确。")
                set_training(True,workers,wave=experimental,gumbel=gumbel,cache=cache,rescue_ready=rescue_ready)
                job("train")
            elif action=="train-stop":set_training(False)
            elif isinstance(action,str) and action in jobs.REPORTS:job(action)
            if isinstance(action,str) and action in jobs.STATE_ACTIONS:return self.reply({"job":snapshot(),"total":current_total()})
            sid=data.get("session","")
            if not isinstance(sid,str) or not re.fullmatch(r"[a-zA-Z0-9-]{8,64}",sid):raise ValueError("棋盘页面已过期，请刷新。")
            g=GAMES.get(sid)
            if action in ("state","new") and (g is None or action=="new"):
                mode=data.get("mode","play")
                if mode not in ("play","watch"):raise ValueError("未知对弈模式。")
                g=GAMES[sid]=fresh(mode)
            if g is not None:
                GAMES.move_to_end(sid)
                while len(GAMES)>MAX_GAMES:GAMES.popitem(last=False)
            if action in ("state","new"):
                return self.reply({"game":view(g),"job":snapshot(),"total":current_total(),"cores":max(1,os.cpu_count() or 1)})
            if g is None or g["done"]:raise ValueError("先开一盘新棋。")
            if g["dead"] is not None:
                if action=="mark-dead":
                    k=data.get("move")
                    if type(k) is not int or not 0<=k<PASS or not g["board"][k]:
                        raise ValueError("请选择棋盘上的一颗棋子。")
                    stones,_=group(g["board"],k)
                    g["dead"].symmetric_difference_update(stones)
                    scoring_note(g)
                elif action=="confirm-score":finish(g)
                else:raise ValueError("请先确认终局计分。")
                return self.reply({"game":view(g)})
            if action=="step" and g["mode"]=="watch":
                draft=copy_position(g)
                one(draft)
                g.update(draft)
            elif action=="move" and g["mode"]=="play" and type(data.get("move")) is int:
                draft=copy_position(g)
                one(draft,data["move"])
                before_ai=view(draft)
                if not draft["done"] and draft["dead"] is None:one(draft,think=data.get("think") is True,rank_all=data.get("rank_all") is True)
                g.update(draft)
                return self.reply({"game":view(g),"before_ai":before_ai if g.get("search") and before_ai["moves"]<len(g["moves"]) else None})
            else:raise ValueError("这个操作不适合当前棋局。")
            return self.reply({"game":view(g)})
        except ValueError as exc:return self.reply({"error":str(exc)},400)
        except OSError:return self.reply({"error":"读写本地模型或棋谱失败，请检查项目文件夹。"},500)
        except (RuntimeError,TimeoutError):return self.reply({"error":"计算未完成，本次落子未提交。请稍后重试。"},500)

def main():
    global DATA,ENGINE,ct,Adapter
    import torch
    from minigo_lab.training import engine as ct
    from minigo_lab.training.model import Adapter, Backend, device_for
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=0)
    p.add_argument("--no-open",action="store_true")
    p.add_argument("--device",choices=("auto","cpu","mps"),default="auto")
    p.add_argument("--workers-mode",choices=("process","thread"),default="process")
    p.add_argument("--data-dir",type=Path,help="独立实验数据目录（不允许使用原版目录）")
    args=p.parse_args()
    if args.data_dir:
        DATA=args.data_dir.resolve()
    legacy_dir=LEGACY_DATA.resolve()
    if DATA.resolve()==legacy_dir or legacy_dir in DATA.resolve().parents:
        p.error("不能写入原版数据目录。")
    torch.set_num_threads(1)
    device=device_for(args.device)
    ENGINE=Backend(DATA,device)
    ENGINE.workers_mode=args.workers_mode
    JOB["strength"]=strength.read_json(DATA/strength.FOLDER/"最近体检.json")
    JOB["kata-teach"]=strength.read_json(DATA/strength.FOLDER/"KataGo教学报告.json")
    JOB["kata-strength"]=strength.read_json(DATA/strength.FOLDER/"KataGo候选对测.json")
    JOB["kata-territory"]=strength.read_json(DATA/strength.FOLDER/"KataGo领地目差报告.json")
    JOB["gumbel-check"]=strength.read_json(DATA/strength.FOLDER/"Gumbel换色对测.json")
    try:JOB["rescue_summary"]=rescue.read(DATA)["report"]
    except (ValueError,TypeError,KeyError):JOB["rescue_summary"]=None
    JOB["rescue_report"]=strength.read_json(DATA/rescue.FOLDER/rescue.REPORT)
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print(f"MiniGo Lab 网页：{url}\n关闭这个终端或按 Ctrl+C 可停止网页；已保存的模型和棋谱会保留。",flush=True)
        print(f"PyTorch {torch.__version__} · {device.upper()}",flush=True)
        if not args.no_open:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:
            set_training(False)
            if JOB_THREAD and JOB_THREAD.is_alive():JOB_THREAD.join()
        finally:
            ENGINE.close()

if __name__=="__main__":main()
