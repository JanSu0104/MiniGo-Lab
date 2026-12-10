"""Local KataGo analysis for native MiniGo SGFs. No remote requests."""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
from minigo_lab.core.board import PASS

COLS="ABCDEFGHJKLMNOPQRST"
from minigo_lab.paths import KATAGO_ROOT
RULES={"ko":"POSITIONAL","scoring":"AREA","tax":"NONE","suicide":False,
       "hasButton":False,"whiteHandicapBonus":"0","friendlyPassOk":False}


def assets():
    root=Path(os.environ.get("MINIGO_KATAGO_DIR",str(KATAGO_ROOT)))
    engine=shutil.which("katago") or next((str(p) for p in (Path("/opt/homebrew/bin/katago"),root/"katago") if p.is_file()),None)
    net=root/"network.txt.gz"
    config=root/"analysis.cfg"
    if not engine or not net.is_file() or not config.is_file():
        raise ValueError("KataGo 引擎或本地权重未安装，MiniGo 对弈和训练仍可用。")
    return engine,net,config


def coord(point):
    if point==PASS:return "pass"
    return COLS[point%19]+str(19-point//19)


def display(move):
    if move in ("pass","PASS"):return "停一手"
    if isinstance(move,str) and re.fullmatch(r"[A-HJ-T](?:[1-9]|1[0-9])",move):
        return move[0]+str(20-int(move[1:]))
    return "—"


def last_game(folder):
    choices=[p for p in folder.glob("*-play.sgf") if re.fullmatch(r"\d{8}-\d{6}-\d{6}-play\.sgf",p.name)]
    if not choices:raise ValueError("目前没有已完成的人机棋谱。")
    path=max(choices,key=lambda p:p.name)
    raw=path.read_text(encoding="utf-8")
    if "SZ[19]" not in raw or "KM[0.5]" not in raw:raise ValueError("这不是可复盘的 MiniGo 19 路棋谱。")
    moves=[]
    for color,at in re.findall(r";([BW])\[([a-s]{2}|)\]",raw):
        n=(ord(at[1])-97)*19+ord(at[0])-97 if at else PASS
        moves.append([color,coord(n)])
    if not moves or len(moves)>750:raise ValueError("棋谱手数无效。")
    return path.name,moves


def analyze(moves,turns,*,visits=48,ownership=False):
    engine,net,config=assets()
    query={"id":"minigo","rules":RULES,"komi":.5,"boardXSize":19,"boardYSize":19,
           "moves":moves,"analyzeTurns":turns,"maxVisits":visits}
    if ownership:query.update(includeOwnership=True,overrideSettings={"reportAnalysisWinratesAs":"BLACK"})
    try:
        p=subprocess.run([engine,"analysis","-config",str(config),"-model",str(net)],
                         input=json.dumps(query)+"\n",text=True,capture_output=True,timeout=100)
    except subprocess.TimeoutExpired as e:
        raise ValueError("KataGo 分析超时，请等其他计算任务结束后重试。") from e
    except OSError as e:
        raise ValueError("无法在本机启动 KataGo。") from e
    results={}
    for line in p.stdout.splitlines():
        try:row=json.loads(line)
        except ValueError:continue
        if row.get("error"):raise ValueError("KataGo 无法读取这盘棋："+str(row["error"])[:180])
        if row.get("id")!="minigo" or row.get("isDuringSearch") or "rootInfo" not in row:continue
        info=row["rootInfo"]
        results[row["turnNumber"]]={"turn":row["turnNumber"],"lead":round(info["scoreLead"],2),
               "black_win":round(100*info["winrate"],1),
               "move":display(row["moveInfos"][0]["move"]) if row.get("moveInfos") else "—",
               "choices": [{"coord": c["move"],"visits":c.get("visits",0)} for c in row.get("moveInfos",[])[:5]]}
        if ownership:results[row["turnNumber"]]["ownership"]=row.get("ownership")
    if p.returncode or set(results)!=set(turns):
        raise ValueError("KataGo 没有返回完整分析。"+(p.stderr.splitlines()[-1][:160] if p.stderr.splitlines() else ""))
    return results


def review(data):
    file,moves=last_game(data/"棋谱")
    # Leave out terminal passes in the chart. These are position estimates, not the SGF result.
    end=len(moves)
    while end>0 and moves[end-1][1]=="pass":end-=1
    turns=list(range(0,end+1,max(1,(end+23)//24)))
    if turns[-1]!=end:turns.append(end)
    rows=analyze(moves,turns)
    swings=sorted(({"before":a,"after":b,"change":round(rows[b]["lead"]-rows[a]["lead"],2),
                    "lead":rows[b]["lead"],"hint":rows[a]["move"],
                    "next":("黑" if a%2==0 else "白")} for a,b in zip(turns,turns[1:])),
                  key=lambda p:abs(p["change"]),reverse=True)[:3]
    return {"file":file,"points":len(turns),"visits":48,"swings":swings,
            "opening":rows[turns[0]]["lead"],"ending":rows[turns[-1]]["lead"]}


class Session:
    def __enter__(self):
        from queue import Queue
        from threading import Thread
        engine,net,config=assets()
        self.process=subprocess.Popen([engine,"analysis","-config",str(config),"-model",str(net)],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        self.replies=Queue()
        def read():
            try:
                for line in self.process.stdout:
                    try:self.replies.put(json.loads(line))
                    except ValueError:continue
            finally:self.replies.put(None)
        self.reader=Thread(target=read,daemon=True)
        self.reader.start()
        self.serial=0
        return self

    def query(self,moves,visits=24,**options):
        from queue import Empty
        self.serial+=1
        query={"id":str(self.serial),"rules":RULES,"komi":.5,"boardXSize":19,"boardYSize":19,
               "moves":moves,"maxVisits":visits,**options}
        try:
            self.process.stdin.write(json.dumps(query)+"\n")
            self.process.stdin.flush()
            row=self.replies.get(timeout=35)
        except (Empty,OSError) as exc:raise ValueError("KataGo 没有及时返回落子。") from exc
        if row is None or row.get("error") or row.get("id")!=query["id"]:
            raise ValueError("KataGo 陪练异常："+str(row.get("error","返回编号不匹配") if row else "引擎已退出")[:160])
        return row

    def choose(self,moves,visits=24):
        row=self.query(moves,visits)
        options=row.get("moveInfos",[])
        return next((x["move"] for x in options if x.get("order",0)==0),options[0]["move"] if options else "pass")

    def single_lead(self,moves,side,point,visits):
        move=coord(point)
        row=self.query(moves,visits,allowMoves=[{"player":"B" if side==1 else "W",
                         "moves":[move],"untilDepth":1}],
                         overrideSettings={"reportAnalysisWinratesAs":"BLACK"})
        choices=row.get("moveInfos",[])
        if not choices or choices[0]["move"].lower()!=move.lower():
            raise ValueError("KataGo 未按指定的落子返回评分。")
        return float(choices[0]["scoreLead"])

    def __exit__(self,*_):
        try:
            if self.process.stdin:self.process.stdin.close()
            self.process.wait(timeout=8)
        except (OSError,subprocess.TimeoutExpired):
            if self.process.poll() is None:self.process.kill()
            self.process.wait(timeout=5)
        self.reader.join(timeout=3)
        if self.process.stdout:self.process.stdout.close()


def point(move):
    if move.lower()=="pass":return PASS
    if not re.fullmatch(r"[A-HJ-T](?:[1-9]|1[0-9])",move):raise ValueError("KataGo 返回了无法识别的坐标。")
    return (19-int(move[1:]))*19+COLS.index(move[0])


def benchmark(engine,*,plies=750):
    from minigo_lab.core.board import EMPTY,play,score
    from minigo_lab.training.model import Adapter
    from minigo_lab.search.mcts import choose
    import random
    with engine.lock:
        net=Adapter(engine,engine.champion)
        version=engine.champion_version
    games=[]
    with Session() as kata:
        for mini_color in (1,-1):
            b=EMPTY;seen={b};side=1;passes=0;moves=[];rng=random.Random(6311)
            for turn in range(plies):
                if side==mini_color:
                    k,new,_=choose(b,side,seen,passes,turn,net,rng,simulations=24)
                else:
                    k=point(kata.choose(moves))
                    outcome=play(b,k,side,seen) if k!=PASS else (b,None)
                    if outcome is None:raise ValueError("KataGo 与 MiniGo 的合法落子判定不一致，已停止这次测试。")
                    new=outcome[0]
                moves.append(["B" if side==1 else "W",coord(k)])
                b=new;seen.add(b)
                passes=passes+1 if k==PASS else 0
                if passes==2:break
                side=-side
            a,z=score(b)
            games.append({"color":"黑" if mini_color==1 else "白","moves":len(moves),"black":a,"white":z,
                          "result":None if passes!=2 else ((a>z)-(a<z))*mini_color})
    return {"version":version,"games":games,"visits":24}
