"""Ordered background SGF + model commits recoverable after a process crash."""
import hashlib
from minigo_lab.core import game as ai
from minigo_lab.core.board import EMPTY,PASS,play

def replay_deltas(moves):
    board=EMPTY
    seen={board}
    deltas=[]
    for side,k in moves:
        new=board
        if k!=PASS:
            new=play(board,k,side,seen)[0]
            seen.add(new)
        deltas.append([(i,x) for i,x in enumerate(new) if x!=board[i]])
        board=new
    return deltas

def finish_bundle(engine,journal,doc,*,attach_replay=False):
    records=doc["bundle_games"]
    if not records or [r["version"] for r in records]!=list(range(records[0]["version"],doc["games"]+1)):
        raise ValueError("训练待恢复批次编号不完整。")
    for row in records:
        canonical=engine.data/"棋谱"/("training-%08d.sgf"%row["version"])
        mark="C[B"+row["token"]+"]"
        matches=lambda p:p.is_file() and mark in p.read_text(encoding="utf-8")
        if matches(canonical):
            saved=canonical
        else:
            kept=[p for p in canonical.parent.glob(canonical.stem+"-保留-*.sgf") if matches(p)] if canonical.exists() else []
            saved=kept[0] if kept else ai.sgf(canonical.parent,(row["winner"],row["score"],row["moves"],None),
                                              False,training_game=row["version"],bundle_token=row["token"])
        row["saved"]=saved.name
        if attach_replay:row["deltas"]=replay_deltas(row["moves"])
    if doc.get("gate_boundary"):
        name=f'qualification-{doc["games"]:08d}'
        if not engine.path(name).exists():
            engine.write_document(name,{k:v for k,v in doc.items() if k not in ("optimizer","bundle_games","gate_boundary")})
    journal.replace(engine.path("candidate"))
    return records

def save_bundle(engine,doc,records,boundary):
    rows=[dict(row,token=hashlib.sha256(repr((row["version"],row["winner"],row["score"],row["moves"])).encode()).hexdigest()[:24]) for row in records]
    name=f'pending-batch-{doc["games"]:09d}'
    journal=engine.path(name)
    if journal.exists():raise RuntimeError("检测到尚未恢复的批次。")
    doc=dict(doc,bundle_games=rows,gate_boundary=boundary)
    engine.write_document(name,doc)
    return finish_bundle(engine,journal,doc,attach_replay=True)

def recover_pending(engine):
    for journal in sorted(engine.data.glob("pending-batch-*.pt")):
        doc=engine.read(journal)
        candidate=engine.path("candidate")
        committed=engine.read(candidate)["games"] if candidate.is_file() else engine.read(engine.path("champion"))["games"] if engine.path("champion").is_file() else 0
        if doc["games"]<=committed:
            journal.unlink()
            continue
        if doc["bundle_games"][0]["version"]!=committed+1:
            raise RuntimeError("待恢复批次与存档不相连，已停止以保护进度。")
        finish_bundle(engine,journal,doc)
