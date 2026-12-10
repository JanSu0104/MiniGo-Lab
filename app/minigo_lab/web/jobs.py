"""One registry maps UI action names to their background handlers and progress."""
from dataclasses import dataclass
from importlib import import_module

@dataclass(frozen=True)
class Job:
    module: str
    function: str
    scope: str="engine"
    progress: str=""
    slots: int=0
    key: str=""

REPORTS={
    "bench":Job("training.engine","evaluate"),
    "endgame":Job("core.endgame","audit","data"),
    "strength":Job("evaluation.strength","run",progress="strength_progress",slots=6),
    "kata-review":Job("evaluation.kata_engine","review","data"),
    "kata-bench":Job("evaluation.kata_engine","benchmark"),
    "kata-teach":Job("evaluation.kata_coach","run",progress="coach_progress",slots=12),
    "kata-strength":Job("evaluation.kata_coach","match",progress="coach_progress",slots=6),
    "kata-territory":Job("evaluation.kata_territory","run",progress="experiment_progress",slots=10),
    "gumbel-check":Job("evaluation.gumbel_check","run",progress="experiment_progress",slots=6),
    "rescue-build":Job("evaluation.rescue_curriculum","build",progress="rescue_progress",key="rescue_summary"),
    "rescue-check":Job("evaluation.rescue_curriculum","verify",progress="rescue_progress",key="rescue_report"),
}
STATE_ACTIONS=frozenset(REPORTS)|{"train-start","train-stop","train-next","progress"}

def run(name,engine,data,notify):
    item=REPORTS[name]
    handler=getattr(import_module("minigo_lab."+item.module),item.function)
    source=data if item.scope=="data" else engine
    if item.progress:
        def update(done,total):
            notify(item.progress,done,total)
        update(0,item.slots)
        result=handler(source,update)
    else:
        result=handler(source)
    return item.key or name,result
