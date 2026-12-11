"""PyTorch policy/value net and a shared batched CPU/MPS evaluator."""
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import RLock, Thread
from weakref import WeakKeyDictionary
import math
import os
import random
import tempfile
import time

import torch
from torch import nn
from torch.nn import functional as F
from minigo_lab.core import game as legacy
from minigo_lab.core.board import N, PASS
from minigo_lab.core.fast_rules import native_planes
from minigo_lab.training.symmetry import augment
from minigo_lab.training.inference_cache import InferenceCache

FORMAT = 1

class PolicyValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(5, 24, 3, padding=1)
        self.block = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(24, 24, 3, padding=1))
        self.points = nn.Conv2d(24, 1, 1)
        self.pass_head = nn.Linear(24, 1)
        self.value = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, planes):
        x = self.stem(planes).relu()
        x = (x + self.block(x)).relu()
        pooled = x.mean(dim=(2, 3))
        return torch.cat((self.points(x).flatten(1), self.pass_head(pooled)), dim=1), self.value(pooled).flatten().tanh()

def device_for(choice):
    if choice == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS 不可用，请以 --device cpu 启动，或检查 VS Code 的 Python 环境。")
    return "mps" if choice != "cpu" and torch.backends.mps.is_available() else "cpu"

def encode(inputs):
    native=native_planes(inputs)
    if native is not None:return torch.frombuffer(native,dtype=torch.float32).reshape(-1,5,N,N)
    raw=bytearray().join(b if isinstance(b,bytes) else bytes(v+1 for v in b) for b,_,_ in inputs)
    boards=torch.frombuffer(raw,dtype=torch.uint8).reshape(-1,N,N)
    side=torch.tensor([s[1] for s in inputs],dtype=torch.int8).reshape(-1,1,1)
    pas = torch.tensor([s[2] > 0 for s in inputs]).reshape(-1, 1, 1)
    return torch.stack((boards == 1+side, boards == 1-side, boards == 1,
                        pas.expand_as(boards), (side == 1).expand_as(boards)), dim=1).float()

def cpu_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_tree(v) for v in obj)
    return obj

@dataclass(frozen=True)
class Sample:
    state: tuple
    legal: tuple
    move: int
    reward: float
    imitate: bool
    target: tuple | None = None
    learn_value: bool = True

class Adapter:
    tactical = True

    def __init__(self, backend, name):
        self.backend, self.name = backend, name

    def forward(self, b, side, passes, legal):
        state = (b, side, passes)
        logits, value = self.backend.predict(self.name, state)
        top = max(logits[k] for k in legal)
        exp = [math.exp(logits[k] - top) for k in legal]
        denom = sum(exp)
        return state, value, [x / denom for x in exp]

    def position_value(self, b, side, passes):
        return self.backend.predict(self.name, (b, side, passes))[1]

class Backend:
    def __init__(self, data, device):
        self.data, self.device = data, device
        self.lock = RLock()
        self.learn_lock=RLock()
        self.learn_device='cpu'
        self.queue = Queue()
        self.augment_training=os.environ.get("MINIGO_AUGMENT","1")!="0"
        self.cache=InferenceCache()
        self.cpu_copies=WeakKeyDictionary()
        try:self.cpu_batch_max=max(0,min(16,int(os.environ.get("MINIGO_SMALL_BATCH_CPU","8"))))
        except ValueError:self.cpu_batch_max=8
        self.cpu_boards=0
        self.mps_boards=0
        self.compute_total=0.
        # Keep the optional timings aggregated per batch, not per board.
        self.profile_inference=True
        self.encode_total=self.network_total=self.unpack_total=self.reply_total=0.
        self.fill_total=0.
        self.bucket_count=0
        self.learn_seconds=0.
        self.save_seconds=0.
        self.save_count=0
        self.session_updates=0
        self.cache_enabled=False
        self.queue_requests=0
        self.batch_count = 0
        self.batch_wait=.0015
        self.batch_target=64
        self.batch_samples = 0
        self.batch_wait_total=0.
        self.batch_waves=0
        self.batch_wave_samples=0
        self.last_loss = None
        self.games = 0
        self.updates = 0
        self.teacher_samples = 0
        self.rescue_samples = 0
        self.champion_version = 0
        self.champion = self.new_model()
        self.trial = self.new_model()
        self.models = {}
        self.reload()
        self.thread = Thread(target=self._serve, daemon=True, name="minigo-torch-inference")
        self.thread.start()

    def reload(self):
        # Caller holds the directory's writer lock (except initial read-only startup).
        with self.lock:
            champion=self.new_model()
            trial=self.new_model(self.learn_device)
            optimizer=torch.optim.AdamW(trial.parameters(),lr=0.0007)
            c=self.read(self.path("champion")) if self.path("champion").is_file() else None
            t=self.read(self.path("candidate")) if self.path("candidate").is_file() else None
            version=c["games"] if c else 0
            if c:
                champion.load_state_dict(c["model"])
            if t:
                if t["games"]<version:
                    raise ValueError("候选存档早于现役模型，已停止以保护原进度。")
                trial.load_state_dict(t["model"])
                optimizer.load_state_dict(t["optimizer"])
            else:
                trial.load_state_dict(champion.state_dict())
            self.champion,self.trial,self.optimizer=champion,trial,optimizer
            self.champion_version=version
            self.games=t["games"] if t else version
            self.updates=t["updates"] if t else c["updates"] if c else 0
            self.last_loss=t.get("last_loss") if t else None
            preview=self.new_model()
            preview.load_state_dict(cpu_tree(trial.state_dict()))
            self.preview=preview
            self.preview_version=self.games
            self.preview_updates=self.updates
            for k in list(self.models):
                if k.startswith("lane:") or k=="challenger":self.models.pop(k,None)
            self.models.update(trial=preview,champion=champion)

    def new_model(self,device=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            return PolicyValue().to(device or self.device).eval()

    def path(self, name):
        return self.data / (name + ".pt")

    def read(self, path):
        doc = torch.load(path, map_location="cpu", weights_only=True)
        if doc["format"] != FORMAT or not isinstance(doc["games"], int) or doc["games"] < 0:
            raise ValueError(f"不支持的模型文件：{path.name}")
        return doc

    def document(self,model,games,optimizer=False):
        doc = {"format": FORMAT, "games": games, "model": cpu_tree(model.state_dict()), "updates": self.updates, "last_loss": self.last_loss}
        if optimizer:
            doc["optimizer"] = cpu_tree(self.optimizer.state_dict())
        return doc

    def save(self,name,model,games,optimizer=False):
        self.write_document(name,self.document(model,games,optimizer))

    def write_document(self,name,doc):
        self.data.mkdir(parents=True,exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.data, prefix=".weights-", delete=False) as handle:
                temp = Path(handle.name)
                torch.save(doc, handle)
                handle.flush()
                os.fsync(handle.fileno())
            temp.replace(self.path(name))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def configure_batching(self, writers):
        self.batch_target=max(1,min(48,writers))
        self.batch_wait=.00035 if writers<=4 else .00065 if writers<=12 else (.00055 if self.device=="mps" else .001)

    def inference_stats(self):
        return {"batches":self.batch_count,"boards":self.batch_samples,
                "queue_ms":round(1000*self.batch_wait_total/max(self.queue_requests,1),3),
                "cpu_boards":self.cpu_boards,"mps_boards":self.mps_boards,
                "forward_ms":round(1000*self.compute_total/max(self.batch_count,1),3),
                "fill_ms":round(1000*self.fill_total/max(self.bucket_count,1),3),
                "encode_ms":round(1000*self.encode_total/max(self.batch_count,1),3),
                "network_ms":round(1000*self.network_total/max(self.batch_count,1),3),
                "unpack_ms":round(1000*self.unpack_total/max(self.batch_count,1),3),
                "reply_ms":round(1000*self.reply_total/max(self.batch_count,1),3),
                "learn_ms":round(1000*self.learn_seconds/max(self.session_updates,1),2),
                "save_ms":round(1000*self.save_seconds/max(self.save_count,1),2),
                "cache_requests":self.cache.requests,"cache_hits":self.cache.hits,"cache_joined":self.cache.joined,
                "waves":self.batch_waves,"wave_boards":self.batch_wave_samples}

    def submit_inference(self,tasks,*,wave=False):
        now=time.monotonic()
        if wave:
            self.batch_waves+=1
            self.batch_wave_samples+=len(tasks)
        for name,state,future,legal in tasks:self.queue.put((name,state,future,legal,now))

    def predict(self, name, state):
        result = Future()
        self.submit_inference([(name,state,result,None)])
        return result.result()

    def _serve(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            bucket = [first]
            opened=time.monotonic()
            end = opened + self.batch_wait
            shutdown = False
            while len(bucket) < self.batch_target:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    task = self.queue.get(timeout=remaining)
                except Empty:
                    break
                if task is None:
                    shutdown = True
                    break
                bucket.append(task)
            if self.profile_inference:
                self.bucket_count+=1
                self.fill_total+=time.monotonic()-opened
            groups = {}
            missing = []
            with self.lock:
                for name,state,future,legal,submitted in bucket:
                    model=self.models.get(name) if isinstance(name,str) else name
                    if model is None:missing.append((name,future))
                    else:groups.setdefault(model,[]).append((state,future,legal,submitted))
            for name,future in missing:
                future.set_exception(KeyError(name))
            for model, rows in groups.items():
                try:
                    self.batch_wait_total+=sum(time.monotonic()-row[3] for row in rows)
                    self.queue_requests+=len(rows)
                    if self.cache_enabled:
                        cached,misses=self.cache.partition(model,rows)
                        for row,line in cached:self._reply_inference(row,line)
                        pending=list(misses.items())
                    else:
                        pending=[(None,[row]) for row in rows]
                    if not pending:continue
                    started=time.monotonic()
                    runner,device=self._runner(model,len(pending))
                    with torch.inference_mode():
                        encoded=encode([group[0][0] for _,group in pending]).to(device)
                        stamp=time.monotonic() if self.profile_inference else 0
                        logits,values=runner(encoded)
                        output=torch.cat((values[:,None],logits),dim=1).cpu()
                        synced=time.monotonic() if self.profile_inference else 0
                        packed=output.tolist()
                        if self.profile_inference:
                            self.encode_total+=stamp-started
                            self.network_total+=synced-stamp
                            self.unpack_total+=time.monotonic()-synced
                        self.batch_count+=1
                        self.batch_samples+=len(pending)
                        if device=="mps":self.mps_boards+=len(pending)
                        else:self.cpu_boards+=len(pending)
                        self.compute_total+=time.monotonic()-started
                    replying=time.monotonic() if self.profile_inference else 0
                    for (key,waiters),line in zip(pending,packed):
                        if key is not None:line=self.cache.remember(key,line)
                        for row in waiters:self._reply_inference(row,line)
                    if self.profile_inference:self.reply_total+=time.monotonic()-replying
                except Exception as exc:
                    for _,future,_,_ in rows:
                        if not future.done():future.set_exception(exc)
            if shutdown:
                return

    def _runner(self,model,count):
        if self.device!="mps" or count>self.cpu_batch_max:return model,self.device
        copy=self.cpu_copies.get(model)
        if copy is None:
            copy=self.new_model("cpu")
            copy.load_state_dict(cpu_tree(model.state_dict()))
            self.cpu_copies[model]=copy
        return copy,"cpu"

    @staticmethod
    def _reply_inference(row,line):
        _,f,legal,_=row
        if not f.done():
            f.set_result((list(line[1:]) if legal is None else [line[k+1] for k in legal],line[0]))

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def train(self, samples):
        if not samples:
            return
        started=time.monotonic()
        if self.augment_training:
            rng=random.Random(self.updates ^ 0x7C460EA7)
            rows=[augment(s.state,s.legal,s.move,rng.randrange(8)) for s in samples]
        else:
            rows=[(s.state,s.legal,s.move) for s in samples]
        states = encode([state for state,_,_ in rows]).to(self.learn_device)
        mask = torch.zeros((len(samples), PASS+1), dtype=torch.bool)
        for i, (_,legal,_) in enumerate(rows):
            mask[i, list(legal)] = True
        mask = mask.to(self.learn_device)
        labels=torch.zeros((len(samples),PASS+1),dtype=torch.float32)
        weights=torch.zeros(len(samples),dtype=torch.float32)
        teacher=0
        for i,(sample,(_,legal,move)) in enumerate(zip(samples,rows)):
            if sample.target is not None:
                labels[i,list(legal)]=torch.tensor(sample.target,dtype=torch.float32)
                weights[i]=1.
                teacher+=1
            elif sample.imitate:
                labels[i,move]=1.
                weights[i]=1.
        labels=labels.to(self.learn_device)
        weights=weights.to(self.learn_device)
        rewards = torch.tensor([s.reward for s in samples], device=self.learn_device)
        with self.learn_lock:
            self.optimizer.zero_grad(set_to_none=True)
            logits, values = self.trial(states)
            logp=F.log_softmax(logits.masked_fill(~mask,-1e4),dim=1)
            per=-(labels*logp).sum(dim=1)
            policy_loss=(per*weights).sum()/weights.sum().clamp_min(1.)
            tactical=sum(not s.learn_value for s in samples)
            if tactical:
                include=torch.tensor([s.learn_value for s in samples],dtype=torch.bool,device=self.learn_device)
                value_loss=F.mse_loss(values[include],rewards[include]) if tactical<len(samples) else values.sum()*0
            else:value_loss=F.mse_loss(values,rewards)
            loss = policy_loss + 0.5 * value_loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("训练损失出现非有限数值，未写入新的检查点。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.trial.parameters(), 2.0)
            self.optimizer.step()
            self.updates += 1
            self.teacher_samples += teacher
            self.rescue_samples += tactical
            self.last_loss = round(loss.item(), 3)
            self.session_updates+=1
            self.learn_seconds+=time.monotonic()-started
