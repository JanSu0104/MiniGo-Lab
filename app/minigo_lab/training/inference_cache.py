"""Small bounded cache of network outputs, never rule or search-tree state."""
from array import array
from collections import OrderedDict
from weakref import ref

class InferenceCache:
    def __init__(self,capacity=2048):
        self.capacity=capacity
        self.entries=OrderedDict()
        self.hits=0
        self.requests=0
        self.joined=0

    @staticmethod
    def key(model,state):
        board,side,passes=state
        raw=board if isinstance(board,bytes) else bytes(x+1 for x in board)
        # Match the exact input planes. Model objects are immutable inference snapshots.
        return ref(model),raw,side,bool(passes)

    def partition(self,model,rows):
        cached=[]
        misses={}
        for row in rows:
            key=self.key(model,row[0])
            self.requests+=1
            if (hit:=self.entries.get(key)) is not None:
                self.entries.move_to_end(key)
                self.hits+=1
                cached.append((row,hit))
            else:
                waiters=misses.setdefault(key,[])
                if waiters:self.joined+=1
                waiters.append(row)
        return cached,misses

    def remember(self,key,line):
        packed=array("f",line)
        self.entries[key]=packed
        self.entries.move_to_end(key)
        if len(self.entries)>self.capacity:self.entries.popitem(last=False)
        return packed
