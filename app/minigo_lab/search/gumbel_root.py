"""Experimental Gumbel root allocation for a small, fixed simulation budget."""
import math

class RootPlan:
    def __init__(self,edges,budget,rng):
        self.edges=edges
        self.budget=budget
        self.done=0
        self.noisy={}
        for k,(_,prior,_) in edges.items():
            u=max(1e-12,min(1-1e-12,rng.random()))
            self.noisy[k]=math.log(max(prior,1e-12))-math.log(-math.log(u))
        # Sample without replacement; retain enough budget to revisit finalists.
        self.active=sorted(edges,key=self.noisy.__getitem__,reverse=True)[:max(1,min(6,budget//2))]
        self.start={}
        self.quota=0
        self.round()

    def stats(self,k):
        child=self.edges[k][2]
        return (child.visits,child.total) if child else (0,0.)

    def rank(self,k):
        n,w=self.stats(k)
        return self.noisy[k]+3*(w/n if n else 0.)

    def round(self):
        self.start={k:self.stats(k)[0] for k in self.active}
        rounds=max(1,math.ceil(math.log2(len(self.active))))
        self.quota=max(1,(self.budget-self.done)//(len(self.active)*rounds))

    def select(self,reserved):
        while self.done<self.budget:
            need=[k for k in self.active if self.stats(k)[0]-self.start[k]<self.quota]
            if not need:
                self.active=sorted(self.active,key=self.rank,reverse=True)[:max(1,(len(self.active)+1)//2)]
                self.round()
                continue
            for k in need:
                child=self.edges[k][2]
                if self.stats(k)[0]+reserved.get(id(child),0)-self.start[k]<self.quota:return k
            return None
        return None

    def winner(self):
        return max(self.active,key=self.rank)

    def policy(self,options,net_value):
        scores={}
        for k,(_,prior,_) in self.edges.items():
            n,w=self.stats(k)
            scores[k]=math.log(max(prior,1e-12))+3*(w/n if n else net_value)
        top=max(scores.values())
        weights=[math.exp(scores[k]-top) if k in scores else 0. for k in options]
        total=sum(weights)
        return tuple(v/total for v in weights)
