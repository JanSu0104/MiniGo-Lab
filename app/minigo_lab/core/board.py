#!/usr/bin/env python3
"""Pure Python 19×19 rules, board state, positional superko and area score."""

N = 19
PASS = N*N
LIMIT = 750
NEAR = tuple(tuple(y*N+x for y,x in ((i//N-1,i%N),(i//N+1,i%N),(i//N,i%N-1),(i//N,i%N+1)) if 0<=y<N and 0<=x<N) for i in range(PASS))
ZERO = (0.,)*7
EMPTY = (0,)*PASS

def group(b,p):
    todo=[p]; stones={p}; libs=set()
    while todo:
        q=todo.pop()
        for a in NEAR[q]:
            if b[a]==0: libs.add(a)
            elif b[a]==b[p] and a not in stones: stones.add(a); todo.append(a)
    return stones,libs

def group_up_to(board, start, limit):
    """Find all stones when under the limit; otherwise cap liberty traversal."""
    stones = {start}
    pending = [start]
    liberties = set()
    color = board[start]
    while pending:
        for point in NEAR[pending.pop()]:
            value = board[point]
            if value == 0:
                liberties.add(point)
                if len(liberties) == limit:
                    return stones, liberties
            elif value == color and point not in stones:
                stones.add(point)
                pending.append(point)
    return stones, liberties

def play(board,p,color,seen):
    if board[p]: return None
    b=list(board); b[p]=color; captured=0
    for q in NEAR[p]:
        if b[q]!=-color: continue
        stones,libs=group_up_to(b,q,1)
        if not libs:
            captured+=len(stones)
            for s in stones: b[s]=0
    _,libs=group_up_to(b,p,6)
    new=tuple(b)
    if not libs or new in seen: return None
    return new,(1.,min(captured,6)/6,min(len(libs),6)/6,float(len(libs)==1),sum(board[q]==color for q in NEAR[p])/4,0.,0.)

def score(board):
    totals={1:board.count(1),-1:board.count(-1)+0.5}
    visited=set()
    for p,c in enumerate(board):
        if c or p in visited: continue
        region={p}; todo=[p]; border=set()
        while todo:
            for q in NEAR[todo.pop()]:
                if board[q]: border.add(board[q])
                elif q not in region: region.add(q);todo.append(q)
        visited.update(region)
        if len(border)==1: totals[next(iter(border))]+=len(region)
    return totals[1],totals[-1]


def print_board(b):
    def row(y): return " ".join({1:"●",-1:"○",0:"·"}[v] for v in b[y*N:(y+1)*N])
    print("   "+" ".join("ABCDEFGHJKLMNOPQRST"))
    for y in range(N): print(f"{y+1:>2} "+row(y))
