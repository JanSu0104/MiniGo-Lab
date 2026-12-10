"""One randomly chosen dihedral symmetry per training sample."""
from minigo_lab.core.board import N, PASS

def _index(k,t):
    y,x=divmod(k,N)
    if t&4:x=N-1-x
    for _ in range(t&3):y,x=x,N-1-y
    return y*N+x

FORWARD=tuple(tuple(_index(k,t) for k in range(PASS))+(PASS,) for t in range(8))
INVERSE=tuple(tuple(sorted(range(PASS),key=mapping.__getitem__)) for mapping in FORWARD)

def augment(state,legal,move,t):
    if not t:return state,legal,move
    board,side,passes=state
    indices=INVERSE[t]
    moved=(bytes(board[k] for k in indices) if isinstance(board,bytes)
           else tuple(board[k] for k in indices))
    mapping=FORWARD[t]
    # Keep option order unchanged, so a teacher's target weights stay aligned.
    return (moved,side,passes),tuple(mapping[k] for k in legal),mapping[move]
