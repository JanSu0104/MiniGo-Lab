"""Optional native atari scan; legality, positional superko and score stay unchanged."""
import ctypes as C
from array import array
from struct import Struct
import os
from pathlib import Path
from minigo_lab.core.board import PASS,group
_Row=C.c_uint16*PASS
class _Result(C.Structure):
    _fields_=[("count",_Row*2),("order",_Row*2),("length",C.c_uint16*2)]

_scan=None
if os.environ.get("MINIGO_NATIVE_RULES","1")!="0":
    try:
        lib=C.CDLL(str((Path(__file__).with_name("native")/"minigo_rules.dylib")))
        _scan=lib.minigo_atari
        _scan.argtypes=[C.c_char_p,C.c_int,C.POINTER(_Result)]
        _scan.restype=None
    except (OSError,AttributeError):pass

_moves=None
if _scan is not None and os.getenv("MINIGO_NATIVE_MOVES","1")!="0":
    try:
        _moves=lib.minigo_moves
        _moves.argtypes=[C.c_char_p,C.c_int,C.POINTER(C.c_uint16),C.c_int,C.c_void_p,C.c_void_p]
        _moves.restype=None
    except AttributeError:pass

_BOARD_TABLE=bytes((p+1)&255 for p in range(256))
_STONES=Struct(f"{PASS}b")
def native_candidates(board,side,seen,points,limit,details):
    """Preserve candidate order and Python's positional superko membership."""
    if _moves is None or len(board)!=PASS or side not in (1,-1):return None
    if not points:return {}
    raw=array("b",board).tobytes().translate(_BOARD_TABLE)
    selected={}
    for start in range(0,len(points),24):
        keys=points[start:start+24]
        n=len(keys)
        moves=(C.c_uint16*n)(*keys)
        boards=C.create_string_buffer(n*PASS)
        features=(C.c_uint8*(3*n))()
        _moves(raw,side,moves,n,boards,features)
        for i,k in enumerate(keys):
            liberties,captured,friends=features[3*i:3*i+3]
            if not liberties:continue
            state=_STONES.unpack_from(boards,i*PASS)
            if state in seen:continue
            selected[k]=state
            if details is not None:
                details[k]=(1.,captured/6,liberties/6,float(liberties==1),friends/4,0.,0.)
            if len(selected)==limit:return selected
    return selected

_planes=None
if _scan is not None and os.getenv("MINIGO_NATIVE_PLANES","1")!="0":
    try:
        _planes=lib.minigo_planes
        _planes.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_void_p]
        _planes.restype=None
    except AttributeError:pass

def native_planes(inputs):
    if _planes is None or not inputs:return None
    n=len(inputs)
    if any(len(board)!=PASS or side not in (1,-1) for board,side,_ in inputs):return None
    boards=b"".join(b if isinstance(b,bytes) else array("b",b).tobytes().translate(_BOARD_TABLE) for b,_,_ in inputs)
    flags=bytes(elt for _,side,passes in inputs for elt in (side&255,int(passes>0)))
    out=bytearray(n*5*PASS*4)
    ptr=(C.c_char*len(out)).from_buffer(out)
    _planes(boards,flags,n,ptr)
    return out

def native_available():
    return _scan is not None

def plain(board,side):
    attacked={};saved={};visited=set()
    for i,c in enumerate(board):
        if not c or i in visited:continue
        stones,libs=group(board,i);visited.update(stones)
        if len(libs)==1:
            dst=saved if c==side else attacked
            k=next(iter(libs));dst[k]=dst.get(k,0)+len(stones)
    return attacked,saved

def endangered(board,side):
    if _scan is None:return plain(board,side)
    result=_Result()
    if len(board)!=PASS or side not in (1,-1):raise ValueError("棋盘格式错误。")
    _scan(array("b",board).tobytes().translate(_BOARD_TABLE),side,C.byref(result))
    return tuple({k:result.count[i][k] for k in result.order[i][:result.length[i]]} for i in range(2))
