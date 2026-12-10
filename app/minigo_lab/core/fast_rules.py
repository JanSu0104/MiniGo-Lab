"""Optional native atari scan; legality, positional superko and score stay unchanged."""
import ctypes as C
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
    _scan(bytes(x+1 for x in board),side,C.byref(result))
    return tuple({k:result.count[i][k] for k in result.order[i][:result.length[i]]} for i in range(2))
