# transport/protocol.py
import msgpack
import numpy as np

# --- Numpy 序列化辅助函数 ---
def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj

def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj

# --- 对外暴露的接口 ---
def packb(data): 
    """将 Python/Numpy 对象打包为二进制"""
    return msgpack.packb(data, default=pack_array, use_bin_type=True)

def unpackb(data): 
    """将二进制解包为 Python/Numpy 对象"""
    return msgpack.unpackb(data, object_hook=unpack_array, raw=False)