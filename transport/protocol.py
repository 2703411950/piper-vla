# transport/protocol.py
import pickle

class SimpleSerializer:
    @staticmethod
    def pack(data) -> bytes:
        """将对象序列化为二进制"""
        return pickle.dumps(data)

    @staticmethod
    def unpack(data: bytes):
        """将二进制反序列化为对象"""
        return pickle.loads(data)