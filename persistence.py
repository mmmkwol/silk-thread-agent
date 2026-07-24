"""线程安全、抗中断的本地文件持久化辅助。"""

import json
import os
import tempfile
import threading


_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def file_lock(path: str) -> threading.RLock:
    """返回指定文件在当前进程内共享的重入锁。"""
    key = os.path.normcase(os.path.abspath(path))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def atomic_write_text(path: str, content: str, encoding: str = "utf-8"):
    """先完整写入同目录临时文件，再原子替换目标文件。"""
    target = os.path.abspath(path)
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".tmp_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, target)
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path: str, data):
    """以UTF-8格式原子保存JSON。调用者负责在读改写事务外持锁。"""
    content = json.dumps(data, ensure_ascii=False, indent=2)
    atomic_write_text(path, content)
