"""第 13 章: 質問を優先するロック（iKnow の ModelLock を簡略化したもの）を、モデルを使わずに動かしてみる。

取り込みの 1 単位（埋め込み 32 件）を、実測した 1.2 秒前後の sleep で代用する。
"""
import threading
import time
from contextlib import contextmanager

UNIT_SEC = 1.2  # ch14_resident.py で測った「埋め込み 32 件」の時間の近く


class ModelLock:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._fg_requests = 0  # 要求中または保持中の質問の数
        self._fg_held = False
        self._bg_active = False

    @contextmanager
    def foreground(self):
        """質問。呼んだ瞬間に「質問が待っている」印を立て、実行中の取り込みの単位が終わったら取る。"""
        with self._cond:
            self._fg_requests += 1
            self._cond.wait_for(lambda: not self._bg_active and not self._fg_held)
            self._fg_held = True
        try:
            yield
        finally:
            with self._cond:
                self._fg_held = False
                self._fg_requests -= 1
                self._cond.notify_all()

    @contextmanager
    def background(self):
        """取り込みの 1 単位。質問が待っている間・実行中の間は始めない。"""
        with self._cond:
            self._cond.wait_for(lambda: self._fg_requests == 0 and not self._bg_active)
            self._bg_active = True
        try:
            yield
        finally:
            with self._cond:
                self._bg_active = False
                self._cond.notify_all()


T0 = time.perf_counter()


def log(message: str) -> None:
    print(f"{time.perf_counter() - T0:5.2f} 秒  {message}", flush=True)


def ingest(lock: ModelLock, units: int) -> None:
    for n in range(1, units + 1):
        # 単位の合間に別の処理を挟まず、すぐ次の単位のロックを取りに行く（実際の取り込みのループに近い）
        with lock.background():
            log(f"取り込み: 単位 {n} を開始")
            time.sleep(UNIT_SEC)


def ask(lock: ModelLock, delay: float, work_sec: float) -> None:
    time.sleep(delay)
    log("質問: ロックを要求")
    requested = time.perf_counter()
    with lock.foreground():
        log(f"質問: ロックを取得（待ち {time.perf_counter() - requested:.2f} 秒）。検索と生成を開始")
        time.sleep(work_sec)
        log("質問: 回答を終えてロックを解放")


class PlainLock:
    """比較用: 優先度の無い普通のロック（threading.Lock）を同じ口で使う。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @contextmanager
    def foreground(self):
        with self._lock:
            yield

    @contextmanager
    def background(self):
        with self._lock:
            yield


if __name__ == "__main__":
    import sys

    lock = PlainLock() if "--plain" in sys.argv else ModelLock()
    print(f"ロック: {type(lock).__name__}")
    workers = 2 if "--workers2" in sys.argv else 1
    print(f"取り込みのスレッド数: {workers}")
    threads = [threading.Thread(target=ingest, args=(lock, 5)) for _ in range(workers)]
    threads.append(threading.Thread(target=ask, args=(lock, 1.5, 2.0)))  # 単位 2 の途中で質問が来る
    for t in threads:
        t.start()
    for t in threads:
        t.join()
