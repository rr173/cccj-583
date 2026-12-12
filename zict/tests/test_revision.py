"""zict.revision 的测试。

可直接运行(无需 pytest):  python3 zict/tests/test_revision.py
也可由 pytest 收集运行。
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from zict import File
from zict.revision import (
    ABSENT,
    FINALIZED,
    PENDING,
    REVOKED,
    AlreadyEnabledError,
    DuplicateOrderError,
    DuplicateSnapshotError,
    InvalidOrderError,
    NotEnabledError,
    OrderNotPendingError,
    RevisionStore,
    RevisionStoreError,
    UnknownOrderError,
    UnknownSnapshotError,
)


@contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"没有抛出预期的 {exc.__name__}")


class Model:
    """内存参考模型: 按提交顺序应用所有未撤销的单。"""

    def __init__(self, base):
        self.base = {k: bytes(v) for k, v in base.items()}
        self.orders = {}  # no -> [state, items]
        self.seq = []
        self.snaps = {}  # ver -> set(no)

    def submit(self, no, items):
        self.orders[no] = [PENDING, [(k, o, bytes(d)) for k, o, d in items]]
        self.seq.append(no)

    def finalize(self, no):
        self.orders[no][0] = FINALIZED

    def revoke(self, no):
        self.orders[no][0] = REVOKED

    def snapshot(self, ver):
        self.snaps[ver] = {no for no in self.seq if self.orders[no][0] != REVOKED}

    def effective(self):
        return {no for no in self.seq if self.orders[no][0] != REVOKED}

    def content(self, key, only=None):
        buf = bytearray(self.base[key])
        for no in self.seq:
            if only is None:
                # 当前内容: 跳过已撤销的单
                if self.orders[no][0] == REVOKED:
                    continue
            elif no not in only:
                # 留样内容: 严格按留样时固定的单号集合(此后撤销不影响留样)
                continue
            for k, off, data in self.orders[no][1]:
                if k == key:
                    buf[off : off + len(data)] = data
        return bytes(buf)


def make_store(tmp_path, base):
    d = tmp_path / "store"
    f = File(d)
    for k, v in base.items():
        f[k] = v
    return RevisionStore.enable(f), d


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total


def _disjoint(items):
    """裁掉同键相交的项, 得到合法单。"""
    by_key = {}
    for key, off, data in items:
        by_key.setdefault(key, []).append((off, data))
    out = []
    for key, lst in by_key.items():
        lst.sort()
        end = 0
        for off, data in lst:
            if off < end:
                continue
            out.append((key, off, data))
            end = off + len(data)
    return out


# ---------------------------------------------------------------- 基本功能


def test_enable_basic(tmp_path):
    base = {"image": b"\x00" * 100 + b"\x01" * 100, "mask": b"\xff" * 200}
    store, d = make_store(tmp_path, base)
    assert store.lengths == {"image": 200, "mask": 200}
    assert len(store) == 2
    assert set(store) == {"image", "mask"}
    assert "image" in store
    assert store["image"] == base["image"]
    assert store.read("mask", 50, 100) == base["mask"][50:150]
    with raises(RevisionStoreError):
        store["image"] = b"x"
    with raises(RevisionStoreError):
        del store["image"]
    store.close()
    # 重开后内容仍在
    store = RevisionStore(d)
    assert store["mask"] == base["mask"]
    with raises(AlreadyEnabledError):
        RevisionStore.enable(d)
    store.close()
    # 未启用的目录
    plain = tmp_path / "plain"
    File(plain)["x"] = b"1"
    with raises(NotEnabledError):
        RevisionStore(plain)
    assert not RevisionStore.is_enabled(plain)
    assert RevisionStore.is_enabled(d)


def test_enable_accepts_path_and_recovers(tmp_path):
    # 直接传路径
    d = tmp_path / "s1"
    File(d)["k"] = b"v" * 10
    store = RevisionStore.enable(d)
    assert store["k"] == b"v" * 10
    store.close()
    # 模拟上次 enable 中途崩溃(已移走一个键、未写日志), 重试应恢复
    d2 = tmp_path / "s2"
    f = File(d2)
    f["a"] = b"1" * 10
    f["b"] = b"2" * 20
    rev = d2 / ".rev"
    (rev / "data").mkdir(parents=True)
    (rev / "rtxn").mkdir()
    (rev / "base").mkdir()
    os.replace(d2 / f.filenames["a"], rev / "base" / "a")
    store = RevisionStore.enable(d2)
    assert store.lengths == {"a": 10, "b": 20}
    assert store["a"] == b"1" * 10
    assert store["b"] == b"2" * 20
    store.close()


def test_enable_incomplete(tmp_path):
    # enable 在写 init 记录前崩溃: 打开应报 NotEnabledError, 重新 enable 可恢复
    d = tmp_path / "s"
    f = File(d)
    f["a"] = b"1" * 10
    f["b"] = b"2" * 20
    rev = d / ".rev"
    (rev / "data").mkdir(parents=True)
    (rev / "rtxn").mkdir()
    (rev / "base").mkdir()
    os.replace(d / f.filenames["a"], rev / "base" / "a")
    (rev / "journal").write_bytes(b"\x10\x00\x00\x00partial")  # 撕裂的 init 记录
    with raises(NotEnabledError):
        RevisionStore(d)
    store = RevisionStore.enable(d)
    assert store.lengths == {"a": 10, "b": 20}
    assert store["a"] == b"1" * 10
    assert store["b"] == b"2" * 20
    store.close()


def test_submit_and_status(tmp_path):
    base = {"image": b"\x00" * 1000, "mask": b"\x00" * 1000}
    store, d = make_store(tmp_path, base)
    assert store.status(1) == ABSENT
    store.submit(1, [("image", 0, b"AB"), ("mask", 10, b"CD")])
    assert store.status(1) == PENDING
    assert store.read("image", 0, 4) == b"AB\x00\x00"
    assert store.read("mask", 8, 6) == b"\x00\x00CD\x00\x00"
    assert store.orders() == [(1, PENDING)]
    store.finalize(1)
    assert store.status(1) == FINALIZED
    store.submit("B-2", [("image", 100, b"ZZ")])
    store.revoke("B-2")
    assert store.status("B-2") == REVOKED
    assert store.read("image", 100, 2) == b"\x00\x00"
    assert store.orders() == [(1, FINALIZED), ("B-2", REVOKED)]
    store.close()


def test_submit_validation(tmp_path):
    base = {"image": b"\x00" * 100, "mask": b"\x00" * 100}
    store, d = make_store(tmp_path, base)
    with raises(InvalidOrderError):  # 缺键
        store.submit(1, [("nope", 0, b"x")])
    with raises(InvalidOrderError):  # 越界
        store.submit(2, [("image", 50, b"x" * 51)])
    with raises(InvalidOrderError):
        store.submit(3, [("image", -1, b"x")])
    with raises(InvalidOrderError):  # 单内同键区间相交
        store.submit(4, [("image", 0, b"xx"), ("image", 1, b"yy")])
    with raises(InvalidOrderError):  # 替换内容不是字节类
        store.submit(5, [("image", 0, "text")])
    # 全部被整单拒绝: 单号可重用, 内容未变
    for no in (1, 2, 3, 4, 5):
        assert store.status(no) == ABSENT
    assert store["image"] == base["image"]
    store.submit(1, [("image", 0, b"ok")])
    with raises(DuplicateOrderError):
        store.submit(1, [("image", 0, b"again")])
    store.close()


def test_overlap_later_wins(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 100})
    store.submit(1, [("k", 0, b"A" * 50)])
    store.submit(2, [("k", 25, b"B" * 50)])
    assert store.read("k", 0, 100) == b"A" * 25 + b"B" * 50 + b"\x00" * 25
    store.close()


def test_finalize_keeps_position(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 100})
    store.submit(1, [("k", 0, b"A" * 60)])
    store.submit(2, [("k", 30, b"B" * 40)])
    store.finalize(2)
    assert store.read("k", 0, 100) == b"A" * 30 + b"B" * 40 + b"\x00" * 30
    store.finalize(1)  # 定稿保留原来的先后位置
    assert store.read("k", 0, 100) == b"A" * 30 + b"B" * 40 + b"\x00" * 30
    store.close()


def test_revoke_semantics(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 100})
    store.submit(1, [("k", 0, b"A" * 60)])
    store.submit(2, [("k", 30, b"B" * 60)])
    store.revoke(2)  # 撤销上层, 露出下层
    assert store.read("k", 0, 100) == b"A" * 60 + b"\x00" * 40
    store.revoke(1)
    assert store["k"] == b"\x00" * 100
    # 被完全盖住的单撤销后, 再撤上层也不能让它露出
    store.submit(3, [("k", 0, b"C" * 50)])
    store.submit(4, [("k", 0, b"D" * 50)])
    store.revoke(3)
    assert store.read("k", 0, 100) == b"D" * 50 + b"\x00" * 50
    store.revoke(4)
    assert store["k"] == b"\x00" * 100
    store.close()


def test_adjudication_once(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 10})
    store.submit(1, [("k", 0, b"X")])
    store.submit(2, [("k", 1, b"Y")])
    store.finalize(1)
    with raises(OrderNotPendingError):
        store.finalize(1)
    with raises(OrderNotPendingError):
        store.revoke(1)
    store.revoke(2)
    with raises(OrderNotPendingError):
        store.finalize(2)
    with raises(UnknownOrderError):
        store.finalize(999)
    with raises(UnknownOrderError):
        store.revoke("nope")
    store.close()


def test_read_txn_isolation(tmp_path):
    base = {"image": b"\x00" * 100, "mask": b"\x00" * 100}
    store, d = make_store(tmp_path, base)
    other = RevisionStore(d)  # 同目录的第二个句柄(锁串行, 模拟另一进程)
    with store.begin() as txn:
        assert txn.read("image", 0, 4) == b"\x00" * 4
        other.submit(1, [("image", 0, b"\x01" * 100), ("mask", 0, b"\x02" * 100)])
        # 读事务看到开始时的同一版, 即使到最后才读蒙版
        assert txn.read("image", 0, 4) == b"\x00" * 4
        assert txn.read("mask", 0, 4) == b"\x00" * 4
    # 事务外两键同时看到新值(整单原子生效)
    assert store.read("image", 0, 4) == b"\x01" * 4
    assert store.read("mask", 0, 4) == b"\x02" * 4
    with raises(RevisionStoreError):
        txn.read("image", 0, 1)  # 已关闭的事务
    other.close()
    store.close()


def test_snapshots(tmp_path):
    base = {"image": b"\x00" * 100, "mask": b"\x00" * 100}
    store, d = make_store(tmp_path, base)
    store.snapshot("v0")  # 无单时的留样 = 原稿
    store.submit(1, [("image", 0, b"A" * 50), ("mask", 0, b"a" * 50)])
    store.snapshot("v1")  # 含待定单 1
    store.submit(2, [("image", 10, b"B" * 50), ("mask", 10, b"b" * 50)])
    store.finalize(1)
    store.snapshot(2)  # 已定稿 1 + 待定 2
    store.revoke(2)
    store.submit(3, [("image", 90, b"Z" * 10)])
    store.compact()
    assert store.read_snapshot("v0", "image") == base["image"]
    assert store.read_snapshot("v1", "image") == b"A" * 50 + b"\x00" * 50
    assert store.read_snapshot("v1", "mask") == b"a" * 50 + b"\x00" * 50
    assert store.read_snapshot(2, "image", 0, 60) == b"A" * 10 + b"B" * 50
    assert store.read_snapshot(2, "mask", 0, 60) == b"a" * 10 + b"b" * 50
    with raises(DuplicateSnapshotError):
        store.snapshot("v1")
    with raises(UnknownSnapshotError):
        store.read_snapshot("v9", "image")
    store.close()
    # 所有进程退出后重开, 留样仍在
    store = RevisionStore(d)
    assert store.snapshots() == ["v0", "v1", 2]
    assert store.read_snapshot("v1", "image") == b"A" * 50 + b"\x00" * 50
    store.close()


def test_reopen_persistence(tmp_path):
    base = {"image": b"\x00" * 100, "mask": b"\x00" * 100}
    store, d = make_store(tmp_path, base)
    store.submit(1, [("image", 0, b"A" * 10)])
    store.submit(2, [("mask", 0, b"B" * 10)])
    store.finalize(1)
    store.snapshot("s")
    store.close()
    store = RevisionStore(d)
    assert store.status(1) == FINALIZED
    assert store.status(2) == PENDING
    assert store.read("image", 0, 10) == b"A" * 10
    assert store.read_snapshot("s", "mask", 0, 10) == b"B" * 10
    store.revoke(2)
    store.close()
    store = RevisionStore(d)
    assert store.status(2) == REVOKED
    assert store.read("mask", 0, 10) == b"\x00" * 10
    assert store.read_snapshot("s", "mask", 0, 10) == b"B" * 10  # 留样不变
    store.close()


def test_edge_reads(tmp_path):
    store, d = make_store(tmp_path, {"empty": b"", "k": b"\x00" * 10})
    assert store.read("empty") == b""
    assert store.read("k", 10) == b""
    assert store.read("k", 0, 0) == b""
    with raises(ValueError):
        store.read("k", 11)
    with raises(ValueError):
        store.read("k", 0, 11)
    with raises(KeyError):
        store.read("nope")
    store.submit(1, [])  # 空单
    assert store.status(1) == PENDING
    store.submit(2, [("k", 5, b"")])  # 零长修改项
    assert store.read("k", 0, 10) == b"\x00" * 10
    store.submit(3, [("k", 9, b"Z")])  # 键尾
    assert store.read("k", 8, 2) == b"\x00Z"
    store.close()


def test_weird_keys(tmp_path):
    # zict.File 对键做转义; 启用校订模式后这些键仍应正常工作
    base = {"a/b": b"x" * 30, "c d#e": b"y" * 30, "%z": b"z" * 30}
    store, d = make_store(tmp_path, base)
    assert set(store) == set(base)
    store.submit(1, [("a/b", 0, b"Q" * 10), ("%z", 20, b"W" * 10)])
    assert store.read("a/b", 0, 12) == b"Q" * 10 + b"x" * 2
    assert store.read("c d#e") == base["c d#e"]
    store.snapshot("v")
    store.compact()
    store.close()
    store = RevisionStore(d)
    assert store.read("%z", 20, 10) == b"W" * 10
    assert store.read_snapshot("v", "a/b", 0, 10) == b"Q" * 10
    store.close()


# ---------------------------------------------------------------- 崩溃恢复


def test_torn_journal(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 100})
    store.submit(1, [("k", 0, b"A" * 10)])
    store.finalize(1)
    store.close()
    # 人为制造尾部撕裂的日志记录
    with open(d / ".rev" / "journal", "ab") as f:
        f.write(b"\x40\x00\x00\x00" + b"\xde\xad" + b'{"t":"order"')
    store = RevisionStore(d)
    assert store.status(1) == FINALIZED
    assert store.read("k", 0, 10) == b"A" * 10
    store.submit(2, [("k", 0, b"B" * 10)])  # 撕裂尾部被截掉, 可继续校订
    assert store.read("k", 0, 10) == b"B" * 10
    store.close()
    store = RevisionStore(d)
    assert store.read("k", 0, 10) == b"B" * 10
    assert store.status(2) == PENDING
    store.close()


def _crash_child(scenario, path, no):
    """子进程入口: 在 ZICT_REVISION_CRASH 指定的断点被杀。"""
    store = RevisionStore(path)
    if scenario == "submit":
        store.submit(no, [("image", 0, b"\x01" * 128), ("mask", 8, b"\x02" * 64)])
    elif scenario == "compact":
        store.compact()
    store.close()


def _run_crash_child(store_dir, scenario, point, no=1):
    env = dict(os.environ)
    env["ZICT_REVISION_CRASH"] = point
    repo = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, __file__, "--child", scenario, str(store_dir), str(no)],
        env=env,
        capture_output=True,
    )
    assert r.returncode != 0, f"子进程未在断点 {point} 崩溃"


def test_crash_mid_submit(tmp_path):
    base = {"image": b"\x00" * 1024, "mask": b"\x00" * 1024}
    store, d = make_store(tmp_path, base)
    store.close()
    # 断点: 数据文件已改名、日志未写 → 整单不生效, 孤儿文件被清理
    _run_crash_child(d, "submit", "submit.after_data", 1)
    store = RevisionStore(d)
    assert store.status(1) == ABSENT
    assert store["image"] == base["image"]
    assert store["mask"] == base["mask"]
    assert os.listdir(d / ".rev" / "data") == []
    store.submit(1, [("image", 0, b"\x01" * 128), ("mask", 8, b"\x02" * 64)])  # 单号可重用
    assert store.status(1) == PENDING
    store.close()
    # 断点: 日志已写 → 整单生效
    _run_crash_child(d, "submit", "submit.after_journal", 2)
    store = RevisionStore(d)
    assert store.status(2) == PENDING
    assert store.read("image", 0, 128) == b"\x01" * 128
    assert store.read("mask", 8, 64) == b"\x02" * 64
    store.close()


def test_crash_mid_compact(tmp_path):
    base = {"image": b"\x00" * 2048, "mask": b"\x00" * 2048}
    store, d = make_store(tmp_path, base)
    model = Model(base)
    for n in range(1, 7):
        items = [("image", n * 100, bytes([n]) * 200), ("mask", n * 100, bytes([n]) * 200)]
        store.submit(n, items)
        model.submit(n, items)
    store.finalize(2)
    model.finalize(2)
    store.finalize(4)
    model.finalize(4)
    store.snapshot("s1")
    model.snapshot("s1")
    store.close()
    extra = 100
    for point in ("compact.after_files", "compact.after_record", "compact.after_orphans"):
        _run_crash_child(d, "compact", point)
        store = RevisionStore(d)
        # 已确认的结果都在; 单据状态、当前内容和留样相符; 可继续校订
        assert store.status(2) == FINALIZED
        assert store.status(1) == PENDING
        for key in base:
            assert store.read(key) == model.content(key), (point, key)
            assert store.read_snapshot("s1", key) == model.content(key, only=model.snaps["s1"])
        store.submit(extra, [("image", 0, b"\x07" * 50)])
        model.submit(extra, [("image", 0, b"\x07" * 50)])
        extra += 1
        store.compact()  # 再次整理成功
        for key in base:
            assert store.read(key) == model.content(key)
        store.close()


# ---------------------------------------------------------------- 并发


def _mp_finalize(path, no, start, q):
    try:
        store = RevisionStore(path)
        start.wait(10)
        try:
            store.finalize(no)
            q.put("ok")
        except OrderNotPendingError:
            q.put("not-pending")
        store.close()
    except Exception as e:  # pragma: no cover
        q.put(("error", repr(e)))


def test_concurrent_adjudication(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 100})
    store.submit(1, [("k", 0, b"X" * 10)])
    store.close()
    ctx = mp.get_context("fork")
    start = ctx.Event()
    q = ctx.Queue()
    ps = [ctx.Process(target=_mp_finalize, args=(str(d), 1, start, q)) for _ in range(4)]
    for p in ps:
        p.start()
    start.set()
    for p in ps:
        p.join(30)
    results = [q.get(timeout=5) for _ in ps]
    assert sorted(results) == ["not-pending"] * 3 + ["ok"], results
    store = RevisionStore(d)
    assert store.status(1) == FINALIZED
    store.close()


def _mp_reader(path, ready, done, q):
    try:
        store = RevisionStore(path)
        with store.begin() as txn:
            first = txn.read("image", 0, 32)
            ready.set()
            done.wait(20)
            mid = txn.read("mask", 0, 32)
            last = txn.read("image", 0, 32)
        store.close()
        q.put(("ok", first, mid, last))
    except Exception as e:
        q.put(("error", repr(e)))


def _mp_compact(path, q):
    try:
        store = RevisionStore(path)
        store.compact()
        store.close()
        q.put("ok")
    except Exception as e:
        q.put(("error", repr(e)))


def test_multiprocess_readers(tmp_path):
    base = {"image": b"\x00" * 4096, "mask": b"\x00" * 4096}
    store, d = make_store(tmp_path, base)
    store.submit(1, [("image", 0, b"\x01" * 512), ("mask", 0, b"\x02" * 512)])
    store.finalize(1)
    store.close()
    ctx = mp.get_context("fork")
    done = ctx.Event()
    q = ctx.Queue()
    readies = [ctx.Event() for _ in range(3)]
    ps = [ctx.Process(target=_mp_reader, args=(str(d), rd, done, q)) for rd in readies]
    for p in ps:
        p.start()
    for rd in readies:
        assert rd.wait(20), "读事务未能及时打开"
    # 多个读事务保持打开时, 其他进程可以提交、裁决和整理
    store = RevisionStore(d)
    for n in range(2, 12):
        store.submit(n, [("image", 0, bytes([n]) * 512), ("mask", 0, bytes([n]) * 512)])
        store.finalize(n)
    store.close()
    qc = ctx.Queue()
    pc = ctx.Process(target=_mp_compact, args=(str(d), qc))
    pc.start()
    pc.join(30)
    assert qc.get(timeout=5) == "ok"
    done.set()
    for p in ps:
        p.join(30)
    results = [q.get(timeout=5) for _ in ps]
    assert len(results) == 3
    for r in results:
        assert r[0] == "ok", r
        _, first, mid, last = r
        assert first == b"\x01" * 32  # 读事务始终看到开始时的版本
        assert mid == b"\x02" * 32
        assert last == b"\x01" * 32


def _mp_submit(path, lo, hi, q):
    try:
        store = RevisionStore(path)
        for n in range(lo, hi):
            store.submit(n, [("k", n * 10, bytes([n % 256]) * 8)])
        store.close()
        q.put("ok")
    except Exception as e:  # pragma: no cover
        q.put(("error", repr(e)))


def test_concurrent_submits(tmp_path):
    store, d = make_store(tmp_path, {"k": b"\x00" * 4096})
    store.close()
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    ps = [
        ctx.Process(target=_mp_submit, args=(str(d), 1, 21, q)),
        ctx.Process(target=_mp_submit, args=(str(d), 21, 41, q)),
    ]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    results = [q.get(timeout=5) for _ in ps]
    assert results == ["ok", "ok"], results
    store = RevisionStore(d)
    want = bytearray(b"\x00" * 4096)
    for n in range(1, 41):
        want[n * 10 : n * 10 + 8] = bytes([n % 256]) * 8
    assert store.read("k") == bytes(want)
    assert sorted(no for no, _st in store.orders()) == list(range(1, 41))
    store.close()


def test_compact_interleaved_submit(tmp_path):
    base = {"image": b"\x00" * 8192, "mask": b"\x00" * 8192}
    store, d = make_store(tmp_path, base)
    writer = RevisionStore(d)
    errors = []

    def work():
        try:
            for n in range(1, 41):
                writer.submit(
                    n,
                    [("image", n * 100, bytes([n % 256]) * 50), ("mask", n * 100, bytes([n % 256]) * 50)],
                )
        except Exception as e:  # pragma: no cover
            errors.append(e)

    t = threading.Thread(target=work)
    t.start()
    for _ in range(15):
        store.compact()
    t.join()
    assert not errors, errors
    # 整理与写入交错, 一张单都不能丢
    model = Model(base)
    for n in range(1, 41):
        model.submit(
            n,
            [("image", n * 100, bytes([n % 256]) * 50), ("mask", n * 100, bytes([n % 256]) * 50)],
        )
    assert [no for no, _st in store.orders()] == list(range(1, 41))
    for key in base:
        assert store.read(key) == model.content(key)
    writer.close()
    store.close()


# ---------------------------------------------------------------- 随机对照


def test_random_model(tmp_path):
    rng = random.Random(20261212)
    base = {"image": rng.randbytes(4096), "mask": rng.randbytes(2048)}
    store, d = make_store(tmp_path, base)
    model = Model(base)
    open_txns = []  # (txn, 开启时的生效单集合)
    counter = 0
    for step in range(240):
        r = rng.random()
        if r < 0.30:
            counter += 1
            items = []
            for _ in range(rng.randint(1, 3)):
                key = rng.choice(sorted(base))
                klen = len(base[key])
                off = rng.randrange(klen)
                ln = rng.randint(1, min(400, klen - off))
                items.append((key, off, rng.randbytes(ln)))
            items = _disjoint(items)
            store.submit(counter, items)
            model.submit(counter, items)
        elif r < 0.55:
            pend = [no for no in model.seq if model.orders[no][0] == PENDING]
            if pend:
                no = rng.choice(pend)
                if r < 0.45:
                    store.finalize(no)
                    model.finalize(no)
                else:
                    store.revoke(no)
                    model.revoke(no)
        elif r < 0.62:
            ver = f"v{len(model.snaps)}"
            store.snapshot(ver)
            model.snapshot(ver)
        elif r < 0.70:
            store.compact()
        elif r < 0.78:
            store.close()
            store = RevisionStore(d)
        elif r < 0.86:
            open_txns.append((store.begin(), model.effective()))
        elif r < 0.92 and open_txns:
            txn, _ = open_txns.pop(rng.randrange(len(open_txns)))
            txn.close()
        for key in base:  # 当前内容
            assert store.read(key) == model.content(key), f"step {step} key {key}"
        if open_txns:  # 抽一个打开的读事务
            txn, eff = rng.choice(open_txns)
            key = rng.choice(sorted(base))
            klen = len(base[key])
            off = rng.randrange(klen)
            ln = rng.randint(0, min(300, klen - off))
            assert txn.read(key, off, ln) == model.content(key, only=eff)[off : off + ln]
        if model.snaps:  # 抽一个留样
            ver = rng.choice(sorted(model.snaps))
            key = rng.choice(sorted(base))
            assert store.read_snapshot(ver, key) == model.content(key, only=model.snaps[ver])
    for txn, _ in open_txns:
        txn.close()
    store.close()
    # 全部进程退出后重开, 全量校验
    store = RevisionStore(d)
    for key in base:
        assert store.read(key) == model.content(key)
    for ver, eff in model.snaps.items():
        for key in base:
            assert store.read_snapshot(ver, key) == model.content(key, only=eff)
    for no in model.seq:
        assert store.status(no) == model.orders[no][0]
    store.close()


# ---------------------------------------------------------------- 印厂场景


def test_big_scenario(tmp_path):
    """32 MiB 原稿、48 MiB 本地存储预算的印厂场景。

    两键各 16 MiB;连续 128 单,每单在两键上各替换 512 KiB;第 1 单从偏移 0
    开始,此后偶数单从 256 KiB、奇数单从 512 KiB 开始;第 1、64 单提交后各
    立即留样一次;除第 1、127、128 单保持待定外其余全部定稿。读事务结束并
    完成整理后,全部持久文件合计不得超过 48 MiB;重开后仍能按任意顺序撤掉
    这三张单,且两份留样不变。
    """
    KiB = 1 << 10
    MiB = 1 << 20
    KEYLEN = 16 * MiB
    LEN = 512 * KiB
    SEED = 20261212
    KEYS = ("image", "mask")

    def off_of(n):
        return 0 if n == 1 else (256 * KiB if n % 2 == 0 else 512 * KiB)

    def base_bytes(key):
        return random.Random(f"{SEED}:base:{key}").randbytes(KEYLEN)

    def piece(n, key):
        return random.Random(f"{SEED}:order:{n}:{key}").randbytes(LEN)

    def expected(effective):
        out = {}
        for key in KEYS:
            buf = bytearray(base_bytes(key))
            for n in range(1, 129):
                if n in effective:
                    buf[off_of(n) : off_of(n) + LEN] = piece(n, key)
            out[key] = bytes(buf)
        return out

    d = tmp_path / "press"
    f = File(d)
    for key in KEYS:
        f[key] = base_bytes(key)
    store = RevisionStore.enable(f)

    txns = {}
    for n in range(1, 129):
        store.submit(n, [(key, off_of(n), piece(n, key)) for key in KEYS])
        if n == 1:
            store.snapshot("proof-1")
            txns[1] = store.begin()
        if n == 64:
            store.snapshot("proof-64")
            txns[64] = store.begin()
        if 2 <= n <= 126:
            store.finalize(n)
        if n % 16 == 0:
            assert dir_size(d) <= 48 * MiB, f"第 {n} 单后超出 48 MiB"

    # 多个读事务保持打开时, 提交/裁决/整理都能完成
    store.compact()
    exp1 = expected({1})
    exp64 = expected(set(range(1, 65)))
    for key in KEYS:
        assert txns[1].read(key) == exp1[key]
        assert txns[64].read(key) == exp64[key]
    for txn in txns.values():
        txn.close()
    store.compact()

    total = dir_size(d)
    assert total <= 48 * MiB, f"整理后 {total / MiB:.2f} MiB 超出 48 MiB 预算"

    store.close()
    store = RevisionStore(d)
    exp_all = expected(set(range(1, 129)))
    for key in KEYS:
        assert store.read(key) == exp_all[key]
        assert store.read_snapshot("proof-1", key) == exp1[key]
        assert store.read_snapshot("proof-64", key) == exp64[key]
    assert store.status(1) == store.status(127) == store.status(128) == PENDING
    assert store.status(64) == FINALIZED
    assert store.status(999) == ABSENT
    store.close()

    # 重开后按任意顺序撤掉这三张待定单, 两份留样都不变
    exp_rest = expected(set(range(2, 127)))
    for perm in itertools.permutations((1, 127, 128)):
        d2 = tmp_path / ("perm-" + "-".join(map(str, perm)))
        shutil.copytree(d, d2)
        s2 = RevisionStore(d2)
        for no in perm:
            s2.revoke(no)
            assert s2.status(no) == REVOKED
        for key in KEYS:
            assert s2.read(key) == exp_rest[key]
            assert s2.read_snapshot("proof-1", key) == exp1[key]
            assert s2.read_snapshot("proof-64", key) == exp64[key]
        s2.close()


# ---------------------------------------------------------------- 运行入口


def _run_all():
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    failed = 0
    for name in names:
        fn = globals()[name]
        with tempfile.TemporaryDirectory() as td:
            try:
                fn(Path(td))
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
            else:
                print(f"ok   {name}")
    print(f"\n{len(names) - failed}/{len(names)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _crash_child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        sys.exit(0)
    sys.exit(_run_all())
