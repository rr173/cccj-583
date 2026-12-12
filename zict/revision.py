"""校订模式(Revision mode):让已有的 :class:`zict.File` 目录在停写后进入校订模式。

背景
====
``zict.File`` 把每个键存成目录里的一个文件。用 ``update`` 一起替换多个键时,
读者可能在两次写入之间读到"新图配旧蒙版";而且新值整体覆盖旧值之后,手头只剩
整份现值,无法单独撤销更早的一次修改。本模块让 File 目录在停写后进入校订模式:

* :meth:`RevisionStore.enable` 冻结目录现有内容,键集合与各键长度随之固定,
  此后内容只能通过"校订单"修改。
* 校对员用唯一单号 :meth:`RevisionStore.submit` 提交一组修改,每项给出键、
  从零开始的字节偏移和替换内容。同一张单内同键区间互不相交;缺键或越界则
  整单拒绝。提交是原子的:整单生效或完全不生效。
* 新单提交后立即生效并处于待定(pending)状态,之后可
  :meth:`RevisionStore.finalize` 定稿或 :meth:`RevisionStore.revoke` 撤销。
  裁决只有一次机会:已定稿/已撤销的单不能再改判;两个进程同时裁决时只有
  一个决定能成功。定稿不改变单子原来的先后位置;撤销后当前内容如同该单
  从未提交过——即使它曾被后来的单完全盖住,日后再撤销上层也不会让它重新露出。
* :meth:`RevisionStore.begin` 开启读事务:同一事务内对多个键按需读取任意
  字节区间,看到的都是事务开始时的同一版内容。
* :meth:`RevisionStore.snapshot` 按版号留样,固定当时全部已生效内容(含待定单);
  之后即使有单被撤销,所有进程退出后重新打开目录,仍能凭版号重读当时的内容。
* 多个 Python 进程可以同时打开同一目录;多个不同进度的读事务保持打开时,
  其他进程可以完成提交、裁决和 :meth:`RevisionStore.compact` 历史合并整理;
  整理与写入交错时不会丢掉新单。
* 崩溃恢复:数据先写临时文件,fsync 后原子改名,再追加日志记录并 fsync;
  日志记录带长度与 CRC32,尾部撕裂的未完成记录在重开时被截掉。已确认的结果
  不丢失,未完成的操作要么完整生效要么完全不生效,单据状态、当前内容和留样
  保持一致,并可继续校订。

持久布局(目录内的 ``.rev/``)::

    .rev/
      lock        flock 互斥锁文件
      journal     仅追加的操作日志(启用/校订单/裁决/留样/整理记录)
      base/<key>  启用时冻结的原稿(键名经 URL 转义;永不修改)
      data/*.dat  各单的替换数据与整理后的片段(临时文件 + fsync + 原子改名)
      rtxn/*      打开的读事务登记(钉住其所需数据文件,防止被整理回收)
"""

from __future__ import annotations

import json
import operator
import os
import struct
import uuid
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote, unquote

from zict.common import ZictBase
from zict.file import File

try:
    import fcntl
except ImportError:  # pragma: no cover - 非 POSIX 平台
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "RevisionStore",
    "ReadTxn",
    "RevisionStoreError",
    "NotEnabledError",
    "AlreadyEnabledError",
    "DuplicateOrderError",
    "UnknownOrderError",
    "OrderNotPendingError",
    "InvalidOrderError",
    "DuplicateSnapshotError",
    "UnknownSnapshotError",
    "PENDING",
    "FINALIZED",
    "REVOKED",
    "ABSENT",
]

#: 单据状态
PENDING = "pending"  #: 待定
FINALIZED = "finalized"  #: 已定稿
REVOKED = "revoked"  #: 已撤销
ABSENT = "absent"  #: 未提交

_STATE_CN = {PENDING: "待定", FINALIZED: "已定稿", REVOKED: "已撤销", ABSENT: "未提交"}

_REV_DIR = ".rev"
_HDR = struct.Struct("<II")  # 日志记录头: payload 长度, payload 的 CRC32
_MAX_REC = 1 << 30

#: 测试用故障注入: 环境变量 ZICT_REVISION_CRASH=<断点名> 时, 到达该断点即自杀
_CRASH_POINT = os.environ.get("ZICT_REVISION_CRASH", "")


def _crashpoint(name: str) -> None:
    if _CRASH_POINT == name:
        os._exit(1)


class RevisionStoreError(Exception):
    """校订模式相关错误的基类"""


class NotEnabledError(RevisionStoreError):
    """目录尚未启用校订模式"""


class AlreadyEnabledError(RevisionStoreError):
    """目录已经处于校订模式"""


class DuplicateOrderError(RevisionStoreError):
    """单号已被使用"""


class UnknownOrderError(RevisionStoreError):
    """单号从未提交"""


class OrderNotPendingError(RevisionStoreError):
    """单据不处于待定状态,无法裁决"""


class InvalidOrderError(RevisionStoreError, ValueError):
    """校订单内容非法(缺键/越界/单内区间相交)"""


class DuplicateSnapshotError(RevisionStoreError):
    """版号已被使用"""


class UnknownSnapshotError(RevisionStoreError):
    """版号不存在"""


def _norm(no: int | str) -> tuple[bool, int | str]:
    """把单号/版号规范化为可哈希键;只允许 int 或 str。"""
    if isinstance(no, bool) or not isinstance(no, (int, str)):
        raise TypeError(f"单号/版号必须是 int 或 str,而不是 {type(no).__name__}")
    return (isinstance(no, str), no)


def _norm_item(it: Any) -> tuple[str, int, bytes]:
    """规范化一个修改项: (键, 偏移, 数据)。接受三元组或 dict。"""
    if isinstance(it, dict):
        key, off, data = it["key"], it["offset"], it["data"]
    else:
        key, off, data = it
    if not isinstance(key, str):
        raise InvalidOrderError(f"键必须是 str: {key!r}")
    try:
        off = operator.index(off)
    except TypeError:
        raise InvalidOrderError(f"偏移必须是整数: {off!r}") from None
    try:
        data = bytes(memoryview(data))
    except TypeError:
        raise InvalidOrderError(f"替换内容必须是字节类: {type(data).__name__}") from None
    return key, off, data


def _encode_record(rec: dict) -> bytes:
    payload = json.dumps(rec, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _HDR.pack(len(payload), zlib.crc32(payload) & 0xFFFFFFFF) + payload


def _scan_forward(f: Any, offset: int, apply_rec: Any) -> tuple[int, int]:
    """从 offset 起扫描日志并应用有效记录;返回 (有效末尾, 文件大小)。

    尾部撕裂(长度/CRC 不合法或没写完整)的记录被忽略——它们属于未完成的操作。
    """
    f.seek(0, os.SEEK_END)
    size = f.tell()
    pos = offset
    f.seek(pos)
    while pos + _HDR.size <= size:
        head = f.read(_HDR.size)
        ln, crc = _HDR.unpack(head)
        if ln == 0 or ln > _MAX_REC or pos + _HDR.size + ln > size:
            break
        payload = f.read(ln)
        if len(payload) != ln or (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            break
        apply_rec(json.loads(payload.decode("utf-8")))
        pos += _HDR.size + ln
    return pos, size


class _State:
    """内存中的目录状态(由日志重放得到)。"""

    __slots__ = ("initialized", "keys", "seq", "orders", "no2seq", "layout", "snapshots", "gen", "off")

    def __init__(self) -> None:
        self.initialized = False  # 是否已读到 init 记录
        self.keys: dict[str, int] = {}  # 键 -> 固定长度
        self.seq = 0  # 已分配的最大内部序号(按提交顺序)
        self.orders: dict[int, dict[str, Any]] = {}  # seq -> {"no", "state"}
        self.no2seq: dict[tuple[bool, Any], int] = {}
        # seq -> {键: [[起始, 长度, 数据文件名, 文件内偏移], ...]}
        self.layout: dict[int, dict[str, list[list[Any]]]] = {}
        self.snapshots: dict[tuple[bool, Any], dict[str, Any]] = {}  # 版号 -> {"ver", "seqs"}
        self.gen = 0  # 整理代数
        self.off = 0  # 已扫描到的日志偏移


def _apply(st: _State, rec: dict) -> None:
    t = rec["t"]
    if t == "init":
        st.initialized = True
        st.keys = {str(k): int(v) for k, v in rec["keys"].items()}
    elif t == "order":
        seq = int(rec["seq"])
        st.seq = max(st.seq, seq)
        st.orders[seq] = {"no": rec["no"], "state": PENDING}
        st.no2seq[_norm(rec["no"])] = seq
        lay: dict[str, list[list[Any]]] = {}
        for it in rec["items"]:
            lay.setdefault(it["k"], []).append(
                [int(it["off"]), int(it["len"]), rec["file"], int(it["foff"])]
            )
        st.layout[seq] = lay
    elif t == "fin":
        st.orders[int(rec["seq"])]["state"] = FINALIZED
    elif t == "rev":
        st.orders[int(rec["seq"])]["state"] = REVOKED
    elif t == "snap":
        st.snapshots[_norm(rec["ver"])] = {
            "ver": rec["ver"],
            "seqs": [int(s) for s in rec["seqs"]],
        }
    elif t == "compact":
        st.gen = max(st.gen, int(rec["gen"]))
        st.layout = {
            int(s): {
                k: [[int(a), int(l), f, int(o)] for a, l, f, o in frs]
                for k, frs in per.items()
            }
            for s, per in rec["layout"].items()
        }
    else:
        raise RevisionStoreError(f"无法识别的日志记录类型: {t!r}")


def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _coverage(frags: list[list[Any]]) -> list[tuple[int, int]]:
    return _merge_ivs([(a, a + l) for a, l, _f, _o in frags if l > 0])


def _copy_layout(layout: dict[int, dict[str, list[list[Any]]]]) -> dict[int, dict[str, list[list[Any]]]]:
    return {seq: {k: [fr[:] for fr in frs] for k, frs in per.items()} for seq, per in layout.items()}


def _needed_intervals(st: _State) -> dict[int, dict[str, list[tuple[int, int]]]]:
    """当前视图与全部留样所固定需要的数据区间: {seq: {键: [(起, 止)]}}。

    按键、按基本区间判定:
    * 当前视图需要该区间最高的已定稿单 F(更高的待定单日后被撤销时仍会露出 F);
    * 每个高于 F 的待定单(更高层可能被撤销,从而露出它);
    * 每个留样在该区间所见到的最高单(留样内容永远固定)。
    已被更高已定稿单永久盖住、且不被任何留样固定的数据可以回收。
    """
    finalized = {s for s, o in st.orders.items() if o["state"] == FINALIZED}
    pending = {s for s, o in st.orders.items() if o["state"] == PENDING}
    snaps = [sn["seqs"] for sn in st.snapshots.values()]
    need: dict[int, dict[str, list[tuple[int, int]]]] = {}
    for key, klen in st.keys.items():
        pts = {0, klen}
        frags: list[tuple[int, int, int]] = []
        for seq, per in st.layout.items():
            for a, l, _f, _o in per.get(key, ()):
                if l > 0:
                    frags.append((a, a + l, seq))
                    pts.add(a)
                    pts.add(a + l)
        sp = sorted(pts)
        n = len(sp) - 1
        if n <= 0:
            continue
        idx = {p: i for i, p in enumerate(sp)}

        def add(seq: int, j: int) -> None:
            if seq:
                need.setdefault(seq, {}).setdefault(key, []).append((sp[j], sp[j + 1]))

        # 每个基本区间上最高的已定稿单
        fin = [0] * n
        for a, b, s in frags:
            if s in finalized:
                for j in range(idx[a], idx[b]):
                    if s > fin[j]:
                        fin[j] = s
        for j in range(n):
            add(fin[j], j)
        # 高于该区间最高已定稿单的待定单
        for a, b, s in frags:
            if s in pending:
                for j in range(idx[a], idx[b]):
                    if s > fin[j]:
                        add(s, j)
        # 每个留样在各基本区间上所见到的最高单
        for seqs in snaps:
            in_snap = set(seqs)
            smax = [0] * n
            for a, b, s in frags:
                if s in in_snap:
                    for j in range(idx[a], idx[b]):
                        if s > smax[j]:
                            smax[j] = s
            for j in range(n):
                add(smax[j], j)
    return {seq: {k: _merge_ivs(ivs) for k, ivs in per.items()} for seq, per in need.items()}


def _resolve(
    layout: dict[int, dict[str, list[list[Any]]]],
    key: str,
    off: int,
    length: int,
    seqs: Any,
) -> list[tuple[str | None, int, int, int]]:
    """把 [off, off+length) 分解为 (数据文件名或 None=base, 文件内偏移, 键内偏移, 长度) 段。

    每个基本区间取覆盖它的最大序号;序号 0 即原稿 base 文件。
    """
    end = off + length
    pts = {off, end}
    frags: list[tuple[int, int, int, str, int]] = []
    for s in seqs:
        for a, l, f, o in layout.get(s, {}).get(key, ()):
            if l > 0 and a < end and off < a + l:
                frags.append((max(a, off), min(a + l, end), s, f, o - a))
                pts.add(max(a, off))
                pts.add(min(a + l, end))
    sp = sorted(pts)
    n = len(sp) - 1
    idx = {p: i for i, p in enumerate(sp)}
    best = [0] * n
    best_f: list[str | None] = [None] * n
    best_o = [0] * n
    for a, b, s, f, o in frags:
        for j in range(idx[a], idx[b]):
            if s > best[j]:
                best[j] = s
                best_f[j] = f
                best_o[j] = o + sp[j]
    out: list[tuple[str | None, int, int, int]] = []
    for j in range(n):
        f = best_f[j]
        out.append((f, best_o[j] if f is not None else sp[j], sp[j], sp[j + 1] - sp[j]))
    return out


def _merge_segs(segs: list[tuple[str | None, int, int, int]]) -> list[tuple[str | None, int, int, int]]:
    """合并同一文件且文件偏移与键内偏移都连续的相邻段,减少 pread 次数。"""
    out: list[tuple[str | None, int, int, int]] = []
    for f, o, pos, n in segs:
        if out and out[-1][0] == f and out[-1][1] + out[-1][3] == o and out[-1][2] + out[-1][3] == pos:
            pf, po, ppos, pn = out[-1]
            out[-1] = (pf, po, ppos, pn + n)
        else:
            out.append((f, o, pos, n))
    return out


def _pread_exact(fd: int, off: int, n: int) -> bytes:
    chunks = []
    left, o = n, off
    while left > 0:
        c = os.pread(fd, left, o)
        if not c:
            raise RevisionStoreError("数据文件不完整(存储损坏)")
        chunks.append(c)
        o += len(c)
        left -= len(c)
    return b"".join(chunks)


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _silent_unlink(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except OSError:
        return False


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class ReadTxn:
    """读事务:事务内所有读取都看到事务开始时的同一版内容。

    由 :meth:`RevisionStore.begin` 或 :meth:`RevisionStore.snapshot_reader` 创建;
    后者看到的内容永远固定在留样时刻。用完应 :meth:`close`(或用作上下文管理器)。
    """

    def __init__(
        self,
        store: RevisionStore,
        token: str,
        seqs: frozenset[int],
        layout: dict[int, dict[str, list[list[Any]]]],
        lengths: dict[str, int],
    ) -> None:
        self._store = store
        self._token = token
        self._seqs = seqs
        self._layout = layout
        self.lengths = lengths  # 键 -> 固定长度
        self._fds: dict[str, int] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def read(self, key: str, offset: int = 0, length: int | None = None) -> bytes:
        """读取键的一段字节区间;length 为 None 时读到键尾。"""
        if self._closed:
            raise RevisionStoreError("读事务已关闭")
        try:
            klen = self.lengths[key]
        except KeyError:
            raise KeyError(key) from None
        offset = operator.index(offset)
        if length is None:
            length = klen - offset
        else:
            length = operator.index(length)
        if offset < 0 or length < 0 or offset + length > klen:
            raise ValueError(f"区间 [{offset}, {offset + length}) 越界(键 {key!r} 长度 {klen})")
        if length == 0:
            return b""
        segs = _resolve(self._layout, key, offset, length, self._seqs)
        parts = []
        for fname, foff, _pos, n in _merge_segs(segs):
            if fname is None:
                path = os.path.join(self._store._base, quote(key, safe=""))
            else:
                path = os.path.join(self._store._data, fname)
            parts.append(_pread_exact(self._fd(path), foff, n))
        return b"".join(parts)

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._store._end_txn(self._token)

    def __enter__(self) -> ReadTxn:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class RevisionStore(ZictBase[str, bytes]):
    """处于校订模式的 File 目录。

    只读映射接口(``store[key]`` 读当前内容);内容的修改只能通过
    :meth:`submit` 提交校订单。多进程可同时打开同一目录。
    """

    def __init__(self, src: File | str | os.PathLike[str]):
        super().__init__()
        path = os.path.abspath(src.directory if isinstance(src, File) else os.fspath(src))
        self.directory = path
        self._rev = os.path.join(path, _REV_DIR)
        self._journal = os.path.join(self._rev, "journal")
        self._data = os.path.join(self._rev, "data")
        self._rtxn = os.path.join(self._rev, "rtxn")
        self._base = os.path.join(self._rev, "base")
        self._lockpath = os.path.join(self._rev, "lock")
        if not os.path.isfile(self._journal):
            raise NotEnabledError(f"{path} 尚未启用校订模式,请先 RevisionStore.enable()")
        self._st = _State()
        self._closed = False
        with self._locked():
            self._refresh()
            if not self._st.initialized:
                raise NotEnabledError(
                    f"{path} 的校订模式启用不完整(上次 enable 中断),请重新执行 RevisionStore.enable()"
                )
            self._eager_gc()
            self._gc_orphans()

    # ------------------------------------------------------------------ 启用

    @classmethod
    def enable(cls, src: File | str | os.PathLike[str]) -> RevisionStore:
        """在停写时为已有的 File 目录启用校订模式,冻结现有键和长度。

        崩溃中断后可以安全重试;已成功启用过的目录会抛出 AlreadyEnabledError。
        """
        path = os.path.abspath(src.directory if isinstance(src, File) else os.fspath(src))
        rev = os.path.join(path, _REV_DIR)
        journal = os.path.join(rev, "journal")
        base = os.path.join(rev, "base")
        os.makedirs(os.path.join(rev, "data"), exist_ok=True)
        os.makedirs(os.path.join(rev, "rtxn"), exist_ok=True)
        os.makedirs(base, exist_ok=True)
        if fcntl is None:  # pragma: no cover
            raise RevisionStoreError("校订模式需要支持 fcntl 的 POSIX 平台")
        lockfd = os.open(os.path.join(rev, "lock"), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(lockfd, fcntl.LOCK_EX)
            if os.path.isfile(journal):
                st = _State()
                with open(journal, "rb") as f:
                    _scan_forward(f, 0, lambda rec: _apply(st, rec))
                if st.initialized:
                    raise AlreadyEnabledError(f"{path} 已处于校订模式")
            # 收集键: 上次 enable 中途已移入 base 的 + 顶层普通文件(跳过 .rev)
            moved: dict[str, str] = {}
            for fn in os.listdir(base):
                moved[unquote(fn)] = fn
            for fn in os.listdir(path):
                if fn == _REV_DIR:
                    continue
                full = os.path.join(path, fn)
                if not os.path.isfile(full):
                    continue
                key = File._unsafe_key(fn)
                if key in moved:
                    raise RevisionStoreError(f"键 {key!r} 同时出现在原目录和 base 中,目录损坏")
                os.replace(full, os.path.join(base, quote(key, safe="")))
                moved[key] = quote(key, safe="")
            _fsync_dir(base)
            _fsync_dir(path)
            keys = {key: os.path.getsize(os.path.join(base, fn)) for key, fn in moved.items()}
            # init 记录落盘才算启用成功; 此前崩溃可以安全重试
            with open(journal, "wb") as f:
                f.write(_encode_record({"t": "init", "keys": keys}))
                os.fsync(f.fileno())
            _fsync_dir(rev)
        finally:
            try:
                fcntl.flock(lockfd, fcntl.LOCK_UN)
            finally:
                os.close(lockfd)
        return cls(path)

    @classmethod
    def is_enabled(cls, src: File | str | os.PathLike[str]) -> bool:
        path = os.path.abspath(src.directory if isinstance(src, File) else os.fspath(src))
        return os.path.isfile(os.path.join(path, _REV_DIR, "journal"))

    # -------------------------------------------------------------- 锁与日志

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if fcntl is None:  # pragma: no cover
            raise RevisionStoreError("校订模式需要支持 fcntl 的 POSIX 平台")
        with self.lock:
            fd = os.open(self._lockpath, os.O_RDWR | os.O_CREAT, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def _refresh(self) -> None:
        """重放日志尾部的新记录;截掉尾部撕裂的未完成记录(调用方须持锁)。"""
        with open(self._journal, "r+b") as f:
            pos, size = _scan_forward(f, self._st.off, lambda rec: _apply(self._st, rec))
            if size > pos:
                f.truncate(pos)
                os.fsync(f.fileno())
            self._st.off = pos

    def _append(self, rec: dict) -> None:
        buf = _encode_record(rec)
        with open(self._journal, "ab") as f:
            f.write(buf)
            os.fsync(f.fileno())
        _apply(self._st, rec)
        self._st.off += len(buf)

    # -------------------------------------------------------------- 读事务登记

    def _register(self, files: set[str]) -> str:
        token = f"{os.getpid()}.{uuid.uuid4().hex}"
        payload = json.dumps({"pid": os.getpid(), "files": sorted(files)}).encode("utf-8")
        tmp = os.path.join(self._rtxn, f".{token}.tmp")
        with open(tmp, "wb") as f:
            f.write(payload)
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self._rtxn, token))
        _fsync_dir(self._rtxn)
        return token

    def _end_txn(self, token: str) -> None:
        try:
            with self._locked():
                _silent_unlink(os.path.join(self._rtxn, token))
        except OSError:
            pass

    def _live_pins(self) -> set[str]:
        """所有存活读事务钉住的数据文件(调用方须持锁)。"""
        pins: set[str] = set()
        for name in os.listdir(self._rtxn):
            if name.startswith("."):
                continue
            p = os.path.join(self._rtxn, name)
            try:
                with open(p, "rb") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                _silent_unlink(p)
                continue
            if not _pid_alive(rec.get("pid")):
                _silent_unlink(p)  # 进程已死,登记作废
                continue
            pins.update(x for x in rec.get("files", ()) if isinstance(x, str))
        return pins

    # ------------------------------------------------------------------ 回收

    def _eager_gc(self) -> None:
        """删除对当前视图和留样都不再需要的数据文件(整文件级;调用方须持锁)。"""
        st = self._st
        needed = _needed_intervals(st)
        drop = set()
        for seq, per in st.layout.items():
            if seq in needed:
                continue
            for frs in per.values():
                for _a, _l, f, _o in frs:
                    drop.add(f)
        if not drop:
            return
        pinned = self._live_pins()
        changed = False
        for f in drop - pinned:
            changed |= _silent_unlink(os.path.join(self._data, f))
        if changed:
            _fsync_dir(self._data)

    def _gc_orphans(self) -> None:
        """删除不被布局引用、也不被读事务钉住的孤儿文件(崩溃残留;调用方须持锁)。"""
        referenced = {
            f
            for per in self._st.layout.values()
            for frs in per.values()
            for _a, _l, f, _o in frs
        }
        pinned = self._live_pins()
        changed = False
        for name in os.listdir(self._data):
            if name not in referenced and name not in pinned:
                changed |= _silent_unlink(os.path.join(self._data, name))
        if changed:
            _fsync_dir(self._data)

    # ------------------------------------------------------------------ 读取

    def begin(self) -> ReadTxn:
        """开启读事务:事务内对多个键的区间读取都看到事务开始时的同一版。"""
        self._check_open()
        with self._locked():
            self._refresh()
            seqs = frozenset(s for s, o in self._st.orders.items() if o["state"] != REVOKED)
            return self._make_txn(seqs)

    def snapshot_reader(self, ver: int | str) -> ReadTxn:
        """按版号打开留样的只读视图(内容固定在留样时刻,含当时的待定单)。"""
        self._check_open()
        with self._locked():
            self._refresh()
            snap = self._st.snapshots.get(_norm(ver))
            if snap is None:
                raise UnknownSnapshotError(f"版号 {ver!r} 不存在")
            return self._make_txn(frozenset(snap["seqs"]))

    def _make_txn(self, seqs: frozenset[int]) -> ReadTxn:
        layout = _copy_layout(self._st.layout)
        files = {f for per in layout.values() for frs in per.values() for _a, _l, f, _o in frs}
        token = self._register(files)
        return ReadTxn(self, token, seqs, layout, dict(self._st.keys))

    def read(self, key: str, offset: int = 0, length: int | None = None) -> bytes:
        """读取当前内容的一段字节区间(自含一次性读事务)。"""
        with self.begin() as txn:
            return txn.read(key, offset, length)

    def read_snapshot(self, ver: int | str, key: str, offset: int = 0, length: int | None = None) -> bytes:
        """读取某个版号留样的一段字节区间。"""
        with self.snapshot_reader(ver) as txn:
            return txn.read(key, offset, length)

    # ------------------------------------------------------------------ 校订单

    def submit(self, no: int | str, items: Any) -> int:
        """用唯一单号提交一组修改;整单原子生效并进入待定状态。

        items: [(键, 从零开始的字节偏移, 替换内容), ...];同单同键区间不得相交,
        缺键或越界则整单拒绝。返回内部序号(按提交顺序)。
        """
        self._check_open()
        norm_items = [_norm_item(it) for it in items]
        with self._locked():
            self._refresh()
            st = self._st
            if _norm(no) in st.no2seq:
                raise DuplicateOrderError(f"单号 {no!r} 已提交过")
            per_key: dict[str, list[tuple[int, int]]] = {}
            for key, off, data in norm_items:
                klen = st.keys.get(key)
                if klen is None:
                    raise InvalidOrderError(f"单 {no!r}: 缺键 {key!r},整单拒绝")
                if off < 0 or off + len(data) > klen:
                    raise InvalidOrderError(
                        f"单 {no!r}: 键 {key!r} 区间 [{off}, {off + len(data)}) "
                        f"越界(键长 {klen}),整单拒绝"
                    )
                per_key.setdefault(key, []).append((off, off + len(data)))
            for key, ivs in per_key.items():
                ivs.sort()
                for (a1, b1), (a2, b2) in zip(ivs, ivs[1:]):
                    if a2 < b1:
                        raise InvalidOrderError(f"单 {no!r}: 键 {key!r} 内区间相交,整单拒绝")
            seq = st.seq + 1
            rec_items = []
            fname = None
            if norm_items:
                fname = f"o{seq}.dat"
                tmp = os.path.join(self._data, f".tmp-{seq}-{uuid.uuid4().hex}.dat")
                fo = 0
                with open(tmp, "wb") as f:
                    for key, off, data in norm_items:
                        f.write(data)
                        rec_items.append({"k": key, "off": off, "len": len(data), "foff": fo})
                        fo += len(data)
                    os.fsync(f.fileno())
                os.replace(tmp, os.path.join(self._data, fname))
                _fsync_dir(self._data)
            _crashpoint("submit.after_data")
            self._append({"t": "order", "seq": seq, "no": no, "file": fname, "items": rec_items})
            _crashpoint("submit.after_journal")
            return seq

    def finalize(self, no: int | str) -> None:
        """定稿:单据保留原来的先后位置,永不可再撤销。"""
        self._adjudicate(no, "fin")

    def revoke(self, no: int | str) -> None:
        """撤销:当前内容如同该单从未应用过,即使它曾被后来的单完全盖住。"""
        self._adjudicate(no, "rev")

    def _adjudicate(self, no: int | str, kind: str) -> None:
        self._check_open()
        with self._locked():
            self._refresh()
            seq = self._st.no2seq.get(_norm(no))
            if seq is None:
                raise UnknownOrderError(f"单号 {no!r} 未提交")
            cur = self._st.orders[seq]["state"]
            if cur != PENDING:
                raise OrderNotPendingError(f"单 {no!r} 已是{_STATE_CN[cur]},裁决不能更改")
            self._append({"t": kind, "seq": seq})
            _crashpoint(f"{kind}.after_journal")
            self._eager_gc()

    def status(self, no: int | str) -> str:
        """按单号查询状态: "pending"(待定)/"finalized"(已定稿)/"revoked"(已撤销)/"absent"(未提交)。"""
        self._check_open()
        with self._locked():
            self._refresh()
            seq = self._st.no2seq.get(_norm(no))
            return ABSENT if seq is None else self._st.orders[seq]["state"]

    def orders(self) -> list[tuple[int | str, str]]:
        """按提交顺序列出全部单据及其状态。"""
        self._check_open()
        with self._locked():
            self._refresh()
            return [(o["no"], o["state"]) for _s, o in sorted(self._st.orders.items())]

    # ------------------------------------------------------------------ 留样

    def snapshot(self, ver: int | str) -> None:
        """按版号留样:固定当时整套已生效的内容(包括待定单)。"""
        self._check_open()
        with self._locked():
            self._refresh()
            if _norm(ver) in self._st.snapshots:
                raise DuplicateSnapshotError(f"版号 {ver!r} 已留样")
            seqs = sorted(s for s, o in self._st.orders.items() if o["state"] != REVOKED)
            self._append({"t": "snap", "ver": ver, "seqs": seqs})

    def snapshots(self) -> list[int | str]:
        """列出全部留样版号。"""
        self._check_open()
        with self._locked():
            self._refresh()
            return [sn["ver"] for sn in self._st.snapshots.values()]

    # ------------------------------------------------------------------ 整理

    def compact(self) -> None:
        """历史合并整理:裁剪不再被当前视图和留样需要的数据,回收存储空间。

        只处理调用时已生效的状态;整理期间其他进程提交的新单不受影响。
        被打开的读事务钉住的文件会保留到事务结束后再回收。
        """
        self._check_open()
        with self._locked():
            self._refresh()
            st = self._st
            needed = _needed_intervals(st)
            gen = st.gen + 1
            new_layout: dict[int, dict[str, list[list[Any]]]] = {}
            for seq in sorted(needed):
                per = needed[seq]
                cur_all = st.layout.get(seq, {})
                # 覆盖完全未变(且没有多余键)时保留原文件
                unchanged = set(per) == {k for k in cur_all if _coverage(cur_all[k])} and all(
                    _coverage(cur_all.get(key, [])) == ivs for key, ivs in per.items()
                )
                if unchanged:
                    new_layout[seq] = {key: [list(fr) for fr in cur_all[key]] for key in per}
                    continue
                # 每单一个文件: 所有键需要的区间依次打包写入
                fname = f"c{seq}.g{gen}.dat"
                tmp = os.path.join(self._data, f".tmp-{seq}-{uuid.uuid4().hex}.dat")
                nl: dict[str, list[list[Any]]] = {}
                fo = 0
                with open(tmp, "wb") as f:
                    for key, ivs in per.items():
                        frags = []
                        for a, b in ivs:
                            data = self._read_seq_region(st.layout, seq, key, a, b)
                            f.write(data)
                            frags.append([a, b - a, fname, fo])
                            fo += b - a
                        nl[key] = frags
                    os.fsync(f.fileno())
                os.replace(tmp, os.path.join(self._data, fname))
                new_layout[seq] = nl
            _fsync_dir(self._data)
            _crashpoint("compact.after_files")
            self._append({"t": "compact", "gen": gen, "layout": new_layout})
            _crashpoint("compact.after_record")
            self._gc_orphans()
            _crashpoint("compact.after_orphans")

    def _read_seq_region(
        self, layout: dict[int, dict[str, list[list[Any]]]], seq: int, key: str, a: int, b: int
    ) -> bytes:
        """读取某单在键区间 [a, b) 内自己存储的数据(整理时调用)。"""
        pieces = []
        for x, l, f, o in layout.get(seq, {}).get(key, []):
            lo, hi = max(x, a), min(x + l, b)
            if lo < hi:
                pieces.append((lo, hi, f, o, x))
        pieces.sort()
        out = bytearray()
        pos = a
        fds: dict[str, int] = {}
        try:
            for lo, hi, f, o, x in pieces:
                if hi <= pos:
                    continue
                if lo > pos:
                    raise RevisionStoreError(f"单 #{seq} 键 {key!r} 的数据片段缺失(存储损坏)")
                start = max(lo, pos)
                path = os.path.join(self._data, f)
                fd = fds.get(path)
                if fd is None:
                    fd = os.open(path, os.O_RDONLY)
                    fds[path] = fd
                out += _pread_exact(fd, o + (start - x), hi - start)
                pos = hi
        finally:
            for fd in fds.values():
                os.close(fd)
        if pos != b:
            raise RevisionStoreError(f"单 #{seq} 键 {key!r} 的数据片段缺失(存储损坏)")
        return bytes(out)

    # -------------------------------------------------------------- 映射接口

    def _check_open(self) -> None:
        if self._closed:
            raise RevisionStoreError("RevisionStore 已关闭")

    @property
    def lengths(self) -> dict[str, int]:
        """各键的固定长度。"""
        self._check_open()
        with self._locked():
            self._refresh()
            return dict(self._st.keys)

    def __getitem__(self, key: str) -> bytes:
        return self.read(key)

    def __setitem__(self, key: str, value: Any) -> None:
        raise RevisionStoreError("校订模式下禁止直接写入,请用 submit() 提交校订单")

    def __delitem__(self, key: str) -> None:
        raise RevisionStoreError("校订模式下键已固定,不能删除")

    def __iter__(self) -> Iterator[str]:
        self._check_open()
        with self._locked():
            self._refresh()
            return iter(list(self._st.keys))

    def __len__(self) -> int:
        self._check_open()
        with self._locked():
            self._refresh()
            return len(self._st.keys)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> RevisionStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __str__(self) -> str:
        return f"<RevisionStore: {self.directory}>"

    __repr__ = __str__
