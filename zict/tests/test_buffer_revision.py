"""Tests for runtime metering revision and billed borrows on zict.Buffer.

Covered scenarios:

- Inspecting the fast-layer metering of a running buffer (Buffer.accounting)
- Switching the weight rule and/or the budget of a live Buffer (Buffer.revise)
- Billed, scoped borrows of fast-layer keys (Buffer.borrow)
- Revising while slow-layer writes are stalled, with concurrent readers and
  borrow releases
"""

import random
import threading
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor

import pytest

from zict import Buffer
from zict.buffer import Accounting, Borrow, RevisionError
from zict.tests import utils_test


def test_accounting_reports_weight_budget_and_borrows():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 2
    buff["y"] = 3
    buff["z"] = 4

    acc = buff.accounting()
    assert isinstance(acc, Accounting)
    assert acc.revision == 0
    assert acc.n == 10
    assert acc.weight == 9
    assert acc.fast_weight == 9
    assert acc.borrowed_weight == 0
    assert acc.pinned_weight == 0
    assert acc.detached_weight == 0
    assert acc.evictable_weight == 9
    assert acc.over_budget == 0
    assert acc.excess_cache == 0
    assert acc.excess_borrowed == 0
    assert acc.satisfiable
    assert acc.borrows == 0

    with buff.borrow(["x", "y"]):
        acc = buff.accounting()
        assert acc.weight == 9
        assert acc.borrowed_weight == 5
        assert acc.pinned_weight == 5
        assert acc.detached_weight == 0
        assert acc.evictable_weight == 4
        assert acc.borrows == 1

    acc = buff.accounting()
    assert acc.borrowed_weight == 0
    assert acc.borrows == 0


def test_accounting_distinguishes_cache_and_borrow_excess():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    for i in range(5):
        buff[f"t{i}"] = 2
    handle = buff.borrow(["t0", "t1", "t2", "t3"])
    try:
        # Shrink the budget below the borrowed weight
        buff.revise(n=5)
        acc = buff.accounting()
        # t4 (the only evictable key) was evicted; the 8 weight still billed is
        # all locked in the borrow
        assert acc.weight == 8
        assert acc.fast_weight == 8
        assert acc.over_budget == 3
        # 3 over budget, and 3 of it is non-reclaimable borrowed weight
        assert acc.excess_borrowed == 3
        assert acc.excess_cache == 0
        assert not acc.satisfiable
        assert set(buff.fast) == {"t0", "t1", "t2", "t3"}
        assert acc.evictable_weight == 0
    finally:
        handle.release()
    # Releasing the borrows makes the budget satisfiable again
    acc = buff.accounting()
    assert acc.satisfiable
    assert acc.over_budget == 0
    assert acc.weight <= 5


def test_revise_reweights_stored_values():
    # Values stored before the switch are re-measured with the new rule
    buff = Buffer({}, {}, n=100, weight=lambda k, v: 1)
    for i in range(10):
        buff[f"t{i}"] = i
    assert buff.fast.total_weight == 10

    revision = buff.revise(weight=lambda k, v: 10, n=50)
    assert revision == 1
    assert buff.revision == 1
    # All ten values re-measured with the new rule
    assert buff.fast.total_weight == 100 - 50
    assert len(buff.fast) == 5
    assert len(buff.slow) == 5
    acc = buff.accounting()
    assert acc.revision == 1
    assert acc.n == 50
    assert acc.weight == 50

    # The evicted half is still fully readable through the slow layer
    for i in range(10):
        assert buff[f"t{i}"] == i


def test_revise_n_only():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 4
    buff["y"] = 5
    buff["z"] = 1
    assert buff.fast.total_weight == 10

    # Lowering Buffer.n alone does not re-measure; revise() does
    revision = buff.revise(n=5)
    assert revision == 1
    assert buff.fast.total_weight == 1
    assert set(buff.fast) == {"z"}
    assert set(buff.slow) == {"x", "y"}
    assert buff["x"] == 4
    assert buff["y"] == 5


def test_revise_reports_effective_revision():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    assert buff.revision == 0
    assert buff.accounting().revision == 0

    r1 = buff.revise(weight=lambda k, v: 2 * v)
    assert r1 == 1
    assert buff.revision == 1
    assert buff.accounting().revision == 1

    r2 = buff.revise(n=3)
    assert r2 == 2
    assert buff.revision == 2
    acc = buff.accounting()
    assert (acc.revision, acc.n) == (2, 3)


def test_revise_rejects_unmeasurable_rule():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["good"] = 3
    buff["bad"] = 4

    def bad_weight(k, v):
        if k == "bad":
            raise ValueError("cannot measure this tile")
        return v

    with pytest.raises(RevisionError) as excinfo:
        buff.revise(weight=bad_weight, n=5)
    assert set(excinfo.value.errors) == {"bad"}
    assert isinstance(excinfo.value.errors["bad"], ValueError)

    # The revision was discarded: the old rule and budget are still in effect
    assert buff.revision == 0
    acc = buff.accounting()
    assert acc.revision == 0
    assert acc.n == 10
    assert acc.weight == 7
    assert buff.fast.weights == {"good": 3, "bad": 4}

    # Requests admitted before the failed revision still work
    assert buff["good"] == 3
    assert buff["bad"] == 4
    buff["w"] = 5
    assert buff.fast.total_weight == 9
    assert set(buff.slow) == {"good"}


def test_revise_rejects_unmeasurable_detached_borrow():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 3
    handle = buff.borrow(["x"])
    buff["x"] = 4  # the borrowed value is now detached but still billed
    acc = buff.accounting()
    assert acc.detached_weight == 3

    def bad_weight(k, v):
        if v == 3:
            raise ValueError("cannot measure the borrowed value")
        return v

    # The detached borrowed value cannot be measured by the new rule
    with pytest.raises(RevisionError):
        buff.revise(weight=bad_weight)
    assert buff.revision == 0
    handle.release()

    # Once the unmeasurable value is gone, the same revision succeeds
    assert buff.revise(weight=bad_weight) == 1
    assert buff.accounting().weight == 4


def test_revise_concurrent_write_uses_effective_rule():
    # A write that lands while the revision is being applied is measured with
    # the newly effective rule, never with a mix of both
    buff = Buffer({}, {}, n=1000, weight=lambda k, v: 1)
    buff["old"] = "x"
    entered = threading.Event()
    release = threading.Event()

    def new_weight(k, v):
        entered.set()
        assert release.wait(timeout=10)
        return 10

    with ThreadPoolExecutor(2) as ex:
        revise_fut = ex.submit(buff.revise, new_weight)
        assert entered.wait(timeout=10)
        write_fut = ex.submit(buff.__setitem__, "new", "y")
        # The writer is blocked until the revision commits
        assert not write_fut.done()
        release.set()
        assert revise_fut.result(timeout=10) == 1
        write_fut.result(timeout=10)

    # Both the pre-existing and the concurrently written value are billed with
    # the new rule
    assert buff.fast.weights == {"old": 10, "new": 10}
    acc = buff.accounting()
    assert acc.weight == 20


def test_revise_then_restore_from_slow_uses_new_rule():
    buff = Buffer({}, {}, n=100, weight=lambda k, v: 1)
    buff["x"] = 1
    buff["y"] = 2
    buff.revise(weight=lambda k, v: 10, n=15)
    # x was evicted to slow by the revision
    assert "x" in buff.slow
    # Restoring it from slow measures it with the new rule
    assert buff["x"] == 1
    assert buff.fast.weights["x"] == 10
    acc = buff.accounting()
    assert acc.weight <= 15


def test_accounting_never_mixes_rules():
    # Repeated accounting() calls during a revision never observe a total that
    # blends old-rule and new-rule measurements
    buff = Buffer({}, {}, n=1000, weight=lambda k, v: 1)
    for i in range(10):
        buff[f"t{i}"] = i
    acc = buff.accounting()
    assert (acc.revision, acc.weight) == (0, 10)

    entered = threading.Event()
    release = threading.Event()

    def new_weight(k, v):
        entered.set()
        assert release.wait(timeout=10)
        return 10

    snapshots = []

    def watch():
        for _ in range(20):
            acc = buff.accounting()
            snapshots.append((acc.revision, acc.weight))

    with ThreadPoolExecutor(2) as ex:
        revise_fut = ex.submit(buff.revise, new_weight)
        assert entered.wait(timeout=10)
        # The revision is now re-measuring every value while holding the locks
        watch_fut = ex.submit(watch)
        release.set()
        assert revise_fut.result(timeout=10) == 1
        watch_fut.result(timeout=10)

    assert snapshots
    for revision, weight in snapshots:
        # Each snapshot is wholly measured by one rule set: 10 * 1 with
        # revision 0, 10 * 10 with revision 1
        assert (revision, weight) in ((0, 10), (1, 100))


def test_revise_needs_an_argument():
    buff = Buffer({}, {}, n=10)
    with pytest.raises(ValueError, match="revise"):
        buff.revise()


def test_borrow_pins_keys_in_fast():
    buff = Buffer({}, {}, n=3, weight=lambda k, v: 1)
    buff["a"] = 1
    buff["b"] = 1
    buff["c"] = 1

    with buff.borrow(["a", "b"]) as handle:
        assert isinstance(handle, Borrow)
        assert handle.active
        assert dict(handle) == {"a": 1, "b": 1}
        assert handle["a"] == 1
        assert len(handle) == 2
        assert set(handle) == {"a", "b"}
        assert handle.weight == 2
        # Writes that would normally evict a and b cannot move them to slow
        buff["d"] = 1
        buff["e"] = 1
        assert set(buff.fast) == {"a", "b", "e"}
        assert set(buff.slow) == {"c", "d"}
        # Borrowed keys are always served from the fast layer
        assert buff["a"] == 1
        assert buff["b"] == 1
    assert not handle.active
    # Releasing the borrow evicts the fast layer back within budget
    assert buff.fast.total_weight <= 3
    assert len(buff.fast) <= 3


def test_borrow_restores_from_slow():
    buff = Buffer({}, {}, n=2, weight=lambda k, v: 1)
    buff["x"] = 1
    buff["y"] = 2
    buff["z"] = 3
    assert "x" in buff.slow

    s2f = []
    buff.slow_to_fast_callbacks.append(lambda k, v: s2f.append(k))
    with buff.borrow(["x"]) as handle:
        assert handle["x"] == 1
        assert "x" in buff.fast
        assert buff["x"] == 1
        assert s2f == ["x"]


def test_borrow_missing_key():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: 1)
    buff["x"] = 1
    with pytest.raises(KeyError, match="missing"):
        buff.borrow(["x", "missing"])
    # Nothing was borrowed: no pin, no weight, no handle leaked
    acc = buff.accounting()
    assert acc.borrowed_weight == 0
    assert acc.borrows == 0
    assert not buff.fast.pinned
    assert not buff._pinned
    assert not buff._entries_by_key


def test_borrow_overwrite_keeps_borrowed_value():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 3
    with buff.borrow(["x"]) as handle:
        # A late overwrite forms a new current value...
        buff["x"] = 4
        assert buff["x"] == 4
        # ...but the borrow still serves the confirmed value
        assert handle["x"] == 3
        # Both the new value and the detached borrowed value are billed
        acc = buff.accounting()
        assert acc.weight == 4 + 3
        assert acc.fast_weight == 4
        assert acc.detached_weight == 3
        assert acc.borrowed_weight == 3
        assert handle.weight == 3
    acc = buff.accounting()
    assert acc.weight == 4
    assert acc.detached_weight == 0


def test_borrow_delete_keeps_borrowed_value():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 3
    with buff.borrow(["x"]) as handle:
        del buff["x"]
        assert "x" not in buff
        assert handle["x"] == 3
        acc = buff.accounting()
        assert acc.weight == 3
        assert acc.detached_weight == 3
    acc = buff.accounting()
    assert acc.weight == 0


def test_borrow_release_evicts_back_to_budget():
    buff = Buffer({}, {}, n=4, weight=lambda k, v: 1)
    for i in range(4):
        buff[f"t{i}"] = 1
    handle = buff.borrow(["t0", "t1", "t2", "t3"])
    # All four keys are borrowed: nothing can be evicted
    buff.evict_until_below_target()
    assert buff.fast.total_weight == 4
    buff.revise(n=2)
    acc = buff.accounting()
    assert not acc.satisfiable
    assert acc.weight == 4
    handle.release()
    # Releasing the borrow evicts the fast layer back within budget
    assert buff.fast.total_weight <= 2
    acc = buff.accounting()
    assert acc.weight <= 2
    assert acc.satisfiable


def test_borrow_budget_not_immediately_satisfiable():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: v)
    buff["x"] = 4
    buff["y"] = 5
    buff["z"] = 6
    with buff.borrow(["x", "y", "z"]):
        # New budget is smaller than the active borrows: the revision still
        # takes effect and the status clearly reports it cannot be met yet
        buff.revise(n=5)
        acc = buff.accounting()
        assert acc.n == 5
        assert acc.borrowed_weight == 15
        assert not acc.satisfiable
        assert acc.excess_borrowed == 10
        assert acc.over_budget == 10
        assert acc.excess_cache == 0
        # The existing preview continues undisturbed
        assert buff["x"] == 4
        assert buff["y"] == 5
        # New writes that need no borrow are still accepted; they are served
        # through the slow layer
        buff["w"] = 1
        assert "w" in buff.slow
        assert buff["w"] == 1
    # Releasing enough borrowed weight makes the budget satisfiable
    buff.evict_until_below_target()
    acc = buff.accounting()
    assert acc.satisfiable
    assert acc.weight <= 5


def test_borrow_heavy_value():
    # A value heavier than n lives in slow; borrowing it restores it to fast
    # and keeps it there for the whole borrow
    buff = Buffer({}, {}, n=5, weight=lambda k, v: v)
    buff["heavy"] = 100
    assert "heavy" in buff.slow
    with buff.borrow(["heavy"]) as handle:
        assert handle["heavy"] == 100
        assert "heavy" in buff.fast
        acc = buff.accounting()
        assert acc.borrowed_weight == 100
        assert not acc.satisfiable
        assert buff["heavy"] == 100
    buff.evict_until_below_target()
    assert "heavy" in buff.slow


def test_borrow_double_release_and_reuse():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: 1)
    buff["x"] = 1
    handle = buff.borrow(["x"])
    handle.release()
    handle.release()  # idempotent
    assert not handle.active
    with pytest.raises(KeyError):
        handle["x"]
    # The buffer is unaffected
    assert buff["x"] == 1
    acc = buff.accounting()
    assert acc.borrowed_weight == 0


def test_borrow_duplicate_keys():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: 1)
    buff["x"] = 1
    with buff.borrow(["x", "x"]) as handle:
        assert len(handle) == 1
        assert handle.weight == 1
    acc = buff.accounting()
    assert acc.borrowed_weight == 0


def test_borrow_same_key_twice():
    buff = Buffer({}, {}, n=10, weight=lambda k, v: 1)
    buff["x"] = 1
    h1 = buff.borrow(["x"])
    h2 = buff.borrow(["x"])
    # Both borrows pin the same key; the key is only unpinned once both are
    # released
    buff["y"] = 9
    buff["z"] = 9
    assert "x" in buff.fast
    h1.release()
    assert "x" in buff.fast
    h2.release()
    buff.evict_until_below_target()
    assert buff.fast.total_weight <= 10


def test_revise_reweights_active_borrows():
    buff = Buffer({}, {}, n=100, weight=lambda k, v: 1)
    buff["x"] = 1
    buff["y"] = 2
    handle = buff.borrow(["x"])
    buff["x"] = 3  # detach the borrowed value
    buff.revise(weight=lambda k, v: 10 * v, n=1000)
    acc = buff.accounting()
    # Both the current value and the detached borrowed value were re-measured
    # with the new rule
    assert acc.fast_weight == 50
    assert acc.detached_weight == 10
    assert acc.weight == 60
    assert handle.weight == 10
    handle.release()
    assert buff.accounting().weight == 50


class StalledDict(UserDict):
    """Slow mapping whose writes can be paused and resumed."""

    def __init__(self):
        super().__init__()
        self.allow_writes = threading.Event()
        self.allow_writes.set()
        self.write_started = threading.Event()

    def __setitem__(self, key, value):
        self.write_started.set()
        self.allow_writes.wait(timeout=30)
        super().__setitem__(key, value)


class GatedSlowDict(UserDict):
    """Slow mapping whose reads block until released"""

    def __init__(self):
        super().__init__()
        self.read_started = threading.Event()
        self.allow_reads = threading.Event()

    def __getitem__(self, key):
        self.read_started.set()
        self.allow_reads.wait(timeout=10)
        return super().__getitem__(key)


def test_borrow_overwrite_during_restore():
    # A key is overwritten while a borrow is restoring it from slow: the
    # borrow confirms the value that is current at confirm time
    slow = GatedSlowDict()
    buff = Buffer({}, slow, n=100, weight=lambda k, v: v)
    buff.set_noevict("x", 1)
    buff.fast.evict("x")
    assert "x" in buff.slow

    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(buff.borrow, ["x"])
        assert slow.read_started.wait(timeout=5)
        buff["x"] = 2
        slow.allow_reads.set()
        handle = fut.result(timeout=5)

    with handle:
        assert handle["x"] == 2
        assert buff["x"] == 2
    assert buff.accounting().borrowed_weight == 0


def test_borrow_delete_during_restore():
    # A key is deleted while a borrow is restoring it from slow: the borrow
    # fails and leaves no pins or billed weight behind
    slow = GatedSlowDict()
    buff = Buffer({}, slow, n=100, weight=lambda k, v: v)
    buff.set_noevict("x", 1)
    buff.fast.evict("x")

    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(buff.borrow, ["x"])
        assert slow.read_started.wait(timeout=5)
        del buff["x"]
        slow.allow_reads.set()
        with pytest.raises(KeyError, match="x"):
            fut.result(timeout=5)

    acc = buff.accounting()
    assert acc.borrowed_weight == 0
    assert acc.borrows == 0
    assert not buff.fast.pinned
    assert not buff._pinned
    assert not buff._entries_by_key


def test_borrow_concurrent_restore_same_key():
    # Two borrows restoring the same slow-resident key at the same time both
    # confirm it and share the pin
    slow = GatedSlowDict()
    buff = Buffer({}, slow, n=100, weight=lambda k, v: v)
    buff.set_noevict("x", 1)
    buff.fast.evict("x")
    assert "x" in buff.slow

    barrier = threading.Barrier(2)

    def do_borrow():
        barrier.wait()
        return buff.borrow(["x"])

    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(do_borrow)
        f2 = ex.submit(do_borrow)
        assert slow.read_started.wait(timeout=5)
        slow.allow_reads.set()
        h1 = f1.result(timeout=5)
        h2 = f2.result(timeout=5)

    assert h1["x"] == h2["x"] == 1
    assert buff._pinned["x"] == 2
    acc = buff.accounting()
    assert acc.borrowed_weight == 1
    h1.release()
    assert "x" in buff.fast.pinned
    h2.release()
    assert not buff.fast.pinned
    assert not buff._pinned
    assert buff.accounting().borrowed_weight == 0


def test_revise_while_slow_writes_stall():
    """A revision is applied while slow-layer writes are stalled. Meanwhile,
    other threads keep reading hot keys and releasing borrows; hot reads must
    return without waiting for the slow layer. Once the slow layer resumes and
    enough borrows are released, the fast layer drops within the new budget
    and spilled values remain fully readable.
    """
    slow = StalledDict()
    buff = Buffer({}, slow, n=100, weight=lambda k, v: 1)
    for i in range(10):
        buff[f"t{i}"] = i
    assert len(buff.fast) == 10

    previews1 = buff.borrow(["t0", "t1", "t2"])
    previews2 = buff.borrow(["t3", "t4"])

    # Stall all writes to the slow layer
    slow.allow_writes.clear()

    # Revise while the slow layer is stalled: re-measure everything with a new
    # rule and shrink the budget. The revision commits immediately; the
    # ensuing eviction blocks inside the stalled slow write without holding
    # any lock.
    with ThreadPoolExecutor(4) as ex:
        revise_fut = ex.submit(buff.revise, lambda k, v: 10, 50)
        # Wait until the revision's eviction is stuck in the stalled slow write
        assert slow.write_started.wait(timeout=10)
        assert not revise_fut.done()

        # Hot reads of borrowed and unborrowed fast keys return immediately,
        # without waiting for the slow layer
        def read_hot():
            for _ in range(20):
                for k in ("t0", "t1", "t2", "t3", "t4", "t5", "t6"):
                    assert buff[k] == int(k[1:])

        read_fut = ex.submit(read_hot)
        # Releasing a borrow during the stall may itself block inside a slow
        # write, but it holds no lock and must not stall the readers
        release1_fut = ex.submit(previews1.release)
        # The readers finish without waiting for the slow layer to resume
        assert read_fut.result(timeout=10) is None
        assert not revise_fut.done()

        # Resume the slow layer: the pending evictions complete
        slow.allow_writes.set()
        assert revise_fut.result(timeout=10) == 1
        release1_fut.result(timeout=10)

        previews2.release()

    # The fast layer is now within the new budget
    acc = buff.accounting()
    assert acc.revision == 1
    assert acc.n == 50
    assert acc.weight <= 50
    assert acc.satisfiable
    assert acc.borrowed_weight == 0

    # Values that spilled to the slow layer are still fully readable
    for i in range(10):
        assert buff[f"t{i}"] == i
    acc = buff.accounting()
    assert acc.weight <= 50


def test_revise_while_slow_writes_stall_heavy_borrow():
    """Like test_revise_while_slow_writes_stall, but the new budget is smaller
    than the active borrows: the budget is reported as not immediately
    satisfiable, previews continue, and only after enough borrows are released
    does the fast layer drop within budget.
    """
    slow = StalledDict()
    buff = Buffer({}, slow, n=100, weight=lambda k, v: 1)
    for i in range(10):
        buff[f"t{i}"] = i

    previews = buff.borrow(["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"])
    slow.allow_writes.clear()

    with ThreadPoolExecutor(3) as ex:
        # New budget 50 < borrowed weight 8 * 10 = 80
        revise_fut = ex.submit(buff.revise, lambda k, v: 10, 50)
        assert slow.write_started.wait(timeout=10)

        # Hot reads and one borrow release proceed during the stall
        assert buff["t0"] == 0
        assert buff["t8"] == 8
        acc = buff.accounting()
        assert acc.borrowed_weight == 80
        assert not acc.satisfiable

        slow.allow_writes.set()
        assert revise_fut.result(timeout=10) == 1

        # The budget cannot be met while the borrows are held
        acc = buff.accounting()
        assert not acc.satisfiable
        assert acc.excess_borrowed == 30
        # The preview is undisturbed
        assert dict(previews) == {f"t{i}": i for i in range(8)}
        previews.release()

    buff.evict_until_below_target()
    acc = buff.accounting()
    assert acc.satisfiable
    assert acc.weight <= 50
    for i in range(10):
        assert buff[f"t{i}"] == i


@pytest.mark.stress
@pytest.mark.repeat(utils_test.REPEAT_STRESS_TESTS)
def test_stress_borrow_revise_threadsafe():
    """Concurrent writes, reads, borrows, releases, revisions, and accounting
    snapshots on one Buffer; the metering must stay consistent throughout.
    """
    r = random.Random(42)
    buff = Buffer({}, utils_test.SlowDict(0.001), n=20, weight=lambda k, v: v)
    keys = list("abcdef")
    errors = []

    def record(f):
        def wrapper():
            try:
                f()
            except Exception as e:
                errors.append(e)

        return wrapper

    @record
    def writer():
        for _ in range(100):
            buff[r.choice(keys)] = r.randint(1, 6)

    @record
    def reader():
        for _ in range(100):
            try:
                _ = buff[r.choice(keys)]
            except KeyError:
                pass

    @record
    def borrower():
        for _ in range(50):
            try:
                with buff.borrow(r.sample(keys, r.randint(1, 3))) as handle:
                    for k in handle:
                        handle[k]
            except KeyError:
                pass

    @record
    def reviser():
        rules = [lambda k, v: v, lambda k, v: 2 * v, lambda k, v: 1]
        for _ in range(20):
            buff.revise(weight=r.choice(rules), n=r.choice([10, 20, 30]))

    @record
    def accountant():
        for _ in range(100):
            acc = buff.accounting()
            # A snapshot is always internally consistent and measured by a
            # single rule set
            assert acc.weight == pytest.approx(
                acc.fast_weight + acc.detached_weight
            ), acc
            assert acc.borrowed_weight == pytest.approx(
                acc.pinned_weight + acc.detached_weight
            ), acc
            assert acc.over_budget == pytest.approx(max(0.0, acc.weight - acc.n)), acc
            assert acc.excess_cache + acc.excess_borrowed == pytest.approx(
                acc.over_budget
            ), acc
            assert acc.satisfiable == (acc.borrowed_weight <= acc.n), acc

    with ThreadPoolExecutor(5) as ex:
        futs = [
            ex.submit(writer),
            ex.submit(reader),
            ex.submit(borrower),
            ex.submit(reviser),
            ex.submit(accountant),
        ]
        for fut in futs:
            fut.result(timeout=60)

    assert not errors
    # All borrows were scoped: nothing remains pinned or detached
    acc = buff.accounting()
    assert acc.borrows == 0
    assert acc.borrowed_weight == 0
    assert acc.detached_weight == 0
    assert not buff.fast.pinned
    assert not buff._pinned
    assert not buff._entries_by_key
    # The effective rule measures every billed value
    assert buff.fast.weights == {k: buff.weight(k, v) for k, v in buff.fast.d.items()}
    assert buff.fast.total_weight == sum(buff.fast.weights.values())
    assert acc.weight == buff.fast.total_weight
    # Everything is still fully readable
    for k in keys:
        if k in buff:
            _ = buff[k]
    # The buffer keeps working as a plain mapping afterwards
    buff.clear()
    assert len(buff) == 0
    assert not buff.fast
    assert not buff.slow
    buff["x"] = 1
    buff["y"] = 2
    assert buff["x"] == 1
    assert buff["y"] == 2
    del buff["x"]
    assert "x" not in buff
