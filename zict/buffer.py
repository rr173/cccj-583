from __future__ import annotations

from collections.abc import (
    Callable,
    ItemsView,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    ValuesView,
)
from dataclasses import dataclass
from itertools import chain
from typing import Generic

from zict.common import KT, VT, ZictBase, close, discard, flush, locked
from zict.lru import LRU
from zict.utils import InsertionSortedSet


class RevisionError(Exception):
    """The weight rule submitted to :meth:`Buffer.revise` could not measure every
    value that is currently billed to the fast mapping. The revision was
    discarded; the buffer still runs with the previously effective weight rule
    and budget, and previously admitted requests are unaffected.

    Attributes
    ----------
    errors: dict
        Mapping of key -> exception raised by the rejected weight rule, for
        every value that could not be measured.
    """

    errors: dict[object, Exception]

    def __init__(self, errors: dict[object, Exception]) -> None:
        self.errors = dict(errors)
        keys = ", ".join(repr(k) for k in list(self.errors)[:5])
        if len(self.errors) > 5:
            keys += ", ..."
        super().__init__(
            f"Weight rule cannot measure {len(self.errors)} value(s); "
            f"revision discarded. Unmeasurable keys: {keys}"
        )


@dataclass(frozen=True)
class Accounting:
    """Point-in-time snapshot of the fast-layer metering of a :class:`Buffer`,
    as returned by :meth:`Buffer.accounting`.

    Every weight in a snapshot is measured by the single weight rule identified
    by :attr:`revision`; a snapshot never mixes measurements taken with
    different rules, so it cannot masquerade an over-budget state as a
    compliant one.
    """

    #: Generation of the (weight rule, budget) pair these numbers were measured
    #: with. Compare against :meth:`Buffer.revise`'s return value to learn
    #: which rule set is in effect.
    revision: int
    #: Budget: target maximum weight of the fast layer
    n: float
    #: Total weight currently billed to the fast layer, including borrowed
    #: values that are still in memory
    weight: float
    #: Weight of the values currently stored in the fast mapping
    fast_weight: float
    #: Weight held by active borrows. It cannot be reclaimed by eviction.
    borrowed_weight: float
    #: Borrowed weight of values that are still the current value of their key
    #: in the fast mapping
    pinned_weight: float
    #: Borrowed weight of values that were overwritten or deleted after being
    #: borrowed; they are kept in memory by the borrow handles
    detached_weight: float
    #: Weight that eviction can still reclaim (regular, unborrowed cache)
    evictable_weight: float
    #: How much ``weight`` exceeds the budget (0 when within budget)
    over_budget: float
    #: Part of ``over_budget`` that eviction of regular cache can reclaim
    excess_cache: float
    #: Part of ``over_budget`` that is locked in active borrows and cannot be
    #: reclaimed until the borrows are released
    excess_borrowed: float
    #: False when the budget cannot be met right now because the active borrows
    #: alone weigh more than it
    satisfiable: bool
    #: Number of active borrows
    borrows: int


class _BorrowEntry(Generic[KT, VT]):
    """Bookkeeping for a single key held by a :class:`Borrow`."""

    __slots__ = ("key", "value", "weight", "covered")

    key: KT
    value: VT
    weight: float
    #: True while the borrowed value is still the current value of the key
    #: in the fast mapping (its weight is billed through the LRU). False
    #: after the key was overwritten or deleted: the borrowed value is kept
    #: alive by the borrow handle and its weight is billed through
    #: Buffer._detached_weight.
    covered: bool

    def __init__(self, key: KT, value: VT, weight: float) -> None:
        self.key = key
        self.value = value
        self.weight = weight
        self.covered = True


class Borrow(Mapping[KT, VT]):
    """Confirmed, billed borrow of a subset of a :class:`Buffer`'s keys.

    Created by :meth:`Buffer.borrow`; do not instantiate directly.

    While the borrow is active, the borrowed keys are pinned in the fast
    mapping: they are never evicted to the slow mapping, and reading them
    through either the buffer or this handle returns the borrowed values. If a
    borrowed key is overwritten in the buffer, the buffer serves the new value
    while this handle keeps serving the value that was confirmed at borrow
    time; the weight of the old value remains billed to the fast layer until
    :meth:`release` is called.

    Use as a context manager, or call :meth:`release` explicitly.
    """

    _buffer: Buffer[KT, VT]
    _id: int
    _entries: dict[KT, _BorrowEntry[KT, VT]]
    _active: bool

    def __init__(self, buffer: Buffer[KT, VT], id: int) -> None:
        self._buffer = buffer
        self._id = id
        self._entries = {}
        self._active = False

    def __getitem__(self, key: KT) -> VT:
        """The value that was confirmed for *key* at borrow time"""
        return self._entries[key].value

    def __iter__(self) -> Iterator[KT]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def active(self) -> bool:
        """False after :meth:`release` has been called"""
        return self._active

    @property
    def weight(self) -> float:
        """Weight currently billed to the fast layer for this borrow"""
        buffer = self._buffer
        with buffer.lock, buffer.fast.lock:
            return sum(
                buffer.fast.weights[entry.key] if entry.covered else entry.weight
                for entry in self._entries.values()
            )

    def release(self) -> None:
        """End the borrow: unpin the borrowed keys and evict the fast layer
        back within budget. Idempotent.
        """
        buffer = self._buffer
        with buffer.lock:
            if not self._active:
                return
            self._active = False
            entries = list(self._entries.values())
            self._entries.clear()
            for entry in entries:
                buffer._release_entry_locked(entry)
            buffer._borrows.pop(self._id, None)
        # Evict without holding any lock: eviction writes to the slow mapping
        # and may be arbitrarily slow.
        buffer.evict_until_below_target()

    def __enter__(self) -> Borrow[KT, VT]:
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def __repr__(self) -> str:
        state = "active" if self._active else "released"
        return f"<Borrow: {len(self._entries)} keys, {state}>"


class Buffer(ZictBase[KT, VT]):
    """Buffer one dictionary on top of another

    This creates a MutableMapping by combining two MutableMappings, one that
    feeds into the other when it overflows, based on an LRU mechanism.  When
    the first evicts elements these get placed into the second. When an item
    is retrieved from the second it is placed back into the first.

    Parameters
    ----------
    fast: MutableMapping
    slow: MutableMapping
    n: float
        Number of elements to keep, or total weight if ``weight`` is used.
    weight: f(k, v) -> float, optional
        Weight of each key/value pair (default: 1)
    fast_to_slow_callbacks: list of callables
        These functions run every time data moves from the fast to the slow
        mapping. They take two arguments, a key and a value.
        If an exception occurs during a fast_to_slow_callbacks (e.g a callback tried
        storing to disk and raised a disk full error) the key will remain in the LRU.
    slow_to_fast_callbacks: list of callables
        These functions run every time data moves form the slow to the fast mapping.

    Notes
    -----
    If you call methods of this class from multiple threads, access will be fast as long
    as all methods of ``fast``, plus ``slow.__contains__`` and ``slow.__delitem__``, are
    fast. ``slow.__getitem__``, ``slow.__setitem__`` and callbacks are not protected
    by locks.

    The weight rule and the budget of the fast layer can be revised in place,
    in the same process, with :meth:`revise`; :meth:`accounting` reports the
    currently effective metering. A subset of keys can be temporarily protected
    from eviction and snapshotted with :meth:`borrow`.

    Examples
    --------
    >>> fast = {}
    >>> slow = Func(dumps, loads, File('storage/'))  # doctest: +SKIP
    >>> def weight(k, v):
    ...     return sys.getsizeof(v)
    >>> buff = Buffer(fast, slow, 1e8, weight=weight)  # doctest: +SKIP

    See Also
    --------
    LRU
    """

    fast: LRU[KT, VT]
    slow: MutableMapping[KT, VT]
    weight: Callable[[KT, VT], float]
    fast_to_slow_callbacks: list[Callable[[KT, VT], None]]
    slow_to_fast_callbacks: list[Callable[[KT, VT], None]]
    _cancel_restore: dict[KT, bool]
    #: Number of covered borrow entries per fast-layer key
    _pinned: dict[KT, int]
    #: All borrow entries (covered and detached) per key
    _entries_by_key: dict[KT, list[_BorrowEntry[KT, VT]]]
    #: Active borrows, by id
    _borrows: dict[int, Borrow[KT, VT]]
    #: Weight of borrowed values that are no longer stored in the fast mapping
    _detached_weight: float
    #: Generation of the currently effective (weight rule, budget) pair
    _revision: int
    _next_borrow_id: int

    def __init__(
        self,
        fast: MutableMapping[KT, VT],
        slow: MutableMapping[KT, VT],
        n: float,
        weight: Callable[[KT, VT], float] = lambda k, v: 1,
        fast_to_slow_callbacks: Callable[[KT, VT], None]
        | list[Callable[[KT, VT], None]]
        | None = None,
        slow_to_fast_callbacks: Callable[[KT, VT], None]
        | list[Callable[[KT, VT], None]]
        | None = None,
    ):
        super().__init__()
        self.fast = LRU(
            n,
            fast,
            weight=weight,
            on_evict=[self.fast_to_slow],
            on_cancel_evict=[self._cancel_evict],
        )
        self.slow = slow
        self.weight = weight
        if callable(fast_to_slow_callbacks):
            fast_to_slow_callbacks = [fast_to_slow_callbacks]
        if callable(slow_to_fast_callbacks):
            slow_to_fast_callbacks = [slow_to_fast_callbacks]
        self.fast_to_slow_callbacks = fast_to_slow_callbacks or []
        self.slow_to_fast_callbacks = slow_to_fast_callbacks or []
        self._cancel_restore = {}
        self._pinned = {}
        self._entries_by_key = {}
        self._borrows = {}
        self._detached_weight = 0.0
        self._revision = 0
        self._next_borrow_id = 0

    @property
    def n(self) -> float:
        """Maximum weight in the fast mapping before eviction happens.
        Can be updated; this won't trigger eviction by itself; you should call
        :meth:`evict_until_below_target` afterwards. Note that updating this
        attribute alone does not re-measure the values already stored; use
        :meth:`revise` to atomically adopt a new budget and/or weight rule and
        re-measure everything that is currently billed.

        See also
        --------
        offset
        revise
        evict_until_below_target
        LRU.n
        LRU.offset
        """
        return self.fast.n

    @n.setter
    def n(self, value: float) -> None:
        self.fast.n = value

    @property
    def offset(self) -> float:
        """Offset to add to the total weight in the fast buffer to determine when
        eviction happens. Note that increasing offset is not the same as decreasing n,
        as the latter also changes what keys qualify as "heavy" and should not be stored
        in fast.

        Always starts at zero and can be updated; this won't trigger eviction by itself;
        you should call :meth:`evict_until_below_target` afterwards.

        See also
        --------
        n
        evict_until_below_target
        LRU.n
        LRU.offset
        """
        return self.fast.offset

    @offset.setter
    def offset(self, value: float) -> None:
        self.fast.offset = value

    def fast_to_slow(self, key: KT, value: VT) -> None:
        self.slow[key] = value
        try:
            for cb in self.fast_to_slow_callbacks:
                cb(key, value)
        # LRU catches exception, raises and makes sure keys are not lost and located in
        # fast.
        except Exception:
            del self.slow[key]
            raise

    def slow_to_fast(self, key: KT) -> VT:
        self._cancel_restore[key] = False
        try:
            with self.unlock():
                value = self.slow[key]
            # .get(): a concurrent restore of the same key may have already
            # consumed and deleted the flag
            if self._cancel_restore.get(key):
                raise KeyError(key)
        finally:
            self._cancel_restore.pop(key, None)

        if key not in self.slow:
            # A concurrent restore of the same key already moved it to fast,
            # or it was overwritten or deleted while it was being read from
            # slow without the cancel flag surviving (the concurrent restore
            # consumed it). Serve whatever is current in fast, if anything.
            with self.fast.lock:
                if key not in self.fast.d:
                    raise KeyError(key)
                return self.fast.d[key]

        # Avoid useless movement for heavy values
        w = self.weight(key, value)
        if w <= self.n:
            # Multithreaded edge case:
            # - Thread 1 starts slow_to_fast(x) and puts it at the top of fast
            # - This causes the eviction of older key(s)
            # - While thread 1 is evicting older keys, thread 2 is loading fast with
            #   set_noevict()
            # - By the time the eviction of the older key(s) is done, there is
            #   enough weight in fast that thread 1 will spill x
            # - If the below code was just `self.fast[key] = value; del
            #   self.slow[key]` now the key would be in neither slow nor fast!
            self.fast.set_noevict(key, value)
            # discard(), not del: a concurrent restore of the same key may have
            # already removed it
            discard(self.slow, key)

        with self.unlock():
            self.evict_until_below_target()
            for cb in self.slow_to_fast_callbacks:
                cb(key, value)

        return value

    @locked
    def __getitem__(self, key: KT) -> VT:
        try:
            return self.fast[key]
        except KeyError:
            return self.slow_to_fast(key)

    def __setitem__(self, key: KT, value: VT) -> None:
        self.set_noevict(key, value)
        self._evict_after_write(key)

    @locked
    def set_noevict(self, key: KT, value: VT) -> None:
        """Variant of ``__setitem__`` that does not move keys from fast to slow if the
        total weight exceeds n
        """
        discard(self.slow, key)
        if key in self._cancel_restore:
            self._cancel_restore[key] = True
        # If the key is currently borrowed, the borrowed value must survive the
        # overwrite: bill it separately and keep it alive in the borrow handle.
        # The LRU pin is only lifted after the new value has landed, so that
        # the old value cannot be evicted to slow in between.
        detached = self._detach_locked(key)
        try:
            self.fast.set_noevict(key, value)
        finally:
            if detached:
                self.fast.unpin(key)

    def _evict_after_write(self, key: KT) -> None:
        """Evict after a write. Must be called without any lock held, so that
        slow writes performed by the eviction callbacks never block fast-layer
        reads.
        """
        try:
            self.evict_until_below_target()
        except Exception:
            # Mirror LRU.__setitem__: weight(value) > n and evicting the key we
            # just inserted failed. Evict the rest of the LRU instead.
            if self.fast.weights.get(key, 0) > self.n and key not in self.fast.heavy:
                try:
                    while len(self.fast.d) > 1:
                        self.fast.evict()
                except Exception:
                    pass
            raise

    def evict_until_below_target(self, n: float | None = None) -> None:
        """Evict key/value pairs from the fast to the slow mapping until the
        total billed weight of the fast layer falls below the target.

        The effective target is reduced by the weight of borrowed values that
        are no longer stored in the fast mapping (see :meth:`borrow`), so that
        the fast-layer budget also covers borrowed values still in memory.
        Keys pinned by active borrows are never evicted; if only borrowed
        weight remains above the target, this method returns without reaching
        it — inspect :meth:`accounting` to tell apart reclaimable excess from
        excess locked in borrows.

        Wrapper around :meth:`zict.LRU.evict_until_below_target`.
        Presented here to allow easier overriding.
        """
        with self.lock:
            detached = self._detached_weight
            if n is None:
                n = self.fast.n
        self.fast.evict_until_below_target(n - detached)

    @property
    def revision(self) -> int:
        """Generation of the currently effective (weight rule, budget) pair.

        Starts at 0 and increases by one on every successful :meth:`revise`.
        Compare against the return value of :meth:`revise` to learn which rule
        set is in effect.
        """
        return self._revision

    def accounting(self) -> Accounting:
        """Measure the current fast-layer billing, for on-duty inspection of a
        running service.

        Reports the budget, the total billed weight, and how much of it is
        locked in active borrows and cannot be reclaimed by eviction, so that
        an excess over the budget can be attributed to either regular cache
        (fixable by eviction) or non-reclaimable borrows (fixable only by
        releasing borrows).

        The snapshot is taken atomically: every number in it is measured by
        the single rule set identified by ``revision``. Repeated calls never
        blend old-rule and new-rule measurements into a result that only
        appears to be within budget.

        See Also
        --------
        revise
        borrow
        """
        with self.lock, self.fast.lock:
            n = self.fast.n
            revision = self._revision
            fast_weight = self.fast.total_weight
            # .get(): a key that is being restored from slow for a borrow is
            # already pinned but not billed to the fast mapping yet
            pinned_weight = sum(self.fast.weights.get(k, 0.0) for k in self._pinned)
            detached_weight = self._detached_weight
            borrows = len(self._borrows)
        weight = fast_weight + detached_weight
        borrowed_weight = pinned_weight + detached_weight
        over_budget = max(0.0, weight - n)
        excess_borrowed = max(0.0, borrowed_weight - n)
        return Accounting(
            revision=revision,
            n=n,
            weight=weight,
            fast_weight=fast_weight,
            borrowed_weight=borrowed_weight,
            pinned_weight=pinned_weight,
            detached_weight=detached_weight,
            evictable_weight=fast_weight - pinned_weight,
            over_budget=over_budget,
            excess_cache=over_budget - excess_borrowed,
            excess_borrowed=excess_borrowed,
            satisfiable=borrowed_weight <= n,
            borrows=borrows,
        )

    def revise(
        self,
        weight: Callable[[KT, VT], float] | None = None,
        n: float | None = None,
    ) -> int:
        """Atomically adopt a new weight rule and/or a new fast-layer budget on
        this very Buffer object, while the service is running.

        Every value currently billed to the fast layer — values stored before
        the switch as well as values kept in memory by active borrows — is
        re-measured with the new rule; the fast layer is then evicted down to
        the new budget. Values written while the revision is being applied and
        values restored from the slow mapping afterwards are measured with the
        newly effective rule, so at any moment all fast-layer metering follows
        exactly one rule set: the one reported by :attr:`revision` and
        :meth:`accounting`.

        If the new rule raises while measuring any currently billed value, the
        whole revision is discarded — the buffer keeps running with the
        previously effective rule and budget, previously admitted requests are
        unaffected — and :class:`RevisionError` is raised, listing the values
        that could not be measured.

        Parameters
        ----------
        weight: f(k, v) -> float, optional
            New weight rule. Defaults to the currently effective rule.
        n: float, optional
            New budget for the fast layer. The budget also covers borrowed
            values that are still in memory; if *n* is smaller than the weight
            of the currently active borrows, the revision still takes effect
            and :meth:`accounting` reports the budget as not immediately
            satisfiable until enough borrows are released.

        Returns
        -------
        int
            The revision id of the newly effective rule set.

        See Also
        --------
        accounting
        borrow
        n
        """
        if weight is None and n is None:
            raise ValueError("revise() needs a new weight rule and/or a new budget")
        with self.lock, self.fast.lock:
            new_weight = self.weight if weight is None else weight
            new_n = self.fast.n if n is None else n

            # Measure first, commit later: if the new rule cannot measure some
            # billed value, nothing changes.
            errors: dict[object, Exception] = {}
            new_weights: dict[KT, float] = {}
            for k, v in self.fast.d.items():
                try:
                    new_weights[k] = new_weight(k, v)
                except Exception as e:
                    errors[k] = e
            detached_entries = [
                entry
                for entries in self._entries_by_key.values()
                for entry in entries
                if not entry.covered
            ]
            new_detached_weights: list[float] = []
            for entry in detached_entries:
                try:
                    new_detached_weights.append(new_weight(entry.key, entry.value))
                except Exception as e:
                    errors.setdefault(entry.key, e)
            if errors:
                raise RevisionError(errors)

            self.weight = new_weight
            self.fast.weight = new_weight
            self.fast.n = new_n
            self.fast.weights = new_weights
            self.fast.total_weight = sum(new_weights.values())
            self.fast.heavy = InsertionSortedSet(
                k for k, w in new_weights.items() if w > new_n
            )
            for entry, w in zip(detached_entries, new_detached_weights):
                entry.weight = w
            self._detached_weight = sum(new_detached_weights)
            self._revision += 1
            revision = self._revision

        # Evict without holding any lock: eviction callbacks write to the slow
        # mapping and may be arbitrarily slow; they must not stall fast reads.
        self.evict_until_below_target()
        return revision

    def borrow(self, keys: Iterable[KT]) -> Borrow[KT, VT]:
        """Borrow a subset of keys for a billed, scoped period, e.g. while a
        preview is being generated.

        The confirmed keys are pinned in the fast mapping: for the whole
        duration of the borrow they are never evicted to the slow mapping, and
        reading them — through the buffer or through the returned handle —
        always returns the borrowed data from the fast layer. Keys that are in
        the slow mapping are restored to the fast mapping first.

        The borrowed weight remains billed to the fast-layer budget for the
        whole borrow, including borrowed values that stay in memory after
        their key was overwritten or deleted: a late overwrite forms a new
        current value in the buffer, but the handle keeps serving the value
        that was confirmed at borrow time.

        All keys must exist; if any is missing, KeyError is raised and nothing
        is borrowed. The confirmed scope of the borrow is exactly the set of
        keys carried by the returned handle.

        Returns
        -------
        Borrow
            A read-only mapping of the borrowed keys to their confirmed
            values. Call :meth:`Borrow.release` — or use it as a context
            manager — to end the borrow; this unpins the keys and evicts the
            fast layer back within budget.

        See Also
        --------
        accounting
        revise
        """
        with self.lock:
            handle: Borrow[KT, VT] = Borrow(self, self._next_borrow_id)
            self._next_borrow_id += 1
            try:
                for key in dict.fromkeys(keys):
                    self._borrow_confirm_locked(handle, key)
            except Exception:
                for entry in list(handle._entries.values()):
                    self._release_entry_locked(entry)
                handle._entries.clear()
                raise
            handle._active = True
            self._borrows[handle._id] = handle
        return handle

    def _borrow_confirm_locked(self, handle: Borrow[KT, VT], key: KT) -> None:
        """Confirm a single key of a borrow. self.lock must be held."""
        with self.fast.lock:
            if key in self.fast.d:
                entry = _BorrowEntry(key, self.fast.d[key], self.fast.weights[key])
                self.fast.pinned.add(key)
                self._pinned[key] = self._pinned.get(key, 0) + 1
                self._entries_by_key.setdefault(key, []).append(entry)
                handle._entries[key] = entry
                return
        if key not in self.slow:
            raise KeyError(key)
        # Pin the key before restoring it, so that it cannot be evicted back
        # to slow before the borrow is confirmed.
        self.fast.pin(key)
        self._pinned[key] = self._pinned.get(key, 0) + 1
        try:
            value = self._restore_for_borrow_locked(key)
        except Exception:
            remaining = self._pinned[key] - 1
            if remaining:
                self._pinned[key] = remaining
            else:
                del self._pinned[key]
                self.fast.unpin(key)
            raise
        with self.fast.lock:
            entry = _BorrowEntry(key, value, self.fast.weights[key])
        self._entries_by_key.setdefault(key, []).append(entry)
        handle._entries[key] = entry

    def _restore_for_borrow_locked(self, key: KT) -> VT:
        """Restore a key from the slow mapping to the fast mapping so that it
        can be borrowed. Unlike :meth:`slow_to_fast`, values heavier than n
        are restored too.

        self.lock must be held; it is temporarily released around the slow
        read, the eviction pass, and the callbacks, exactly like
        :meth:`slow_to_fast` does.
        """
        self._cancel_restore[key] = False
        try:
            try:
                with self.unlock():
                    value = self.slow[key]
                cancelled = self._cancel_restore.get(key, False)
            except KeyError:
                # The key was deleted or overwritten while it was being read
                # from slow
                cancelled = True
        finally:
            self._cancel_restore.pop(key, None)
        if cancelled or key not in self.slow:
            # The key was overwritten, deleted, or restored by a concurrent
            # borrow while it was being read from slow. Confirm whatever is
            # current, if anything.
            return self._current_fast_value_locked(key)
        self.fast.set_noevict(key, value)
        discard(self.slow, key)
        with self.unlock():
            self.evict_until_below_target()
            for cb in self.slow_to_fast_callbacks:
                cb(key, value)
        # The key may have been overwritten or deleted while the lock was
        # released above; the borrow confirms whatever is current now.
        return self._current_fast_value_locked(key)

    def _current_fast_value_locked(self, key: KT) -> VT:
        """The current value of *key* in the fast mapping.

        self.lock must be held.
        """
        with self.fast.lock:
            if key not in self.fast.d:
                raise KeyError(key)
            return self.fast.d[key]

    def _detach_locked(self, key: KT) -> bool:
        """Mark every covered borrow entry for *key* as detached and bill its
        weight to ``_detached_weight``.

        The LRU pin is left in place; the caller must replace or delete the
        fast-layer value next, and then call ``self.fast.unpin(key)`` if this
        returned True. self.lock must be held.

        Returns
        -------
        True if any entry was detached.
        """
        entries = self._entries_by_key.get(key)
        if not entries:
            return False
        covered = [entry for entry in entries if entry.covered]
        if not covered:
            return False
        with self.fast.lock:
            weight = self.fast.weights[key]
        for entry in covered:
            entry.covered = False
            entry.weight = weight
            self._detached_weight += weight
        del self._pinned[key]
        return True

    def _release_entry_locked(self, entry: _BorrowEntry[KT, VT]) -> None:
        """Release a single borrow entry. self.lock must be held."""
        key = entry.key
        entries = self._entries_by_key.get(key)
        if entries is not None:
            entries.remove(entry)
            if not entries:
                del self._entries_by_key[key]
        if entry.covered:
            remaining = self._pinned[key] - 1
            if remaining:
                self._pinned[key] = remaining
            else:
                del self._pinned[key]
                self.fast.unpin(key)
        else:
            self._detached_weight -= entry.weight

    @locked
    def __delitem__(self, key: KT) -> None:
        if key in self._cancel_restore:
            self._cancel_restore[key] = True
        detached = self._detach_locked(key)
        try:
            try:
                del self.fast[key]
            except KeyError:
                del self.slow[key]
        finally:
            if detached:
                self.fast.unpin(key)

    @locked
    def _cancel_evict(self, key: KT, value: VT) -> None:
        discard(self.slow, key)

    def values(self) -> ValuesView[VT]:
        return BufferValuesView(self)

    def items(self) -> ItemsView[KT, VT]:
        return BufferItemsView(self)

    def __len__(self) -> int:
        with self.lock, self.fast.lock:
            return (
                len(self.fast)
                + len(self.slow)
                - sum(
                    k in self.fast and k in self.slow
                    for k in chain(self._cancel_restore, self.fast._cancel_evict)
                )
            )

    def __iter__(self) -> Iterator[KT]:
        """Make sure that the iteration is not disrupted if you evict/restore a key in
        the middle of it
        """
        seen = set()
        while True:
            try:
                for d in (self.fast, self.slow):
                    for key in d:
                        if key not in seen:
                            seen.add(key)
                            yield key
                return
            except RuntimeError:
                pass

    def __contains__(self, key: object) -> bool:
        return key in self.fast or key in self.slow

    def __str__(self) -> str:
        return f"Buffer<{self.fast}, {self.slow}>"

    __repr__ = __str__

    def flush(self) -> None:
        flush(self.fast, self.slow)

    def close(self) -> None:
        close(self.fast, self.slow)


class BufferItemsView(ItemsView[KT, VT]):
    _mapping: Buffer  # FIXME CPython implementation detail
    __slots__ = ()

    def __iter__(self) -> Iterator[tuple[KT, VT]]:
        # Avoid changing the LRU
        return chain(self._mapping.fast.items(), self._mapping.slow.items())


class BufferValuesView(ValuesView[VT]):
    _mapping: Buffer  # FIXME CPython implementation detail
    __slots__ = ()

    def __contains__(self, value: object) -> bool:
        # Avoid changing the LRU
        return any(value == v for v in self)

    def __iter__(self) -> Iterator[VT]:
        # Avoid changing the LRU
        return chain(self._mapping.fast.values(), self._mapping.slow.values())
