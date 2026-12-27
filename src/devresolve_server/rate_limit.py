"""Thread-safe, bounded fixed-window limiting by the client key it is given.

One window is shared by all clients. It starts with the first request after the last one ended, and then every record
is dropped at once. So no request has to search for expired records.

The table holds at most `max_clients` records. When it is full, a new client takes the place of the one that used least,
together with its count. This gives nothing away: whoever returns after losing a record gets a count that is at least as
high as the lost one, so filling the table never gives an allowance back. A record that used half of its allowance is
never replaced, and a new client has at least half of its allowance left.

The cost: in a crowd, a client that used less than half can lose a part of the rest to others. And somebody with many
networks can still close the table for new clients, but needs half an allowance for every place in it (with 30 requests
and 1,024 places, 15,360 requests in one window instead of 1,024). Clients with a record go on, and the window ends for
all at the same time. An unlimited number of clients cannot be counted exactly in bounded memory, so this table does not
replace the protection of the host against floods.
"""

from collections import defaultdict
from math import ceil
from threading import Lock
from time import monotonic
from typing import Callable


class RateLimiter:
    def __init__(self, limit: int, window_seconds: int, max_clients: int,
                 clock: Callable[[], float] = monotonic):
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self.clock = clock
        self._lock = Lock()
        self._start(float("-inf"))

    def _start(self, now: float) -> None:
        self._expires = now + self.window_seconds
        self._windows: dict[str, int] = {}
        # The clients that may be replaced, by their count. A dictionary removes one client without a search.
        self._replaceable: defaultdict[int, dict[str, None]] = defaultdict(dict)
        self._lowest = 1

    def _free_place(self) -> int | None:
        """Drop a record with the lowest count and return this count. None when every client used half or more.

        Counts only grow while the table is full, so the search for the lowest one never has to go back.
        """
        while 2 * self._lowest < self.limit:
            if clients := self._replaceable[self._lowest]:
                # The latest one, so that a client from before the crowd is replaced last.
                del self._windows[clients.popitem()[0]]
                return self._lowest
            self._lowest += 1
        return None

    def retry_after(self, peer: str) -> int | None:
        """Consume one request allowance, or return whole seconds until retry."""
        with self._lock:
            now = self.clock()
            if now >= self._expires:
                self._start(now)
            count = self._windows.get(peer, 0)
            if not count and len(self._windows) >= self.max_clients:
                count = self._free_place()
            if count is None or count >= self.limit:
                return max(1, ceil(self._expires - now))
            self._replaceable[count].pop(peer, None)
            count += 1
            self._windows[peer] = count
            if 2 * count < self.limit:
                self._replaceable[count][peer] = None
            return None
