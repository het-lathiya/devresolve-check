"""The request limiter when more visitors come than its table can hold, alone and behind the HTTP app."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from ipaddress import ip_network
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

from fastapi.testclient import TestClient

from devresolve_server.api_config import ApiSettings
from devresolve_server.investigation import InvestigationService
from devresolve_server.main import create_app
from devresolve_server.rate_limit import RateLimiter
from devresolve_server.retrieval import build_index


NETWORKS = 5000


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FullTableTests(unittest.TestCase):
    """The limits and the table size of the service: 30 requests in 60 seconds, 1,024 visitors."""

    def setUp(self):
        self.clock = Clock()
        self.limiter = RateLimiter(30, 60, 1024, self.clock)

    def use(self, visitor, times):
        """How many of these requests are answered."""
        return sum(self.limiter.retry_after(visitor) is None for _ in range(times))

    def fill(self, networks=NETWORKS):
        """One request from each of many networks."""
        return sum(self.limiter.retry_after(f"network-{number}") is None for number in range(networks))

    def test_new_visitors_are_answered_when_the_table_is_full(self):
        self.assertEqual(self.fill(), NETWORKS)
        self.assertEqual(len(self.limiter._windows), 1024)
        for number in range(200):
            # At least half of the allowance is left for somebody who comes late.
            self.assertGreaterEqual(self.use(f"late-{number}", 15), 15, number)
        self.assertEqual(len(self.limiter._windows), 1024)

    def test_an_exhausted_visitor_stays_limited_until_the_window_ends(self):
        self.assertEqual(self.use("busy", 31), 30)
        for step in range(1, 6):
            self.clock.now += 10
            self.fill()
            self.assertEqual(self.limiter.retry_after("busy"), 60 - 10 * step)
        self.clock.now += 9.5
        self.assertEqual(self.limiter.retry_after("busy"), 1)
        self.clock.now += .5
        self.assertEqual(self.use("busy", 31), 30)

    def test_a_partly_used_allowance_does_not_come_back(self):
        used = {f"visitor-{count}": count for count in range(1, 30)}
        for visitor, count in used.items():
            self.assertEqual(self.use(visitor, count), count)
        self.fill()
        for visitor, count in used.items():
            left = self.use(visitor, 60)
            self.assertLessEqual(left, 30 - count, visitor)
            # Who used half keeps the exact record. Who used less can lose some of the rest, never gain.
            if count >= 15:
                self.assertEqual(left, 30 - count, visitor)

    def test_everything_is_normal_after_the_window(self):
        self.use("busy", 31)
        self.fill()
        self.clock.now += 60
        for visitor in ("busy", "network-1", "network-4999", "new"):
            self.assertEqual(self.use(visitor, 31), 30, visitor)
        self.assertEqual(len(self.limiter._windows), 4)

    def test_what_many_networks_can_still_do(self):
        """Not wanted, but known: 15 requests for each place in the table close it for new visitors until the end."""
        places = 1024
        self.assertEqual(self.use("regular", 15), 15)
        self.assertEqual(self.fill(places * 15), (places - 1) * 15)
        self.clock.now += 20
        self.assertEqual(self.limiter.retry_after("new"), 40)
        # Whoever has a record goes on.
        self.assertEqual(self.use("regular", 30), 15)
        self.clock.now += 40
        self.assertIsNone(self.limiter.retry_after("new"))

    def test_nobody_gets_more_than_the_allowance(self):
        """Random visits against plain counting without any bound, with small limits so that every branch is met."""
        for seed in range(150):
            draw = Random(seed)
            limit, places = draw.randint(1, 9), draw.randint(1, 6)
            clock = Clock()
            limiter = RateLimiter(limit, 10, places, clock)
            answered, end = Counter(), 0.0
            for _ in range(400):
                clock.now += draw.choice((0, 0, 0, 0, .25, 1))
                if clock.now >= end:
                    answered, end = Counter(), clock.now + 10
                visitor = min(draw.randrange(12), draw.randrange(12))
                wait = limiter.retry_after(visitor)
                self.assertLessEqual(len(limiter._windows), places)
                if wait is None:
                    answered[visitor] += 1
                    self.assertLessEqual(answered[visitor], limit, seed)
                else:
                    self.assertTrue(0 <= wait - (end - clock.now) < 1 and wait >= 1, (seed, wait))
                    # As long as everybody fits into the table, only a used up allowance is a reason.
                    if len(answered.keys() | {visitor}) <= places:
                        self.assertEqual(answered[visitor], limit, seed)

    def test_parallel_visitors_share_one_correct_table(self):
        limiter = RateLimiter(30, 60, 64, self.clock)
        visitors = [f"busy-{number}" for number in range(8)] * 60 + [f"network-{number}" for number in range(400)]
        Random(1).shuffle(visitors)
        for number in range(8):
            for _ in range(15):
                self.assertIsNone(limiter.retry_after(f"busy-{number}"))
        with ThreadPoolExecutor(max_workers=8) as tasks:
            answers = list(tasks.map(lambda visitor: (visitor, limiter.retry_after(visitor)), visitors))
        found = Counter(visitor for visitor, wait in answers if wait is None)
        self.assertEqual([found[f"busy-{number}"] for number in range(8)], [15] * 8)
        self.assertEqual({wait for _, wait in answers}, {None, 60})
        self.assertEqual(len(limiter._windows), 64)

    def test_time_of_a_request_does_not_grow_with_the_table(self):
        def seconds(places):
            """The best of some runs, for requests of new visitors to a full table with the largest allowance."""
            limiter = RateLimiter(10000, 60, places, self.clock)
            for number in range(places):
                limiter.retry_after(f"first-{number}")
            best = []
            for run in range(5):
                start = perf_counter()
                for number in range(2000):
                    limiter.retry_after(f"{run}-{number}")
                best.append(perf_counter() - start)
            return min(best)
        # The largest table is 100 times as big. A scan of it for each request would take about 100 times as long.
        self.assertLess(seconds(10000), 10 * seconds(100))


class FullTableHttpTests(unittest.TestCase):
    def test_many_networks_do_not_lock_out_a_visitor(self):
        """/64 networks of one /48, as the edge of the host would report them. Only the clock is not real."""
        with TemporaryDirectory() as folder:
            index = Path(folder) / "index.sqlite"
            build_index(index=index)
            clock = Clock()
            settings = ApiSettings.from_environment({"DEVRESOLVE_INDEX": str(index),
                                                     "CLIENT_IP_HEADER": "CF-Connecting-IP"})
            application = create_app(settings, service_factory=lambda c: InvestigationService(c.index), clock=clock)
            with TestClient(application) as client:
                def visit(address, investigation=False):
                    headers = {"CF-Connecting-IP": address}
                    if investigation:
                        return client.post("/v1/investigations", headers=headers,
                                           json={"report": "OneHotEncoder(sparse=False)", "target": "1.8.0"})
                    return client.get("/v1/catalog/no-such-entry", headers=headers)

                def exhaust(address, allowed, investigation):
                    codes = [visit(address, investigation).status_code for _ in range(allowed + 1)]
                    self.assertEqual((codes.count(429), codes[-1]), (1, 429))
                exhaust("192.0.2.1", 30, True)
                exhaust("2001:db8:ffff:1::1", 120, False)
                networks = ip_network("2001:db8:1::/48").subnets(new_prefix=64)
                addresses = [str(next(networks)[1]) for _ in range(1500)]
                self.assertEqual({visit(address).status_code for address in addresses}, {404})
                # The two limiters share nothing, so the table for investigations is filled directly.
                fill = application.state.rate_limiter.retry_after
                self.assertEqual({fill(f"visitor:{number}") for number in range(NETWORKS)}, {None})
                clock.now += 20
                self.assertEqual(visit("192.0.2.2", True).json()["status"], "answer")
                self.assertEqual(visit("192.0.2.2").status_code, 404)
                self.assertEqual(visit("2001:db8:2::1").status_code, 404)
                for limited, investigation in (("192.0.2.1", True), ("2001:db8:ffff:1::2", False)):
                    denied = visit(limited, investigation)
                    self.assertEqual((denied.status_code, denied.headers["Retry-After"]), (429, "40"))
                    self.assertEqual(denied.json()["code"], "rate_limited")
                for limiter in (application.state.rate_limiter, application.state.catalog_rate_limiter):
                    self.assertEqual(len(limiter._windows), 1024)
                clock.now += 40
                self.assertEqual(visit("192.0.2.1", True).status_code, 200)
                self.assertEqual(visit("2001:db8:ffff:1::1").status_code, 404)


if __name__ == "__main__":
    unittest.main()
