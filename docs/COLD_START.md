# The page gave up while the server was waking

A report about one fault of the public [website](https://dev-resolve.vercel.app), its repair and what is still open. The times were taken by hand and have no saved record.

**In short:** the debugger page called a sleeping server unreachable after 5 seconds and never asked again by itself. The server needed a minute or more to wake. Now the page waits for it, for up to 240 seconds, and sends a waiting report exactly once.

## What visitors saw

The debugger is the only part of the website that needs the server. The server runs on a free plan and sleeps after about 15 minutes without a visitor. The next visitor wakes it.

When the page opened, it asked the server once, with three requests at the same time. Each request ended after 5 seconds. Then the page showed the server as unreachable and stopped. A visitor who waited saw no change, even when the server was ready a minute later. The page only asked again after a click, or when the browser had been offline and came back. A report that was sent in that time failed after 15 seconds and had to be sent again.

## How long a wake-up took

| Wake-up | Time | Measured on |
| --- | --- | --- |
| First | between 125 and 183 seconds | 22 December 2026 |
| Second, after about 20 idle minutes | about 60 seconds | 22 December 2026 |

Both were measured on the old version of the page. Both are far longer than 5 seconds. So the first visitor after a quiet time had to expect the fault.

## Why no test found it

The tests on a computer and in CI started their own server and waited until it was ready. So the page always met a server that was awake. No test had a server that needs a minute, and nothing compared the 5 seconds with the time of the real host.

## The repair

- **A state of its own.** The page says that the server is waking up. Before, waiting and failing looked the same.
- **Checks with a limit.** The page asks again after 1, 2, 4 and then every 8 seconds, for at most 240 seconds. After that it says that the server is not responding and stops. The first repair stopped after 120 seconds. The first wake-up in the table had been longer, so the limit was doubled one day later.
- **A report waits and is sent once.** A report that is submitted too early stays in the page and goes out when the server is ready. It is never sent a second time by the page itself, because the first one may have arrived.

New tests of the website use a server that needs 185 seconds, one that never wakes, and a visitor who sends the same report again and again.

## The check on the real website

On 26 December 2026 the server had been asleep for about 11 hours. It was ready after 35.4 seconds, and the answer was there after 36.0 seconds. The page sent one report, and nobody had to click again. **This is one measurement.** It shows that the way works, and not how long a wake-up usually takes.

## What stays

- The free server still sleeps, and the first visitor still waits. A paid plan would end that.
- A server that needs more than 240 seconds needs a click, or a new report.
- The rest of the website, with the list of changes, the examples and the results, comes as fixed files. It works while the server sleeps.

## What we take from it

A limit in the code is a statement about the real host. It has to be compared with a measured time, and a test needs a server that is slow and not only one that works.
