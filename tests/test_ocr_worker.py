"""OcrWorker: deterministic tests with a fake slow OCR job (threading.Event, no sleeps for ordering)."""
import threading
import unittest

from vision.ocr_worker import (Delivery, OcrWorker, Outcome, RequestToken, Submit, Target, iou,
                               same_target)

LEFT = Target((100, 100, 200, 400), frame_id=1)
LEFT_MOVED = Target((110, 105, 210, 405), frame_id=9)     # same bottle a few frames later
RIGHT = Target((600, 100, 700, 400), frame_id=5)
WAIT = 5.0


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class SlowOcr:
    """job(payload): records that it started, then blocks until released."""
    def __init__(self):
        self.started = []                 # payloads, in start order
        self.started_event = threading.Semaphore(0)
        self.release = {}                 # payload -> Event
        self.lock = threading.Lock()

    def gate(self, payload):
        with self.lock:
            return self.release.setdefault(payload, threading.Event())

    def __call__(self, payload):
        with self.lock:
            self.started.append(payload)
        self.started_event.release()
        if not self.gate(payload).wait(WAIT):
            raise TimeoutError("test never released " + repr(payload))
        if payload == "boom":
            raise RuntimeError("OCR crashed")
        return f"result:{payload}"

    def wait_started(self, test):
        test.assertTrue(self.started_event.acquire(timeout=WAIT), "job never started")

    def finish(self, payload):
        self.gate(payload).set()


def wait_for(worker, test, count=1):
    """poll() until count notices arrived (the worker thread finishing is asynchronous)."""
    got, done = [], threading.Event()
    for _ in range(500):
        got += worker.poll()
        if len(got) >= count:
            return got
        done.wait(0.01)
    test.fail(f"expected {count} deliveries, got {got}")


class OcrWorkerTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.ocr = Clock(), SlowOcr()
        self.worker = OcrWorker(self.ocr, clock=self.clock)

    def tearDown(self):
        for payload in list(self.ocr.release) + ["a", "b", "c", "boom"]:
            self.ocr.finish(payload)
        self.assertTrue(self.worker.close())

    def test_result_for_the_current_target_is_delivered_with_timings(self):
        status, token = self.worker.submit(LEFT, "a")
        self.assertEqual(status, Submit.ACCEPTED)
        self.ocr.wait_started(self)
        self.assertTrue(self.worker.pending())
        self.clock.t += 2.0
        self.worker.observe(LEFT_MOVED)                    # same bottle, moved slightly
        self.ocr.finish("a")
        [delivery] = wait_for(self.worker, self)
        self.assertEqual((delivery.outcome, delivery.result, delivery.token), (Outcome.DELIVERED, "result:a", token))
        self.assertEqual(delivery.queue_wait_s, 0.0)
        self.assertEqual(delivery.run_s, 2.0)
        self.assertFalse(self.worker.pending())

    def test_stale_result_after_user_switches_bottles_is_dropped(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)                        # left bottle is being read
        status, token_right = self.worker.submit(RIGHT, "b")   # user turns to the right bottle, presses i
        self.assertEqual(status, Submit.ACCEPTED)
        self.ocr.finish("a")                               # the left result arrives late
        [stale] = wait_for(self.worker, self)
        self.assertEqual(stale.outcome, Outcome.SUPERSEDED)
        self.assertEqual(stale.result, "result:a")         # computed, but not delivered
        self.ocr.wait_started(self)
        self.ocr.finish("b")
        [fresh] = wait_for(self.worker, self)
        self.assertEqual((fresh.outcome, fresh.result, fresh.token), (Outcome.DELIVERED, "result:b", token_right))

    def test_result_is_dropped_when_the_camera_now_points_at_another_bottle(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.worker.observe(RIGHT)                         # no new press, but the selected target moved
        self.ocr.finish("a")
        [delivery] = wait_for(self.worker, self)
        self.assertEqual(delivery.outcome, Outcome.TARGET_CHANGED)

    def test_result_is_dropped_when_the_target_left_the_view(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.clock.t += 3.0                                # nothing observed for longer than the grace
        self.ocr.finish("a")
        [delivery] = wait_for(self.worker, self)
        self.assertEqual(delivery.outcome, Outcome.TARGET_HIDDEN)

    def test_brief_detection_flicker_is_tolerated(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.clock.t += 0.5                                # < hidden_grace_s without a detection
        self.ocr.finish("a")
        self.assertEqual(wait_for(self.worker, self)[0].outcome, Outcome.DELIVERED)

    def test_too_old_result_expires(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.clock.t += 60
        self.worker.observe(LEFT)
        self.ocr.finish("a")
        self.assertEqual(wait_for(self.worker, self)[0].outcome, Outcome.EXPIRED)

    def test_duplicate_press_while_pending_is_ignored(self):
        _, token = self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        for _ in range(5):                                 # user hammers "i" on the same bottle
            status, same = self.worker.submit(LEFT_MOVED, "a-again")
            self.assertEqual((status, same), (Submit.DUPLICATE, token))
        self.ocr.finish("a")
        self.assertEqual([d.outcome for d in wait_for(self.worker, self)], [Outcome.DELIVERED])
        self.assertEqual(self.ocr.started, ["a"])          # OCR ran once

    def test_duplicate_of_the_waiting_request_is_ignored_too(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.assertEqual(self.worker.submit(RIGHT, "b")[0], Submit.ACCEPTED)
        self.assertEqual(self.worker.submit(RIGHT, "b2")[0], Submit.DUPLICATE)

    def test_queue_never_grows_latest_wins(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)                        # worker busy
        targets = [Target((x, 0, x + 50, 100), frame_id=x) for x in range(1000, 3000, 100)]  # 20 distinct
        for i, target in enumerate(targets):
            self.assertEqual(self.worker.submit(target, f"t{i}")[0], Submit.ACCEPTED)
            self.assertEqual(self.worker.backlog(), 1)
        self.assertEqual(self.worker.max_backlog, 1)
        superseded = self.worker.poll()
        self.assertTrue(all(d.outcome == Outcome.SUPERSEDED for d in superseded))
        self.ocr.finish("a")
        self.ocr.wait_started(self)                        # the next job: only the latest one
        self.assertEqual(self.ocr.started, ["a", "t19"])
        self.ocr.finish("t19")
        outcomes = [d.outcome for d in wait_for(self.worker, self, 2)]
        self.assertEqual(outcomes, [Outcome.SUPERSEDED, Outcome.DELIVERED])   # "a" stale, t19 delivered

    def test_failure_is_reported_and_worker_keeps_going(self):
        self.worker.submit(LEFT, "boom")
        self.ocr.wait_started(self)
        self.ocr.finish("boom")
        [failed] = wait_for(self.worker, self)
        self.assertEqual(failed.outcome, Outcome.FAILED)
        self.assertIsInstance(failed.error, RuntimeError)
        self.worker.submit(RIGHT, "b")
        self.ocr.wait_started(self)
        self.ocr.finish("b")
        self.assertEqual(wait_for(self.worker, self)[0].outcome, Outcome.DELIVERED)

    def test_shutdown_joins_even_while_a_job_runs(self):
        self.worker.submit(LEFT, "a")
        self.ocr.wait_started(self)
        self.worker.submit(RIGHT, "b")                     # waiting; must never start
        closer = threading.Thread(target=lambda: setattr(self, "closed", self.worker.close(timeout=WAIT)))
        closer.start()
        for _ in range(500):                               # close() has begun before the read ends
            if self.worker.closing:
                break
            threading.Event().wait(0.01)
        self.ocr.finish("a")                               # the running read ends; nothing else starts
        closer.join(WAIT)
        self.assertTrue(self.closed)
        self.assertFalse(self.worker.alive)
        self.assertEqual(self.ocr.started, ["a"])
        self.assertEqual(self.worker.submit(LEFT, "c")[0], Submit.CLOSED)

    def test_idle_shutdown_joins_immediately(self):
        worker = OcrWorker(self.ocr)
        self.assertTrue(worker.close(timeout=1.0))
        self.assertFalse(worker.alive)


class WarmUpAndCacheTests(unittest.TestCase):
    def test_warm_up_runs_once_before_the_first_job(self):
        order, done = [], threading.Event()
        worker = OcrWorker(lambda p: order.append(p) or done.set(), warm_up=lambda: order.append("warm"))
        worker.submit(LEFT, "a")
        self.assertTrue(done.wait(WAIT))
        self.assertTrue(worker.close())
        self.assertEqual(order, ["warm", "a"])
        self.assertIsNotNone(worker.warm_up_s)

    def test_base_exception_from_job_is_failed_not_stuck(self):
        # QA 2026-12-05: a BaseException used to kill the thread with "Reading..." stuck on
        calls = []

        def job(payload):
            calls.append(payload)
            if payload == "exit":
                raise SystemExit("job called sys.exit")
            return "ok:" + payload

        worker = OcrWorker(job, clock=Clock())
        try:
            worker.submit(LEFT, "exit")
            [failed] = wait_for(worker, self)
            self.assertEqual(failed.outcome, Outcome.FAILED)
            self.assertIsInstance(failed.error, SystemExit)
            self.assertFalse(worker.pending())
            self.assertTrue(worker.alive)
            worker.submit(RIGHT, "b")
            [ok] = wait_for(worker, self)
            self.assertEqual((ok.outcome, ok.result), (Outcome.DELIVERED, "ok:b"))
        finally:
            self.assertTrue(worker.close())

    def test_warm_up_failure_does_not_stop_the_worker(self):
        def bad():
            raise RuntimeError("no model")
        done = threading.Event()
        worker = OcrWorker(lambda p: done.set(), warm_up=bad)
        worker.submit(LEFT, "a")
        self.assertTrue(done.wait(WAIT))
        self.assertTrue(worker.close())
        self.assertIsInstance(worker.warm_up_error, RuntimeError)

    def test_cache_reuses_a_tracked_targets_result_within_cache_s(self):
        clock, calls, done = Clock(), [], threading.Semaphore(0)
        worker = OcrWorker(lambda p: (calls.append(p), done.release())[0] or "R", clock=clock, cache_s=10)
        tracked = Target((0, 0, 10, 10), track_id=7)
        worker.submit(tracked, "a")
        self.assertTrue(done.acquire(timeout=WAIT))
        [first] = wait_for(worker, self)
        self.assertTrue(first.delivered)
        clock.t += 5
        self.assertEqual(worker.submit(tracked, "b")[0], Submit.CACHED)
        [cached] = worker.poll()
        self.assertTrue(cached.delivered and cached.cached)
        clock.t += 20                                      # cache expired: read again
        self.assertEqual(worker.submit(tracked, "c")[0], Submit.ACCEPTED)
        self.assertTrue(done.acquire(timeout=WAIT))
        self.assertEqual(calls, ["a", "c"])
        self.assertTrue(worker.close())

    def test_box_only_targets_are_never_cached(self):
        done = threading.Semaphore(0)
        worker = OcrWorker(lambda p: done.release() or "R", cache_s=100)
        worker.submit(LEFT, "a")
        self.assertTrue(done.acquire(timeout=WAIT))
        wait_for(worker, self)
        self.assertEqual(worker.submit(LEFT, "b")[0], Submit.ACCEPTED)   # a swapped bottle could sit here
        self.assertTrue(done.acquire(timeout=WAIT))
        self.assertTrue(worker.close())


class IdentityTests(unittest.TestCase):
    def test_iou_and_same_target(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertTrue(same_target(LEFT, LEFT_MOVED))
        self.assertFalse(same_target(LEFT, RIGHT))
        self.assertFalse(same_target(LEFT, None))
        # track ids win over geometry when both exist
        self.assertTrue(same_target(Target((0, 0, 1, 1), track_id=3), Target((500, 500, 600, 600), track_id=3)))
        self.assertFalse(same_target(Target((0, 0, 9, 9), track_id=3), Target((0, 0, 9, 9), track_id=4)))

    def test_token_identity_uses_track_id_else_box_and_frame(self):
        token = RequestToken(4, Target((1, 2, 3, 4), frame_id=12), 99.0)
        self.assertEqual(token.identity, (4, ("box", (1, 2, 3, 4), 12), 99.0))
        tracked = RequestToken(5, Target.from_detection({"box": (1, 2, 3, 4), "track_id": 8}, 3), 1.0)
        self.assertEqual(tracked.identity, (5, ("track", 8), 1.0))

    def test_delivery_timings_are_none_until_started(self):
        delivery = Delivery(Outcome.SUPERSEDED, RequestToken(1, LEFT, 0.0))
        self.assertIsNone(delivery.queue_wait_s)
        self.assertIsNone(delivery.run_s)


if __name__ == "__main__":
    unittest.main()
