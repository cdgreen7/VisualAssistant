"""Phase 4: track ids follow one object; a different object gets a new id."""
import unittest

import numpy as np

from vision.tracker import MIN_IOU, Tracker, iou


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def det(box, name="bottle", conf=0.8):
    return {"class_id": 39, "class_name": name, "confidence": conf, "box": box}


def frame_with(*regions, size=(600, 1000)):
    """Frame with textured coloured regions [(box, bgr)], so colour histograms are realistic."""
    rng = np.random.default_rng(3)
    frame = np.clip(30 + rng.integers(-10, 10, (*size, 3)), 0, 255).astype(np.uint8)
    for (x1, y1, x2, y2), bgr in regions:
        noise = rng.integers(-30, 30, (y2 - y1, x2 - x1, 3))
        frame[y1:y2, x1:x2] = np.clip(np.array(bgr) + noise, 0, 255)
    return frame


RED, BLUE = (40, 40, 200), (200, 80, 30)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.tracker = Tracker(clock=self.clock)

    def step(self, detections, frame=None, dt=1 / 30):
        self.clock.now += dt
        return [d["track_id"] for d in self.tracker.update(detections, frame)]

    def test_the_same_object_keeps_its_id(self):
        box = (100, 100, 300, 500)
        frame = frame_with((box, RED))
        ids = {self.step([det(box)], frame)[0] for _ in range(10)}
        self.assertEqual(ids, {1})

    def test_two_objects_get_two_ids_in_detection_order(self):
        a, b = (100, 100, 300, 500), (600, 100, 800, 500)
        frame = frame_with((a, RED), (b, BLUE))
        self.assertEqual(self.step([det(a), det(b)], frame), [1, 2])
        self.assertEqual(self.step([det(b), det(a)], frame), [2, 1])

    def test_class_must_match(self):
        box = (100, 100, 300, 500)
        self.step([det(box)])
        self.assertEqual(self.step([det(box, name="cup")]), [2])

    def test_a_different_object_put_down_in_the_same_place_gets_a_new_id(self):
        box = (100, 100, 300, 500)
        self.step([det(box)], frame_with((box, RED)))
        self.assertEqual(self.step([det(box)], frame_with((box, BLUE))), [2])

    def test_gradual_colour_change_keeps_the_id(self):
        box = (100, 100, 300, 500)
        ids = set()
        for i in range(10):                       # a bottle slowly turned: colours drift a little each frame
            ids |= set(self.step([det(box)], frame_with((box, (40 + 4 * i, 40, 200 - 4 * i)))))
        self.assertEqual(ids, {1})

    def test_a_moving_object_keeps_its_id_through_the_velocity_prediction(self):
        x, ids = 100, []
        last = None
        for step in (0, 60, 100, 140, 160):        # speeding up
            x += step
            box = (x, 100, x + 200, 500)
            if last is not None:
                raw = iou(last, box)
            ids += self.step([det(box)], dt=0.1)
            last = box
        self.assertLess(raw, MIN_IOU)              # the last jump alone would not overlap enough
        self.assertEqual(set(ids), {1})

    def test_a_brief_gap_keeps_the_id_and_a_long_one_does_not(self):
        box = (100, 100, 300, 500)
        self.step([det(box)])
        self.step([], dt=0.5)
        self.assertEqual(self.step([det(box)], dt=0.4), [1])     # 0.9 s unseen (MAX_MISSING_S = 1.0)
        for _ in range(11):
            self.step([], dt=0.1)                                # out of view for 11 frames
        self.assertEqual(self.step([det(box)], dt=0.1), [2])     # 1.2 s unseen
        self.assertEqual(self.tracker.ended, 1)

    def test_a_paused_loop_does_not_end_the_track(self):
        # reported 2026-12-08: a hands-free read stops the video for seconds; every read
        # ended the track, so the same phone was read again and again as a new object
        box = (100, 100, 300, 500)
        frame = frame_with((box, RED))
        self.step([det(box, "cell phone")], frame)
        self.assertEqual(self.step([det(box, "cell phone")], frame, dt=3.5), [1])
        self.assertEqual(self.step([det(box, "cell phone")], frame), [1])
        self.assertEqual(self.tracker.ended, 0)

    def test_a_different_object_after_a_pause_gets_a_new_id(self):
        box = (100, 100, 300, 500)
        self.step([det(box)], frame_with((box, RED)))
        self.assertEqual(self.step([det(box)], frame_with((box, BLUE)), dt=3.5), [2])

    def test_a_pause_counts_as_one_missed_frame_at_most(self):
        box = (100, 100, 300, 500)
        self.step([det(box)])
        self.step([], dt=3.5)                                    # paused, and gone afterwards
        self.step([], dt=0.1)
        self.assertEqual(self.step([det(box)], dt=0.1), [1])     # 2 missed frames: not ended yet
        self.step([], dt=3.5)
        for _ in range(2):
            self.step([], dt=0.1)
        self.assertEqual(self.step([det(box)], dt=0.1), [2])     # 3 missed frames and > 1 s: ended

    def test_turning_a_white_bottle_to_its_coloured_front_keeps_the_id(self):
        # reported 2026-12-07: every frame of a turn became a new track
        box = (100, 100, 300, 500)
        white, front = np.array((235, 235, 235)), np.array((40, 60, 200))
        ids = set()
        for t in np.linspace(0, 1, 5):                           # a turn over 4 frames
            ids |= set(self.step([det(box)], frame_with((box, tuple(white * (1 - t) + front * t)))))
        self.assertEqual(ids, {1})

    def test_a_colour_jump_after_a_gap_is_a_new_object(self):
        box = (100, 100, 300, 500)
        white, front = (235, 235, 235), (40, 60, 200)
        mid = tuple((np.array(white) * 0.8 + np.array(front) * 0.2).astype(int))     # distance ~0.73
        self.step([det(box)], frame_with((box, white)))
        self.assertEqual(self.step([det(box)], frame_with((box, mid))), [1])    # seen last frame: a turn
        self.step([], dt=0.1)
        self.assertEqual(self.step([det(box)], frame_with((box, white))), [2])  # after a gap: strict

    def test_one_detection_per_track(self):
        box = (100, 100, 300, 500)
        self.step([det(box)])
        self.assertEqual(self.step([det(box), det((110, 100, 310, 500))]), [1, 2])

    def test_inputs_are_not_modified_and_boxes_off_the_frame_are_fine(self):
        detections = [det((900, 500, 1200, 800)), det((-50, -50, -10, -10))]
        out = self.tracker.update(detections, frame_with())
        self.assertNotIn("track_id", detections[0])
        self.assertEqual([d["track_id"] for d in out], [1, 2])
        self.assertEqual(out[0]["box"], detections[0]["box"])

    def test_without_a_frame_only_boxes_are_compared(self):
        box = (100, 100, 300, 500)
        self.assertEqual([self.step([det(box)])[0] for _ in range(3)], [1, 1, 1])


class StalledFrameTests(unittest.TestCase):
    def test_a_long_frame_after_fast_motion_does_not_lose_the_track(self):
        clock = Clock()
        tracker = Tracker(clock=clock)
        x = 100
        for _ in range(4):                       # fast frames: 30 px in 5 ms (a huge velocity)
            clock.now += 0.005
            tracker.update([det((x, 100, x + 200, 500))])
            x += 30
        clock.now += 0.4                         # one stalled frame (e.g. a foreground OCR read)
        [out] = tracker.update([det((x, 100, x + 200, 500))])
        self.assertEqual(out["track_id"], 1)


if __name__ == "__main__":
    unittest.main()
