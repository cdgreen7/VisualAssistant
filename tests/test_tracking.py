"""Phase 4 object tracking: association, target lock, edge cases and the study.
Synthetic boxes only; these tests show algorithm behaviour, not real-world accuracy."""
import copy
import unittest

from research import tracking_study as study
from vision import tracking as tr
from vision.identification import select_best_detection

SIZE = (1920, 1080)


def bottle(confidence, x, y=280, width=220, height=520, class_name="bottle"):
    return {"class_id": 39, "class_name": class_name, "confidence": confidence, "box": (x, y, x + width, y + height)}


def best(detections, frame_size):
    return select_best_detection(detections)


def ids(tracks):
    return [t.track_id for t in tracks]


class IouTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(tr.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(tr.box_iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)
        self.assertAlmostEqual(tr.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_same_as_the_evaluator(self):
        from vision.products.evaluate import iou
        for a, b in [((0, 0, 7, 9), (3, 2, 20, 11)), ((1, 1, 4, 4), (8, 8, 9, 9))]:
            self.assertAlmostEqual(tr.box_iou(a, b), iou(a, b))


class TrackerTests(unittest.TestCase):
    def test_a_moving_object_keeps_its_id(self):
        tracker = tr.IoUTracker()
        for step in range(30):
            tracks = tracker.update([bottle(0.8, 100 + 30 * step)], SIZE)
            self.assertEqual(ids(tracks), [1])
        self.assertEqual(tracks[0].hits, 30)

    def test_ids_follow_boxes_not_detection_order(self):
        tracker = tr.IoUTracker()
        left, right = bottle(0.8, 100), bottle(0.7, 1200)
        tracker.update([left, right], SIZE)
        tracks = tracker.update([bottle(0.9, 1205), bottle(0.6, 105)], SIZE)
        self.assertEqual([(t.track_id, t.box[0]) for t in tracks], [(1, 105), (2, 1205)])

    def test_missed_frames_up_to_the_limit(self):
        for gap, expected in ((3, [1]), (4, [2])):
            tracker = tr.IoUTracker(max_missed=3)
            tracker.update([bottle(0.8, 100)], SIZE)
            for _ in range(gap):
                self.assertEqual(tracker.update([], SIZE), [])
            self.assertEqual(ids(tracker.update([bottle(0.8, 100)], SIZE)), expected)

    def test_low_overlap_starts_a_new_track(self):
        tracker = tr.IoUTracker()
        tracker.update([bottle(0.8, 100)], SIZE)
        self.assertEqual(ids(tracker.update([bottle(0.8, 260)], SIZE)), [2])      # IoU 0.16

    def test_two_equally_likely_detections_end_the_track(self):
        tracker = tr.IoUTracker()
        tracker.update([bottle(0.8, 500)], SIZE)
        tracks = tracker.update([bottle(0.8, 450), bottle(0.8, 550)], SIZE)
        self.assertEqual(ids(tracks), [2, 3])
        self.assertNotIn(1, tracker.tracks)                                        # not left to reattach later

    def test_two_tracks_competing_for_one_detection_both_end(self):
        tracker = tr.IoUTracker()
        tracker.update([bottle(0.8, 400), bottle(0.8, 600)], SIZE)
        self.assertEqual(ids(tracker.update([bottle(0.8, 500)], SIZE)), [3])
        self.assertEqual(list(tracker.tracks), [3])

    def test_a_clear_winner_is_not_ambiguous(self):
        tracker = tr.IoUTracker()
        tracker.update([bottle(0.8, 500), bottle(0.8, 640)], SIZE)
        self.assertEqual(ids(tracker.update([bottle(0.8, 505), bottle(0.8, 645)], SIZE)), [1, 2])

    def test_invalid_and_other_class_detections_are_not_tracked(self):
        tracker = tr.IoUTracker()
        bad = [bottle(0.9, 100, width=0), bottle(float("nan"), 300), bottle(0.9, 5000),
               bottle(0.9, 700, class_name="cup")]
        self.assertEqual(tracker.update(bad, SIZE), [])
        self.assertEqual(tracker.tracks, {})
        self.assertEqual(tracker.update(None, SIZE), [])

    def test_detections_are_never_changed(self):
        detections = [bottle(0.8, 1800), bottle(0.7, 100)]
        before = copy.deepcopy(detections)
        tracks = tr.IoUTracker().update(detections, SIZE)
        self.assertEqual(detections, before)
        self.assertIs(tracks[0].detection, detections[0])
        self.assertEqual(tracks[0].box, (1800, 280, 1920, 800))                   # the track's copy is clipped

    def test_frame_size_change_resets_without_reusing_ids(self):
        tracker = tr.IoUTracker()
        tracker.update([bottle(0.8, 100)], SIZE)
        self.assertEqual(ids(tracker.update([bottle(0.8, 100)], (1280, 720))), [2])

    def test_bad_settings_are_refused(self):
        for settings in ({"iou_threshold": 0}, {"iou_threshold": 1.5}, {"max_missed": -1}, {"max_missed": 1.5},
                         {"ambiguity_margin": -0.1}):
            with self.assertRaises(ValueError):
                tr.IoUTracker(**settings)
        with self.assertRaises(ValueError):
            tr.TargetFollower(best, switch_after=0)


class FollowerTests(unittest.TestCase):
    def follower(self, **settings):
        return tr.TargetFollower(best, tr.IoUTracker(max_missed=settings.pop("max_missed", 3)),
                                 switch_after=settings.pop("switch_after", 3))

    def test_acquires_the_selectors_choice(self):
        follower = self.follower()
        empty = follower.update([], SIZE)
        self.assertEqual((empty.status, empty.track_id, empty.detection, empty.change), ("none", None, None, None))
        chosen = bottle(0.9, 1200)
        followed = follower.update([bottle(0.7, 100), chosen], SIZE)
        self.assertEqual((followed.status, followed.change), ("tracking", "acquired"))
        self.assertIs(followed.detection, chosen)

    def test_switches_only_after_consecutive_preference(self):
        follower = self.follower()
        first = [bottle(0.9, 100), bottle(0.7, 1200)]
        other = [bottle(0.7, 100), bottle(0.9, 1200)]
        follower.update(first, SIZE)
        for frames in (other, other, first, other, other):                        # never 3 in a row
            self.assertEqual(follower.update(frames, SIZE).track_id, 1)
        switched = follower.update(other, SIZE)
        self.assertEqual((switched.track_id, switched.change), (2, "switched"))
        self.assertIs(switched.detection, other[1])

    def test_hidden_target_is_not_substituted(self):
        follower = self.follower()
        target, rest = bottle(0.9, 100), bottle(0.7, 1200)
        follower.update([target, rest], SIZE)
        hidden = follower.update([rest], SIZE)
        self.assertEqual((hidden.status, hidden.track_id, hidden.detection, hidden.preferred_id),
                         ("hidden", 1, None, 2))
        back = follower.update([target, rest], SIZE)
        self.assertEqual((back.status, back.track_id), ("tracking", 1))

    def test_a_lost_target_is_replaced(self):
        follower = self.follower(max_missed=1, switch_after=10)
        rest = bottle(0.7, 1200)
        follower.update([bottle(0.9, 100), rest], SIZE)
        self.assertEqual(follower.update([rest], SIZE).status, "hidden")
        followed = follower.update([rest], SIZE)
        self.assertEqual((followed.track_id, followed.change, followed.status), (2, "lost", "tracking"))

    def test_lost_with_nothing_else_in_view(self):
        follower = self.follower(max_missed=0)
        follower.update([bottle(0.9, 100)], SIZE)
        followed = follower.update([], SIZE)
        self.assertEqual((followed.status, followed.change), ("none", "lost"))

    def test_selector_may_choose_nothing(self):
        follower = tr.TargetFollower(lambda d, s: None)
        followed = follower.update([bottle(0.9, 100)], SIZE)
        self.assertEqual((followed.status, followed.detection, len(followed.visible)), ("none", None, 1))

    def test_describe(self):
        follower = self.follower()
        self.assertEqual(tr.describe(follower.update([], SIZE)), "tracking: no target")
        self.assertEqual(tr.describe(follower.update([bottle(0.9, 100)], SIZE)), "tracking: target is track #1")


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.rows = {r["sequence"]: r for r in study.synthetic_results()}

    def test_every_frame_is_counted_once(self):
        for row in self.rows.values():
            for key in ("per_frame", "tracked"):
                counts = row[key]
                self.assertEqual(counts["intended"] + counts["other"] + counts["nothing"], row["frames"])

    def test_tracking_removes_flicker(self):
        row = self.rows["confidence_flicker"]
        self.assertEqual((row["per_frame"]["target_changes"], row["per_frame"]["other"]), (39, 20))
        self.assertEqual((row["tracked"]["target_changes"], row["tracked"]["intended"]), (0, 40))

    def test_a_real_change_is_followed_late(self):
        row = self.rows["user_changes_object"]
        self.assertEqual((row["tracked"]["target_changes"], row["tracked"]["other"]), (1, tr.SWITCH_AFTER - 1))

    def test_known_failures_stay_visible(self):
        self.assertEqual(self.rows["swapped_in_place"]["mixed_tracks"], 1)       # no appearance model
        self.assertGreater(self.rows["fast_motion"]["tracks"], 1)               # no motion model

    def test_crossing_objects_can_still_swap_ids(self):
        row, = study.crossing_sweep(speeds=(20, 100), offsets=(0,))
        self.assertGreater(row["runs_with_a_mixed_track"], 0)                    # a documented limit, not a guarantee
        self.assertLessEqual(row["runs_with_a_mixed_track"], row["runs"])

    def test_follow_frames_counts_without_identities(self):
        frames = [[bottle(0.9, 100), bottle(0.7, 1200)], [bottle(0.7, 100), bottle(0.9, 1200)], []]
        result = study.follow_frames(frames, SIZE)
        self.assertEqual((result["frames"], result["frames_with_a_bottle"], result["per_frame_choice_jumps"],
                          result["tracks"], result["frames_target_hidden"]), (3, 2, 1, 2, 1))
        self.assertEqual(result["target_changes"], {"acquired": 1})


if __name__ == "__main__":
    unittest.main()
