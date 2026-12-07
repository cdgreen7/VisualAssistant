"""CropHistory (vision/best_frame.py): sharpest recent crop, restarted on target change."""
import unittest

import cv2
import numpy as np

from vision.best_frame import CropHistory, appearance_distance, hs_histogram


def sharp():
    image = np.zeros((80, 80, 3), np.uint8)
    image[::4] = 255
    return image


def blurred():
    return cv2.GaussianBlur(sharp(), (15, 15), 5)


def coloured(bgr, sharp_text=True):
    image = np.zeros((80, 80, 3), np.uint8)
    image[:] = bgr
    if sharp_text:
        image[::4] = (255, 255, 255)
    return image if sharp_text else cv2.GaussianBlur(image, (15, 15), 5)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


A = {"box": (10, 10, 90, 90)}
A_MOVED = {"box": (12, 11, 92, 91)}
B = {"box": (300, 10, 380, 90)}


class CropHistoryTests(unittest.TestCase):
    def test_sharpest_of_window_is_chosen(self):
        h = CropHistory(window=3)
        h.add(A, blurred())
        h.add(A_MOVED, sharp())
        h.add(A, blurred())
        self.assertTrue(np.array_equal(h.best(), sharp()))
        h.add(A, blurred())
        h.add(A, blurred())
        h.add(A, blurred())          # the sharp crop has left the window
        self.assertEqual(len(h), 3)
        self.assertFalse(np.array_equal(h.best(), sharp()))

    def test_target_change_restarts_history(self):
        h = CropHistory()
        h.add(A, sharp())
        h.add(B, blurred())          # another bottle: the sharp crop of A is never used
        self.assertEqual(len(h), 1)
        self.assertTrue(np.array_equal(h.best(), blurred()))

    def test_track_id_decides_when_present(self):
        h = CropHistory()
        h.add(dict(A, track_id=1), sharp())
        h.add(dict(A, track_id=2), blurred())   # same place, different track
        self.assertEqual(len(h), 1)
        h.add(dict(B, track_id=2), sharp())     # moved far, same track
        self.assertEqual(len(h), 2)

    def test_same_position_replacement_with_same_track_id_restarts(self):
        # a different bottle put down in the same place keeps the box and the track id
        h = CropHistory()
        h.add(dict(A, track_id=1), coloured((200, 60, 20)))                   # sharp, blue bottle
        h.add(dict(A, track_id=1), coloured((20, 60, 200), sharp_text=False))  # blurred, red bottle
        self.assertEqual(len(h), 1)
        self.assertEqual(h.resets, {"appearance changed": 1})
        self.assertFalse(np.array_equal(h.best(), coloured((200, 60, 20))))   # never the old bottle

    def test_old_crops_are_not_used(self):
        clock = Clock()
        h = CropHistory(clock=clock, max_age_s=1.0)
        h.add(A, sharp())
        clock.t = 0.5
        h.add(A, blurred())
        self.assertTrue(np.array_equal(h.best(), sharp()))
        clock.t = 1.2                                    # the sharp crop is now 1.2 s old
        self.assertTrue(np.array_equal(h.best(), blurred()))
        clock.t = 5.0
        self.assertIsNone(h.best())                     # main.py then reads the current frame

    def test_missing_target_restarts(self):
        h = CropHistory()
        h.add(A, sharp())
        h.add(None, None)
        self.assertIsNone(h.best())
        self.assertEqual(len(h), 0)


class ColourCheckTests(unittest.TestCase):
    def test_distance_is_zero_for_the_same_crop_and_large_for_another_colour(self):
        blue, red = coloured((200, 60, 20)), coloured((20, 60, 200))
        self.assertAlmostEqual(appearance_distance(hs_histogram(blue), hs_histogram(blue)), 0.0, places=6)
        self.assertGreater(appearance_distance(hs_histogram(blue), hs_histogram(red)), 0.5)


if __name__ == "__main__":
    unittest.main()
