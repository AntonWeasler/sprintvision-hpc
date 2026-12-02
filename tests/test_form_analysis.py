import unittest

from form_analysis import add_manual_contact_events, analyze_figure4_contacts


def make_pose(stance_ankle_y=640):
    points = [[0.0, 0.0, 0.0] for _ in range(17)]
    points[5] = [430, 180, 0.98]   # left shoulder
    points[6] = [530, 180, 0.98]   # right shoulder
    points[11] = [480, 300, 0.98] # left hip
    points[12] = [500, 300, 0.98] # right hip
    points[13] = [470, 420, 0.98] # left knee
    points[15] = [475, stance_ankle_y, 0.98]  # left stance ankle
    points[14] = [560, 240, 0.98] # right swing knee
    points[16] = [500, 180, 0.98] # right ankle folded behind knee
    return points


class Figure4AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.pose_frames = [
            {"frame_index": i, "keypoints": make_pose(640 + (i % 2))}
            for i in range(20)
        ]

    def test_auto_contact_and_opposite_swing_leg_scoring(self):
        events = analyze_figure4_contacts(
            pose_frames=self.pose_frames,
            fps=30,
            image_width=1280,
            image_height=720,
            ground_line_pct=90,
            contact_band_pct=10,
            run_direction="Left to right",
            knee_flexion_min=50,
            knee_flexion_max=135,
        )
        self.assertTrue(events)
        self.assertEqual(events[0]["stance_side"], "left")
        self.assertEqual(events[0]["swing_side"], "right")
        self.assertEqual(events[0]["cue_checks_passed"], 3)

    def test_manual_touchdown_times(self):
        events = add_manual_contact_events(
            pose_frames=self.pose_frames,
            manual_times=[0.20, 0.45],
            stance_side="left",
            fps=30,
            image_height=720,
            run_direction="Left to right",
            knee_flexion_min=50,
            knee_flexion_max=135,
        )
        self.assertEqual(len(events), 2)
        self.assertIsNone(events[0]["contact_proxy_score"])
        self.assertIn("manual", events[0]["contact_note"])


if __name__ == "__main__":
    unittest.main()
