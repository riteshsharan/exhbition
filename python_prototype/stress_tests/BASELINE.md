# Baseline

Run from the repository root unless noted otherwise. The Python prototype is in
`python_prototype/`; the environment reported Python 3.12.

| Command | Result |
|---|---|
| `python -m pytest -q` | Could not start: `/usr/local/python/current/bin/python: No module named pytest` (exit 1). |
| `cd python_prototype && python -m unittest discover -v` | `Ran 6 tests`; `FAILED (errors=6)`, 0 passed and 0 assertion failures. All six test modules failed during import. |
| `cd python_prototype && python penalty_booth.py --selftest` | Could not start: `SyntaxError: invalid decimal literal` at `penalty_booth.py`, line 2166, on `>>>>>>> 0f486c76651b426fd2f4d07e2b339f8f488a3119` (exit 1). No built-in self-tests ran. |

The six unittest import errors were:

- `test_ball_tracker`, `test_booth_robustness`, and `test_goal_detection`: `ModuleNotFoundError: No module named 'cv2'`.
- `test_miss_penalty`, `test_pipeline`, and `test_session_state`: `ModuleNotFoundError: No module named 'numpy'`.

The known pre-existing
`test_ball_tracker.py::TestClickedBallTracker::test_white_ball_tracked_through_distractors`
failure could not be reproduced: the test module cannot import without OpenCV. No
application files or dependencies were changed, and no model was downloaded.
