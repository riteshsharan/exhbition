# Stress-test report

The stress probes are in `test_entrypoint_and_csv.py` and
`test_synthetic_stress.py`. They use fixed seeds and print inputs/results on
assertion failures. The tests were not runnable in this environment: `pytest`,
NumPy, and OpenCV are absent. The legacy entrypoint failure below was observed
directly through the requested self-test command; other runtime verdicts are
therefore reported as **NOT TESTABLE**, not inferred as passes.

## Summary

| Test name | Category | Expected | Actual | Status |
|---|---|---|---|---|
| Existing `python -m pytest -q` suite | Baseline | Existing tests run | Pytest module missing; no tests collected | NOT TESTABLE |
| Existing unittest discovery | Baseline | Existing tests run | 0 passed, 6 import errors (`cv2`/`numpy` missing) | NOT TESTABLE |
| `penalty_booth.py --selftest` / entrypoint compilation | Baseline / robustness | Self-test completes | SyntaxError at line 2166 on a merge-conflict marker | FAIL |
| Known white-ball distractor test | Baseline | Existing known failure recorded | Import blocked by missing `cv2`; known failure not independently reproduced | NOT TESTABLE |
| Rest hold, jitter 0 px/frame | Arming and rest | Arms within 1.0 s; no spontaneous start | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| Rest hold, jitter 1.5 px/frame | Arming and rest | Arms within 1.0 s; no spontaneous start | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| Rest hold, jitter 3 px/frame | Arming and rest | Arms within 1.0 s; no spontaneous start | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| 5 px bump during rest | Arming and rest | No kick start | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| Ball appears at a new position | Arming and rest | No auto-start | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| Slow kick, about 10 km/h over 0.6 s | Arming and rest | Trigger and return GOAL | Not run (pytest/OpenCV/NumPy missing) | NOT TESTABLE |
| Centre ground-level / mid-height / airborne trajectories | Goal verdicts | GOAL for all 3 | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Trajectory outside left / right post | Goal verdicts | NO_GOAL (modern API equivalent of WIDE/MISS) | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Above crossbar with 2.44 m height input | Goal verdicts | NO_GOAL / `over_crossbar` | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Ball travels back toward kicker across line | Goal verdicts | No GOAL | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Fast one-frame jump across opening | Goal verdicts | GOAL or explicit UNCERTAIN, never a false score | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Ball lost for five frames near goal | Goal verdicts | Report result; unclear path should be UNCERTAIN per detector comments | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Random drops at 5%, 20%, 40% | Robustness | No crash; wide shot yields NO_GOAL or UNCERTAIN/fault | Not run (pytest/NumPy missing) | NOT TESTABLE |
| Arrival timestamp jitter 0 / 30 / 60 / 120 ms | Robustness | Finite positive speed; record mean and worst error | Not run (pytest/NumPy missing) | NOT TESTABLE |
| 10,000 frames of noise without a ball | Robustness | Heap growth under 50 MB and completion under 120 s | Not run (pytest/NumPy/OpenCV missing) | NOT TESTABLE |
| Read failure during camera capture | Robustness | Controlled handling, no uncaught reader-thread exception | Not run (pytest/NumPy/OpenCV missing) | NOT TESTABLE |
| Missing / empty / corrupted calibration | Robustness | Fail safely and provide a diagnostic | Runtime not run; loader API returns `None` with no diagnostic value | FAIL (source/API inspection) |
| Simulated-kick CSV schema and finite values | Outputs | Four columns, no NaN, written only in temporary directory | Not run; entrypoint cannot be imported | NOT TESTABLE |

## Failures and visitor impact

1. **Entrypoint does not parse.** Input: `python penalty_booth.py --selftest` from
   `python_prototype` (no special frame or camera parameters). Observed:
   `SyntaxError: invalid decimal literal`, `penalty_booth.py:2166`, at a
   `>>>>>>>` merge-conflict marker; another conflict marker is present in
   `KickStateMachine.recover_from_error`. The CLI module cannot start, so the
   visitor flow cannot produce any score. Responsible location: module-level
   Python syntax in `penalty_booth.py`, not a callable function. The most
   feasible next step is to resolve the existing conflict before attempting
   score validation.
2. **Invalid calibration has no user-facing diagnostic.** Inputs: missing,
   empty, or malformed JSON path. The source contract of
   `session_state.load_session_calibration` returns `None` for a missing file,
   invalid JSON, or invalid top-level data; it does not return a message. The
   behavior was not runtime-tested because NumPy is unavailable. A missing
   calibration could leave operators unaware that metric scale or goal
   calibration was not loaded, risking an omitted or misinterpreted result.
   The feasible follow-up is to expose the loader's invalid/missing state to
   the operator as a diagnostic.

The baseline import errors are environment blockers, not application failures:
OpenCV and NumPy are required by the existing tests but are not installed.
`pytest` is also absent and is not listed in `requirements.txt`; no dependency
was added or installed. No CSV was written.

## Not tested

All synthetic execution probes requiring `pytest`, NumPy, or OpenCV remain
untested here. In particular, there are no measured arming times, goal verdicts,
timestamp speed errors, memory measurements, camera-disconnect behavior, or
CSV-row observations. The built-in self-test itself could not execute because
the entrypoint fails to parse. The current code has an optional physical goal
height input, so above-crossbar testing is testable in principle; it was blocked
by the missing test/runtime dependencies.

## Assumptions

- Tests target `python_prototype/`, use 30 FPS, and use the existing
  1280x720 goal-calibration geometry; smaller frame sizes are used for auto
  trigger and 10,000-frame throughput probes.
- The legacy `REST_HOLD_SEC` is 1.0 s. Auto-trigger tests override the newer
  `auto_ball_rest_sec` to the same 1.0 s rather than changing project config.
- Synthetic jitter is Gaussian with fixed NumPy seed `20261216`; frame-drop
  cases use fixed Python seed `20261216`.
- The slow-kick probe accepts 7–13 km/h as “about 10 km/h”; goal height is
  2.44 m where used for the over-crossbar case.
- For the memory/responsiveness probe, “bounded” means less than 50 MB Python
  heap growth over 10,000 frames and less than 120 seconds elapsed.
- The modern detector reports `NO_GOAL`/`UNCERTAIN`, rather than the legacy
  visitor-facing `WIDE`/`MISS` labels; the summary maps a wide shot to NO_GOAL.
- The intended CSV schema is the four columns already declared by
  `ResultPanel.save_outputs` in `penalty_booth.py`.

## Visitor risk ranking

1. **Booth unavailable:** the checked-in `penalty_booth.py` syntax error prevents
   the requested CLI and self-test from starting.
2. **Silent calibration loss:** invalid calibration loads yield `None` without
   a diagnostic; an operator may miss an uncalibrated or miscalibrated result.
3. **Sparse goal evidence:** one-frame crossings and ball loss near the goal can
   produce uncertain or incorrect verdicts; these scenarios were not measured.
4. **Dropped frames:** the configured validity gate allows up to a 25% dropped
   ratio before faulting; whether the remaining frames preserve the correct
   verdict was not measured.
5. **Camera failure during a kick:** capture recovery and visitor-facing fault
   behavior were not measured because OpenCV is unavailable.

The most feasible conclusion from the available data is to clear the existing
entrypoint blocker first, then run this deterministic suite in the target
dependency environment before ranking runtime-only risks with measured results.
