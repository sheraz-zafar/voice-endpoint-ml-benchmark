# Voice endpoint decision lab

**A voice agent has to decide whether silence means “I'm done” or “give me a second.”** This small ML experiment asks when a learned decision rule is better than a silence timer, and how that answer changes under distribution shift.

```sh
python3 endpoint.py
python3 endpoint.py --interruption-cost 8
python3 -m unittest -v
```

Python 3.10+. No packages, networking, model download, account, or audio data.

## What runs

1. Generate independently seeded training and validation turns with overlapping silence durations. The feature vector contains silence duration, transcript stability, energy slope, and an unfinished-utterance cue.
2. Fit a regularized logistic regression from scratch, using only training-set normalization. On validation only, choose thresholds separately for the learned model and the tuned silence rule. A fixed 600 ms comparator and an always-hold option provide reference points.
3. Freeze the thresholds and evaluate on 400 examples from four distinct scenario families: hesitation, short answers, noisy holds, and noisy endings. Report overall and per-scenario confusion counts. Test data is never used to choose a threshold.

### Example, synthetic held-out data

An interruption is an endpoint declared during an unfinished turn. A false hold means not ending when the turn is ready. The default objective is `(4 × interruptions + false holds) / decisions`.

| Policy | Validation cost | Test interruptions | Test false holds | Test cost |
|---|---:|---:|---:|---:|
| Fixed 600 ms | 1.060 | 57.5% | 72.5% | 1.513 |
| Tuned silence (always hold) | 0.500 | 0.0% | 100.0% | 0.500 |
| Logistic, threshold 0.51 | 0.065 | 26.5% | 17.5% | 0.618 |

**Interpretation:** The learned rule easily beats the fixed silence timer, but loses to the validation-selected conservative rule on the shifted test at this cost ratio. The always-hold rule is a reference, not a shippable user experience. Noisy unfinished turns account for 33 of the classifier's 53 test interruptions. At a separately prespecified 8:1 cost, validation chooses threshold 0.81; test interruption rate falls to 5.5% while false holds rise to 43.5%. The penalties select an operating point; they do not alter the trained weights. Comparing the resulting policies at their respective cost ratios is not a like-for-like model ranking.

## Limits and what I'd test next

The inputs are simulated snapshots with known labels and deliberately label-correlated cues, not independently collected audio. There is no streaming state, voice activity detection, ASR, latency measurement, or production endpointing system here. Rates are conditional on the relevant true class; the report uses JSON `null` when a slice contains none of that class. The test families are hand-designed stress cases, not a population sample. The example metrics describe only this simulator and are not product claims.

Before deployment, evaluate on consented, speaker-disjoint conversations and report actual interruption count, time to response after speech ends, and performance by noise and turn type. A streaming policy also needs a bounded wait so it cannot stay in hold forever.

Source: `endpoint.py`. Regression tests: `test_endpoint.py`. The CI workflow runs the same entry points on Python 3.10 and 3.12.

## Audit a noisy-pause regression

Run `python3 endpoint.py` and find `results.logistic_model.test_by_scenario.noisy_hold` in the JSON. Read `fp` as an interruption of an unfinished turn. This synthetic slice yields 33 interruptions out of 100 noisy holds, versus 53 across all 200 unfinished turns. Look at this slice before interpreting the aggregate.

Run `python3 endpoint.py --interruption-cost 8` and compare `interrupt_rate` and `false_hold_rate` directly. The different cost weights select a different threshold; they do not retrain the model. Do not rank the two operating points by comparing cost values computed with different weights.

For a real rollout, set separate limits for interrupting noisy unfinished turns and for response latency after completed turns. Verify both on consented recordings from speakers excluded from training. This simulator does not measure real latency.


## Turn-taking incident triage: two different interruptions

The benchmark’s `interrupt_rate` measures **premature endpointing on the caller’s turn**. It does not measure **false barge-in during agent playback**. Keep these two failure modes separate when moving from the offline benchmark to streaming call evals.

| Synthetic trace (ms from start) | Expected verdict | What to inspect |
|---|---|---|
| 0 caller starts → 410 caller pauses → 720 agent starts playback → 950 caller resumes the same sentence | Premature caller endpoint | Inspect the endpoint decision and the unfinished utterance. |
| 0 agent starts playback → 450 non-speech noise → 470 playback stops → 900 playback resumes, no caller speech | False barge-in | Count the false stop even though playback recovered. |
| 0 agent starts playback → 450 caller intentionally cuts in → 470 playback stops | True barge-in | Stopping is desirable. Here the illustrative stop lag is 20 ms. |

These are handwritten examples, not captured calls or measured latency. For streaming triage, correlate audio playback, speech, and endpoint events using a monotonic clock and call/turn IDs. Label caller intent independently of the detector that made the decision.

Track premature endpoints per unfinished caller turn and false stops per non-barge-in playback opportunity. Keep noisy-call denominators visible. Track actual end-of-speech to first audible reply separately: a faster median can hide either regression. Validate thresholds on separately consented calls.
