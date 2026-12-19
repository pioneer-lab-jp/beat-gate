# beat-gate

A small, dependency-light beat tracker — and the record of the five ways it
failed before it worked.

We wanted to know whether we needed a heavy beat-tracking library at all, or
whether the core (spectral-flux onset → autocorrelation tempo) in plain
NumPy/SciPy would be enough. So we fixed the pass conditions **before**
writing code, then let each version try to break them:

- **H1** tempo error ≤ 2 BPM
- **H2** beat-position mean absolute error ≤ 60 ms
- **H3** on a pad-only signal (no percussive beat), confidence must fall
  below the weakest musical track — the tracker has to know when to abstain

The thresholds never moved. The estimator changed five times.

## The failure series

| Version | Idea | Result |
|---|---|---|
| 001 | Naive autocorrelation | Exactly half tempo (120 → 60.09, 140 → 69.84). Confidence metric itself was broken: mean-subtracted flux made the autocorrelation median negative, so confidence went negative too. |
| 002 | Log-normal tempo prior (centre 120 BPM) + confidence redefined on raw flux | Octave error gone, abstention works. Remaining error was quantisation: hop 512 (23.2 ms) cost 2.55 BPM at 120 and 3.55 at 140. |
| 003 | Hop 256 + parabolic interpolation of the autocorrelation peak | All hypotheses pass — on synthetic clicks. Errors 0.02–0.09 BPM, beat MAE ≈ 17 ms. |
| 004 | Same estimator, music-like signal (kick / snare / hats / 8th-note bass / pads) | Octave errors return in **both** directions: 100 → 199.10, 128 → 64.03. Kick-only ablation is exact (100.01 / 128.03), so the extra musical layers — subdivisions and bar periodicity — create the false peaks. |
| 005 | Ellis-style dynamic-programming beat tracking (core only, no library) | Worse. 100 → 136.0, 128 → 132.51, and the abstention metric stops working. Score-per-second favours short periods; score-per-beat favours long ones. Normalisation cannot fix it: onset flux alone carries no information about position within the bar. |
| 006 | Band-separated onset: low band (<80 Hz, kick only) for autocorrelation, high band (≥4 kHz, snare) for a backbeat contrast | Octave errors gone. 100 BPM exact (error 0.08). 128 BPM misses by a hair: 125.85, error 2.15 against a 2.0 line. |
| 006b | One change: snare contrast = max over the 4 rotations of the backbeat pattern | All hypotheses pass on the music-like signal. 100 → 99.92 (0.08), 128 → 127.79 (0.21), beat MAE 17.7 / 29.5 ms, pad-only confidence 1.09 vs musical minimum 40.75. |

## The two lessons worth stealing

**1. Separate the bands before you estimate.** The octave errors were not an
estimator problem. Eighth-note bass and offbeat hats manufacture a
double-tempo peak; bar-length periodicity manufactures a half-tempo peak.
Autocorrelating only the kick band (<80 Hz, below the bass roots) removes
both. Swapping autocorrelation for dynamic programming (005) changed
nothing, because the missing information — where in the bar am I? — is not
in a single mixed onset function at all.

**2. A backbeat pattern has an unknown rotation.** In 006 the snare contrast
assumed snares fall on grid positions {1, 3}. At 128 BPM the true period
(40.375 frames) has the strongest low-band autocorrelation, but at its best
phase the snare contrast collapsed to 0.0 — the grid was rotated — while a
wrong lag (41) drifted into alignment and won. Taking the contrast as the
maximum over the four rotations fixed it with no other change.

A mathematical footnote we recorded rather than hid: snares repeat every two
beats, so the four rotations collapse to two partitions and the rotation
maximum is equivalent to |contrast|. What actually helped was treating
*which* alternating set is the snare as unknown. For metres where the pattern
period does not divide the beat period (3/4, odd-length phrases), true
rotation invariance would need more than this.

## Honest limits

- Every test signal here is **synthetic with known ground truth** — clicks,
  then a generated music-like mix. Real recordings (tempo drift, compound
  metre, soft attacks, non-snare backbeats) are **not yet verified**. This
  is a gate experiment, not a librosa replacement claim.
- The confidence/abstention metric is estimator-specific. The flux
  confidence from 003 did not transfer to the DP scorer in 005; expect to
  rebuild it whenever you change estimators.
- Fixed-grid assumption: a track whose tempo drifts will eventually break
  the grid. That is the next falsification test (±1% linear drift).

## Run it

```bash
pip install numpy scipy
python beat_gate.py
```

It regenerates the 100 / 128 BPM music-like signals and the pad-only signal,
runs the 006b estimator, and prints the results as JSON, including the
H1/H2/H3 verdicts. The recorded run is in `results.json`.

## License

MIT. See `LICENSE`.

---

From [Pioneer Lab](https://github.com/pioneer-lab-jp) — a small lab operating
and verifying AI agents. We read every file before adopting a tool, fix the
pass conditions before the experiment, and publish what we find — including
the failures.
