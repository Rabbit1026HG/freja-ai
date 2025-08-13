## Kalman Filter in Real-Time Emotion Analysis

### What problem it solves

- **Raw signals jitter**: Real-time emotion scores from voice (prosody) and face fluctuate frame-to-frame.
- **Our approach**: A per-emotion **Kalman filter** smooths scores, reducing flicker while staying responsive to real changes.

### Intuition (human)

- The filter keeps a running "best guess" of the true emotion level and updates it when new measurements arrive.
- It automatically balances history vs. the latest reading based on how noisy we think measurements are.

### Mathematical model (1D per emotion)

- State (best guess): \( \hat{x}\_t \)
- Uncertainty (confidence): \( P_t \)
- Measurement: \( z_t \)
- Process noise: \( Q \) — how quickly the true value might change by itself
- Measurement noise: \( R \) — how noisy each measurement is

Predict:
\[ \hat{x}_{t|t-1} = \hat{x}_{t-1} \]
\[ P*{t|t-1} = P*{t-1} + Q\,\Delta t \]

Update with new measurement:
\[ K*t = \frac{P*{t|t-1}}{P*{t|t-1} + R} \]
\[ \hat{x}\_t = \hat{x}*{t|t-1} + K*t\,(z_t - \hat{x}*{t|t-1}) \]
\[ P*t = (1 - K_t)\,P*{t|t-1} \]

Notes:

- \(K_t\) (Kalman gain) decides how much we trust the new measurement.
- Our implementation also applies a small exponential decay during prediction so stale emotions fade naturally.

### Tiny numeric example

- Prior: \( \hat{x}_{t-1}=0.60\), \(P_{t-1}=0.05\), choose \(Q=0.01\), \(R=0.10\)
- Predict: \(P\_{t|t-1}=0.05+0.01=0.06\)
- Gain: \(K_t=0.06/(0.06+0.10)=0.375\)
- Update: \(\hat{x}\_t = 0.60 + 0.375\,(0.50-0.60) = 0.5625\)
- Result: moves part-way towards the new value → smooth, stable.

### Where it’s used in the app

- We smooth each emotion dimension (Joy, Sadness, Anger, …) in real time.
- Two sources feed the filter as they arrive:
  - Voice prosody
  - Face expressions
- The UI shows the filtered result: primary emotion, a blend map, and a confidence value.

### Implementation outline (how to do this)

1. Maintain state per key (emotion name): filtered value \(\hat{x}\) and uncertainty \(P\).
2. On each frame/event, compute \(\Delta t\) since last update and run the predict step for all tracked emotions.
3. For each new measurement `(name, score)`, run the update step to refine \(\hat{x}\) and \(P\).
4. For emotions missing in this frame, let them decay and slightly increase uncertainty.
5. To fuse sources (voice + face), call update sequentially as each source arrives; the math weighs them via \(K_t\) and \(R\).
6. Expose a result object for the UI (primary emotion, top blend, confidence, evidence counts).
7. Tune \(Q\) and \(R\) to balance smoothness vs responsiveness.

### Tuning guide

- More smooth: decrease \(Q\) or increase \(R\)
- More responsive: increase \(Q\) or decrease \(R\)
- Current app defaults: \(Q = 0.01\), \(R = 0.10\)

### What users notice

- Emotion indicators change smoothly with fewer rapid flips.
- Still reacts quickly to genuine shifts in voice or face.

### One‑sentence summary

We use a per‑emotion Kalman filter to fuse face and voice signals into a single, smooth, and responsive estimate that looks better and reads truer in real time.
