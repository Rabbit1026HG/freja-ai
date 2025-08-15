# Hidden Semi-Markov Model (HSMM) Implementation

## Overview

The Hidden Semi-Markov Model (HSMM) implementation provides principled duration modeling and stable emotion recognition for real-time emotion analysis. This document covers the mathematical foundations, implementation details, and practical usage.

## Mathematical Foundation

### Model Components

#### 1. States

The HSMM operates over **S** emotion macro-states:

```
s ∈ {1, 2, ..., S}
```

In our implementation:

```typescript
emotionStates: [
  "Neutral",
  "Joy",
  "Sadness",
  "Anger",
  "Fear",
  "Surprise",
  "Disgust",
  "Contempt",
];
```

#### 2. Transition Matrix

The transition matrix **A[s, s']** defines probabilities between states with **no self-transitions**:

```typescript
// Uniform transitions (excluding self-transitions)
const uniformProb = 1.0 / (S - 1);
for (let i = 0; i < S; i++) {
  for (let j = 0; j < S; j++) {
    if (i !== j) {
      matrix[i][j] = uniformProb;
    }
  }
}
```

**Mathematical constraint**: A[s, s] = 0 (self-transitions handled by duration model)

#### 3. Duration Model

##### Poisson Duration Model

For state **s** with parameter **λ_s**:

```
p(d | s) = (λ_s^d * e^(-λ_s)) / d!
```

**Log-likelihood**:

```
log p(d | s) = d log λ_s - λ_s - log(d!)
```

```typescript
// Poisson log-likelihood computation
const lambda = durationModel.lambda;
const logFactorial = this.logFactorial(d);
this.logDurationCache[s][d] = d * Math.log(lambda) - lambda - logFactorial;
```

##### Negative Binomial Duration Model

For state **s** with parameters **k_s** and **p_s**:

```
p(d | s) = C(d + k_s - 1, d) * p_s^k_s * (1 - p_s)^d
```

**Log-likelihood**:

```
log p(d | s) = log C(d + k_s - 1, d) + k_s log p_s + d log(1 - p_s)
```

```typescript
// Negative Binomial log-likelihood
const k = durationModel.k;
const p = durationModel.p;
const logFactorial =
  this.logFactorial(d + k - 1) -
  this.logFactorial(k - 1) -
  this.logFactorial(d);
this.logDurationCache[s][d] =
  logFactorial + k * Math.log(p) + d * Math.log(1 - p);
```

#### 4. Emission Model

##### Categorical Emission Model

For probability vector **y_t** over emotions:

```
p(y_t | s) ∝ ∏_e (π_{s,e})^(y_{t,e})
```

**Log-likelihood with temperature scaling**:

```
log p(y_t | s) = Σ_e y_{t,e} log (π_{s,e})^(1/T)
```

```typescript
private computeCategoricalEmissionLogLikelihood(state: number, fusedEmotions: EmotionData[]): number {
  const emissionModel = this.emissionModels[state];
  const temperature = emissionModel.temperature || 1.0;

  let logLikelihood = 0;
  fusedEmotions.forEach(emotion => {
    const stateProb = emissionModel.probabilities![emotion.name] || 0.01;
    const scaledProb = Math.pow(stateProb, 1 / temperature);
    logLikelihood += emotion.score * Math.log(scaledProb + 1e-10);
  });

  return logLikelihood;
}
```

##### Gaussian Emission Model (VAD Space)

For 3D VAD vector **y_t**:

```
p(y_t | s) = N(y_t; μ_s, Σ_s)
```

**Log-likelihood**:

```
log p(y_t | s) = -0.5 * (log|Σ_s| + (y_t - μ_s)ᵀΣ_s⁻¹(y_t - μ_s) + d*log(2π))
```

```typescript
private computeGaussianEmissionLogLikelihood(state: number, vadVector: number[]): number {
  const mu = emissionModel.mu;
  const sigma = emissionModel.sigma;

  // Compute Mahalanobis distance
  const diff = vadVector.map((x, i) => x - mu[i]);
  let mahalanobis = 0;
  for (let i = 0; i < 3; i++) {
    mahalanobis += (diff[i] * diff[i]) / sigma[i][i];
  }

  const logDet = Math.log(sigma[0][0] * sigma[1][1] * sigma[2][2]);
  return -0.5 * (logDet + mahalanobis + 3 * Math.log(2 * Math.PI));
}
```

## Streaming Inference Algorithm

### Forward Recursion

The core HSMM forward recursion in log-space:

```
α_t(s) = logsumexp_{d=1..D_max} [ log p(d|s) + L(t-d+1, t, s) + logsumexp_{s'≠s} ( α_{t-d}(s') + log A[s', s] ) ]
```

Where:

- **α_t(s)**: Forward message for state s at time t
- **L(i, j, s)**: Segment log-likelihood from frame i to j for state s
- **D_max**: Maximum segment duration

### Segment Likelihood Cache

Maintain cumulative sums for O(1) segment queries:

```typescript
private updateSegmentLogLikelihoods(t: number): void {
  for (let s = 0; s < S; s++) {
    let cumulativeSum = 0;
    for (let d = 1; d <= this.config.maxDuration; d++) {
      if (t - d + 1 >= 0 && this.logEmissionBuffer[t - d + 1]) {
        cumulativeSum += this.logEmissionBuffer[t - d + 1][s];
      }
      this.seglogBuffer[t][s][d] = cumulativeSum;
    }
  }
}
```

### Log-Sum-Exp for Numerical Stability

```typescript
private logSumExp(values: number[]): number {
  if (values.length === 0) return -Infinity;

  const maxVal = Math.max(...values);
  const shifted = values.map(v => v - maxVal);
  const sum = shifted.reduce((acc, v) => acc + Math.exp(v), 0);

  return maxVal + Math.log(sum);
}
```

### Fixed-Lag Smoothing

For low-latency streaming with look-ahead **K**:

```typescript
// Output state after look-ahead (fixed-lag smoothing)
if (t >= this.config.lookAhead) {
  const decisionTime = t - this.config.lookAhead;
  const decisionAlpha = this.alphaBuffer[decisionTime];

  if (decisionAlpha) {
    // Find MAP state
    const mapState = decisionAlpha.indexOf(Math.max(...decisionAlpha));

    // Compute state probability with temperature scaling
    const scaledAlpha = decisionAlpha.map((a) => a / this.config.temperature);
    const maxScaled = Math.max(...scaledAlpha);
    const expAlpha = scaledAlpha.map((a) => Math.exp(a - maxScaled));
    const sumExp = expAlpha.reduce((sum, exp) => sum + exp, 0);
    const stateProbability = expAlpha[mapState] / sumExp;
  }
}
```

## Quality-Based Fusion

### Fusion Weight Computation

For modalities with quality scores **q_face** and **q_voice**:

```
w_face = q_face / (q_face + q_voice)
w_voice = 1 - w_face
```

Where quality is computed as mean of top-3 scores per modality:

```typescript
private computeQualityScore(emotions: EmotionData[]): number {
  if (emotions.length === 0) return 0;

  const sortedScores = emotions
    .map(e => e.score)
    .sort((a, b) => b - a)
    .slice(0, 3);

  return sortedScores.reduce((sum, score) => sum + score, 0) / sortedScores.length;
}
```

### Emotion Fusion

```typescript
private fuseEmotions(faceEmotions: EmotionData[], voiceEmotions: EmotionData[]): EmotionData[] {
  const weights = this.computeFusionWeights(faceEmotions, voiceEmotions);
  const fused = new Map<string, number>();

  // Add face emotions with computed weight
  faceEmotions.forEach(emotion => {
    fused.set(emotion.name, (fused.get(emotion.name) || 0) + emotion.score * weights.faceWeight);
  });

  // Add voice emotions with computed weight
  voiceEmotions.forEach(emotion => {
    fused.set(emotion.name, (fused.get(emotion.name) || 0) + emotion.score * weights.voiceWeight);
  });

  return Array.from(fused.entries())
    .map(([name, score]) => ({ name, score }))
    .sort((a, b) => b.score - a.score);
}
```

## Configuration

### Default Settings

```typescript
const DEFAULT_HSMM_CONFIG: HSMMConfig = {
  maxDuration: 20, // D_max: maximum segment duration (15-30 frames)
  lookAhead: 3, // K: look-ahead for fixed-lag smoothing (2-5 frames)
  beamThreshold: 5.0, // M: beam pruning threshold
  temperature: 1.0, // Temperature for softmax calibration
  emissionType: "categorical", // Use categorical emissions (faster)
  durationType: "poisson", // Use Poisson durations (good default)
  emotionStates: [
    "Neutral",
    "Joy",
    "Sadness",
    "Anger",
    "Fear",
    "Surprise",
    "Disgust",
    "Contempt",
  ],
};
```

### Practical Guidelines

- **S (states)**: 8-10 emotion states (match your emotion set)
- **D_max**: 15-30 frames (≈1-2s at 10-15 fps)
- **K (look-ahead)**: 2-4 frames (<300ms added latency)
- **Duration model**: Start with Poisson, switch to Negative Binomial if segments are highly variable
- **Emission model**: Use Categorical for speed, Gaussian for VAD space modeling

## Usage Example

### React Hook Integration

```typescript
import { useEmotionHSMM } from "@/hooks/useEmotionHSMM";

function MyComponent() {
  const { updateEmotions, resetHSMM, hsmmResult, fusionWeights } =
    useEmotionHSMM({
      maxDuration: 20,
      lookAhead: 3,
      temperature: 1.0,
    });

  // Update with new emotion data
  const handleNewEmotions = (faceEmotions, voiceEmotions, kalmanResult) => {
    updateEmotions(faceEmotions, voiceEmotions, kalmanResult);
  };

  // Access current state
  const currentState = hsmmResult.currentState;
  console.log(`Current emotion: ${currentState.state}`);
  console.log(`Confidence: ${currentState.stateProbability}`);
  console.log(`Duration: ${currentState.duration} frames`);
}
```

### Direct HSMM Usage

```typescript
import { EmotionHSMM } from "@/lib/utils/emotionHSMM";

const hsmm = new EmotionHSMM({
  maxDuration: 20,
  lookAhead: 3,
  emotionStates: ["Neutral", "Joy", "Sadness", "Anger"],
  emissionType: "categorical",
  durationType: "poisson",
});

// Update with new data
const result = hsmm.update(faceEmotions, voiceEmotions, kalmanResult);

// Access results
console.log("Current state:", result.currentState);
console.log("State history:", result.stateHistory);
console.log("Fusion weights:", hsmm.getFusionWeights());
```

## Output Schema

The HSMM emits a structured result:

```typescript
interface HSMMState {
  state: number; // Current state index
  stateProbability: number; // Confidence (calibrated)
  duration: number; // Frames in current state
  covarianceTrace: number; // Uncertainty measure
  timestamp: number; // Timestamp
  latent?: {
    // VAD space (if using Gaussian)
    V: number; // Valence
    A: number; // Arousal
    D: number; // Dominance
  };
}
```

## Performance Considerations

### Complexity Analysis

- **Time complexity**: O(S² × D_max) per frame
- **Space complexity**: O(S × D_max × buffer_size)
- **Latency**: K frames look-ahead + processing time

### Optimization Tips

1. **Beam pruning**: Drop duration hypotheses below threshold
2. **Buffer management**: Keep only recent frames in memory
3. **Precomputation**: Cache duration log-probabilities
4. **Log-space**: All operations in log domain for stability

### Memory Management

```typescript
// Keep buffer size manageable
if (this.alphaBuffer.length > this.config.maxDuration + this.config.lookAhead) {
  this.alphaBuffer.shift();
  this.seglogBuffer.shift();
  this.logEmissionBuffer.shift();
}
```

## Integration with Kalman Filter

The HSMM works seamlessly with the Kalman filter:

1. **Kalman filter** provides smoothed, fused emotion estimates
2. **HSMM** models temporal dynamics and state durations
3. **Combined output** gives stable, duration-aware emotion recognition

```typescript
// In your emotion processing pipeline
const kalmanResult = kalmanFilter.update(faceEmotions, voiceEmotions);
const hsmmResult = hsmm.update(faceEmotions, voiceEmotions, kalmanResult);

// Use HSMM state for AI reactions
const currentEmotion = hsmmResult.currentState;
if (currentEmotion.stateProbability > 0.8) {
  // High confidence emotion detected
  updateSystemPrompt(currentEmotion);
}
```

## Troubleshooting

### Common Issues

1. **Numerical instability**: Ensure all operations are in log-space
2. **Memory leaks**: Properly manage buffer sizes
3. **High latency**: Reduce look-ahead K or max duration D_max
4. **Poor fusion**: Check quality score computation

### Debug Information

```typescript
// Access debug information
const fusionInfo = hsmm.getFusionWeights();
console.log("Face quality:", fusionInfo.faceQuality);
console.log("Voice quality:", fusionInfo.voiceQuality);
console.log("Fusion weights:", fusionInfo.faceWeight, fusionInfo.voiceWeight);
```

## References

- Murphy, K. P. (2012). Machine Learning: A Probabilistic Perspective. MIT Press.
- Yu, S. Z. (2010). Hidden Semi-Markov Models. Artificial Intelligence, 174(2), 215-243.
- Rabiner, L. R. (1989). A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition. Proceedings of the IEEE, 77(2), 257-286.
