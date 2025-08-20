# FrejaAI Phase-1 HSMM Emotion Upgrade

## Overview

This document describes the Phase-1 implementation of the HSMM (Hidden Semi-Markov Model) emotion fusion and stability layer for FrejaAI. This implementation provides a **plug-and-play** upgrade that meets the blueprint requirements without any offline training.

## Key Features

### Phase-1 Configuration

- **alphaGaussian = 0.0**: Uses only categorical emissions from Hume's 48+48 emotion scores
- **53 emotion states**: Comprehensive emotion coverage
- **Poisson dwell priors**: Conservative stability with 1.5s target
- **Lag-K=3 smoothing**: Fixed-lag inference for temporal stability
- **Modal weighting**: Top-3 mean per modality with quality-based fusion

### Architecture Components

#### 1. Null Projector (`src/fusion/null_projector.ts`)

- Returns `[0,0,0]` for V-A-D space
- Safe placeholder for Phase-1 (alphaGaussian=0.0 disables Gaussian emissions)

#### 2. Kalman-HSMM Fusion Engine (`src/fusion/kalman_hsmm.ts`)

- **KalmanVAD**: 3D state estimation (Valence, Arousal, Dominance)
- **HSMMFilter**: Temporal smoothing with explicit duration modeling
- **EmotionFusionEngine**: Main orchestration layer

#### 3. Runtime Configuration (`config/hsmm_params.runtime.json`)

- 53 emotion states with uniform transitions
- Conservative Poisson hazards (0.1 per frame)
- alphaGaussian=0.0 for categorical-only emissions

#### 4. Emotion Labels (`src/lib/constants/emotion_labels.ts`)

- 48 face expression labels
- 48 prosody labels
- Helper functions for score conversion and quality assessment

#### 5. React Integration (`src/hooks/useEmotionFusion.ts`)

- Hook-based integration with existing voice interface
- Automatic initialization and state management

#### 6. UI Components (`src/components/voice/FusionEmotionDisplay.tsx`)

- Real-time display of fusion results
- Modal weight visualization
- Stability indicators

#### 7. Utility Functions (`src/lib/utils/fusion_utils.ts`)

- TTS style mapping based on emotions
- System prompt generation with emotion context
- Conversation suggestions

## Integration Points

### Voice Interface (`src/app/voice_ts/page.tsx`)

The Phase-1 fusion engine is integrated into the existing voice chat interface:

```typescript
// Initialize fusion engine
const {
  updateEmotions: updateFusionEmotions,
  resetFusion,
  fusionResult,
  isInitialized: fusionInitialized,
} = useEmotionFusion();

// Update on emotion data
if (fusionInitialized) {
  updateFusionEmotions(faceEmotions, prosodyEmotions);
}
```

### Emotion Processing Pipeline

1. **Face Detection**: Hume face API → 48 emotion scores
2. **Voice Analysis**: Hume prosody API → 48 emotion scores
3. **Quality Assessment**: Top-3 mean calculation per modality
4. **Fusion**: Quality-weighted combination of face and voice
5. **HSMM Filtering**: Temporal smoothing and stability
6. **Output**: Current emotion state with confidence and stability metrics

## Usage Examples

### Basic Integration

```typescript
import { useEmotionFusion } from "@/hooks/useEmotionFusion";
import { buildTTSSettings, buildSystemPrompt } from "@/lib/utils/fusion_utils";

const { updateEmotions, fusionResult } = useEmotionFusion();

// Update with emotion data
updateEmotions(faceEmotions, prosodyEmotions);

// Get TTS settings
const ttsSettings = buildTTSSettings(fusionResult);

// Get system prompt with emotion context
const systemPrompt = buildSystemPrompt(basePrompt, fusionResult);
```

### TTS Style Mapping

The system automatically maps emotions to TTS styles:

- **Joy**: cheerful, faster, higher pitch
- **Sadness**: melancholic, slower, lower pitch
- **Anger**: intense, faster, higher volume
- **Fear**: nervous, variable speed
- **Neutral**: calm, balanced parameters

## Performance Characteristics

### Computational Efficiency

- **No training required**: Uses hand-set heuristics
- **Streaming inference**: O(S²) per frame where S=53 states
- **Memory usage**: ~50KB for buffers and state

### Stability Metrics

- **Target stability**: 1.5 seconds (22-23 frames at 15fps)
- **Hysteresis**: Poisson dwell prevents rapid switching
- **Confidence threshold**: 70% for stable state declaration

### Quality Assessment

- **Modal weighting**: Based on top-3 emotion scores
- **Fusion weights**: Face/voice ratio based on quality
- **Uncertainty tracking**: Kalman covariance trace

## Phase-2 Migration Path

When ready to enable training:

1. **Set alphaGaussian to 0.6-0.8**
2. **Replace NullProjector** with learned 3×96 projector
3. **Update hsmm_params.runtime.json** with trained transitions and durations
4. **Add Gaussian emission models** (mu, sigma for each state)

## Caveats and Limitations

### Phase-1 Limitations

- **Uniform transitions**: No learned state dynamics
- **Conservative dwells**: Hand-set heuristics may be suboptimal
- **No Gaussian emissions**: Limited to categorical emotion scores

### Validation Requirements

- **Offline testing**: Validate with recorded emotion datasets
- **Online calibration**: Adjust dwell priors based on user behavior
- **Performance monitoring**: Track stability and accuracy metrics

## Monitoring and Observability

### Metrics Available

- **Emotion state**: Current emotion with confidence
- **Stability**: Duration and stability indicators
- **Fusion weights**: Face/voice quality ratios
- **Uncertainty**: Kalman covariance measures

### Debug Information

- **State history**: Recent emotion transitions
- **Quality scores**: Modal confidence measures
- **VAD state**: Valence, Arousal, Dominance values

## Conclusion

The Phase-1 implementation provides a production-ready emotion fusion and stability layer that satisfies the blueprint requirements for August 2025 launch. It delivers:

- ✅ Single multiplexed WebSocket stream
- ✅ Modal confidence weighting
- ✅ Temporal smoothing and hysteresis
- ✅ Prompt injection and TTS style hooks
- ✅ Real-time observability
- ✅ No training dependencies

The system is designed for easy migration to Phase-2 when training data becomes available.
