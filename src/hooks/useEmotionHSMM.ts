import { useRef, useState, useCallback } from 'react';
import { EmotionHSMM, HSMMConfig, HSMMResult, FusionWeights } from '@/lib/utils/emotionHSMM';
import { EmotionData, KalmanEmotionResult } from '@/lib/utils/emotionKalmanFilter';

// Default HSMM configuration
const DEFAULT_HSMM_CONFIG: HSMMConfig = {
  maxDuration: 20, // D_max: maximum segment duration (15-30 frames)
  lookAhead: 3, // K: look-ahead for fixed-lag smoothing (2-5 frames)
  beamThreshold: 5.0, // M: beam pruning threshold
  temperature: 1.0, // Temperature for softmax calibration
  emissionType: 'categorical', // Use categorical emissions (faster)
  durationType: 'poisson', // Use Poisson durations (good default)
  emotionStates: [
    'Admiration',
    'Adoration',
    'Aesthetic Appreciation',
    'Amusement',
    'Anger',
    'Anxiety',
    'Awe',
    'Awkwardness',
    'Boredom',
    'Calmness',
    'Concentration',
    'Confusion',
    'Contemplation',
    'Contempt',
    'Contentment',
    'Craving',
    'Desire',
    'Determination',
    'Disappointment',
    'Disgust',
    'Distress',
    'Doubt',
    'Ecstasy',
    'Embarrassment',
    'Empathic Pain',
    'Entrancement',
    'Envy',
    'Excitement',
    'Fear',
    'Guilt',
    'Horror',
    'Interest',
    'Joy',
    'Love',
    'Nostalgia',
    'Pain',
    'Pride',
    'Realization',
    'Relief',
    'Romance',
    'Sadness',
    'Satisfaction',
    'Shame',
    'Surprise (negative)',
    'Surprise (positive)',
    'Sympathy',
    'Tiredness',
    'Triumph'
  ]
};

export function useEmotionHSMM(config: Partial<HSMMConfig> = {}) {
  const hsmmRef = useRef<EmotionHSMM | null>(null);
  const [hsmmResult, setHsmmResult] = useState<HSMMResult | null>(null);
  const [fusionWeights, setFusionWeights] = useState<FusionWeights & { faceQuality: number; voiceQuality: number } | null>(null);

  // Initialize HSMM if not exists
  const getHSMM = useCallback(() => {
    if (!hsmmRef.current) {
      const fullConfig = { ...DEFAULT_HSMM_CONFIG, ...config };
      hsmmRef.current = new EmotionHSMM(fullConfig);
    }
    return hsmmRef.current;
  }, [config]);

  // Update HSMM with face and voice emotions
  const updateEmotions = useCallback((
    faceEmotions: EmotionData[],
    voiceEmotions: EmotionData[],
    kalmanResult: KalmanEmotionResult
  ) => {
    const hsmm = getHSMM();
    const result = hsmm.update(faceEmotions, voiceEmotions, kalmanResult);
    setHsmmResult(result);
    setFusionWeights(hsmm.getFusionWeights());
  }, [getHSMM]);

  // Get current HSMM result
  const getCurrentResult = useCallback((): HSMMResult | null => {
    const hsmm = getHSMM();
    return hsmm.getResult();
  }, [getHSMM]);

  // Reset HSMM
  const resetHSMM = useCallback(() => {
    const hsmm = getHSMM();
    hsmm.reset();
    setHsmmResult(null);
    setFusionWeights(null);
  }, [getHSMM]);

  // Get current state information
  const getCurrentState = useCallback(() => {
    const result = getCurrentResult();
    if (!result) return null;

    const { currentState } = result;
    const emotionState = DEFAULT_HSMM_CONFIG.emotionStates[currentState.state];
    
    return {
      emotion: emotionState,
      probability: currentState.stateProbability,
      duration: currentState.duration,
      uncertainty: currentState.covarianceTrace,
      timestamp: currentState.timestamp,
      isStable: currentState.duration >= 3 && currentState.stateProbability > 0.7
    };
  }, [getCurrentResult]);

  // Get stability analysis
  const getStabilityAnalysis = useCallback(() => {
    const result = getCurrentResult();
    if (!result || result.stateHistory.length < 5) return null;

    const recentStates = result.stateHistory.slice(-10);
    const stateChanges = recentStates.filter((state, i) => 
      i > 0 && state.state !== recentStates[i - 1].state
    ).length;

    const avgDuration = recentStates.reduce((sum, state) => sum + state.duration, 0) / recentStates.length;
    const avgProbability = recentStates.reduce((sum, state) => sum + state.stateProbability, 0) / recentStates.length;

    return {
      stateChangeRate: stateChanges / recentStates.length,
      averageDuration: avgDuration,
      averageConfidence: avgProbability,
      isStable: stateChanges <= 2 && avgProbability > 0.6
    };
  }, [getCurrentResult]);

  return {
    // Core functions
    updateEmotions,
    resetHSMM,
    getCurrentResult,
    
    // State information
    currentState: getCurrentState(),
    stabilityAnalysis: getStabilityAnalysis(),
    
    // Results
    hsmmResult,
    fusionWeights,
    
    // Configuration
    config: DEFAULT_HSMM_CONFIG
  };
} 