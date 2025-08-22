import { useRef, useState, useCallback, useEffect } from 'react';
import { EmotionFusionEngine, KalmanVAD, HSMMFilter, FusionResult } from '@/fusion/kalman_hsmm';
import { NullProjector } from '@/fusion/null_projector';
import { FACE_LABELS_48, PROSODY_LABELS_48 } from '@/lib/constants/emotion_labels';
import hsmmParams from '../../config/hsmm_params.runtime.json';
import { Emotion } from '@/types';

// Minimal Kalman config (emissions ignore it in Phase 1 because alphaGaussian=0)
const kalmanConfig = {
  A: [[1,0,0],[0,1,0],[0,0,1]],
  Q: [[0.02,0,0],[0,0.02,0],[0,0,0.02]],
  R: [[0.2,0,0],[0,0.2,0],[0,0,0.2]],
  x0: [0,0,0],
  P0: [[1,0,0],[0,1,0],[0,0,1]],
};

export function useEmotionFusion() {
  const engineRef = useRef<EmotionFusionEngine | null>(null);
  const [fusionResult, setFusionResult] = useState<FusionResult | null>(null);
  const [isInitialized, setIsInitialized] = useState(false);

  // Initialize the fusion engine
  const initializeEngine = useCallback(() => {
    if (!engineRef.current) {
      const kalman = new KalmanVAD(kalmanConfig);
      const hsmm = new HSMMFilter(hsmmParams, 3, 1e-6);
      const projector = new NullProjector();

      engineRef.current = new EmotionFusionEngine({
        kalman,
        hsmm,
        projector,
        params: hsmmParams,
        config: { lagK: 3, epsilon: 1e-6, topKForQuality: 3 },
        labelsFace: FACE_LABELS_48,
        labelsProsody: PROSODY_LABELS_48,
      });
      
      setIsInitialized(true);
    }
  }, []);

  // Update emotions with face and voice data
  const updateEmotions = useCallback((
    faceEmotions: Emotion[],
    prosodyEmotions: Emotion[]
  ) => {
    if (!engineRef.current) {
      initializeEngine();
      return;
    }

    const timestamp = Date.now();
    const result = engineRef.current.update(timestamp, faceEmotions, prosodyEmotions);
    setFusionResult(result);
  }, [initializeEngine]);

  // Get current fusion result
  const getCurrentResult = useCallback((): FusionResult | null => {
    return fusionResult;
  }, [fusionResult]);

  // Reset the fusion engine
  const resetFusion = useCallback(() => {
    if (engineRef.current) {
      engineRef.current.reset();
    }
    setFusionResult(null);
  }, []);

  // Get current state information
  const getCurrentState = useCallback(() => {
    if (!fusionResult) return null;

    const { state, fusionWeights } = fusionResult;
    
    return {
      emotion: state.emotion,
      probability: state.probability,
      duration: state.duration,
      uncertainty: state.uncertainty,
      timestamp: state.timestamp,
      isStable: state.isStable,
      fusionWeights
    };
  }, [fusionResult]);

  // Get stability analysis
  const getStabilityAnalysis = useCallback(() => {
    if (!fusionResult) return null;

    const { state } = fusionResult;
    
    return {
      isStable: state.isStable,
      duration: state.duration,
      confidence: state.probability,
      uncertainty: state.uncertainty
    };
  }, [fusionResult]);

  // Initialize on mount
  useEffect(() => {
    initializeEngine();
  }, [initializeEngine]);

  return {
    // Core functions
    updateEmotions,
    resetFusion,
    getCurrentResult,
    
    // State information
    currentState: getCurrentState(),
    stabilityAnalysis: getStabilityAnalysis(),
    
    // Results
    fusionResult,
    
    // Status
    isInitialized
  };
} 