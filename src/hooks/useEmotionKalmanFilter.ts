import { useRef, useState, useCallback } from 'react';
import { EmotionKalmanFilter, KalmanEmotionResult, EmotionData } from '@/lib/utils/emotionKalmanFilter';

interface DebugInfo {
  state: Record<string, number>;
  covariance: Record<string, number>;
  lastUpdate: number;
  faceId: number;
  prosodyId: number;
}

export function useEmotionKalmanFilter(
  processNoise: number = 0.01,
  measurementNoise: number = 0.1
) {
  const kalmanFilterRef = useRef<EmotionKalmanFilter | null>(null);
  const [filteredResult, setFilteredResult] = useState<KalmanEmotionResult | null>(null);
  const [debugInfo, setDebugInfo] = useState<DebugInfo | null>(null);

  // Initialize filter if not exists
  const getFilter = useCallback(() => {
    if (!kalmanFilterRef.current) {
      kalmanFilterRef.current = new EmotionKalmanFilter(processNoise, measurementNoise);
    }
    return kalmanFilterRef.current;
  }, [processNoise, measurementNoise]);

  // Update face emotions
  const updateFaceEmotions = useCallback((emotions: EmotionData[]) => {
    const filter = getFilter();
    filter.update(emotions, 'face');
    const result = filter.getResult();
    setFilteredResult(result);
    setDebugInfo(filter.getDebugInfo());
  }, [getFilter]);

  // Update prosody emotions
  const updateProsodyEmotions = useCallback((emotions: EmotionData[]) => {
    const filter = getFilter();
    filter.update(emotions, 'prosody');
    const result = filter.getResult();
    setFilteredResult(result);
    setDebugInfo(filter.getDebugInfo());
  }, [getFilter]);

  // Reset filter
  const resetFilter = useCallback(() => {
    const filter = getFilter();
    filter.reset();
    setFilteredResult(null);
    setDebugInfo(null);
  }, [getFilter]);

  // Get current result without updating
  const getCurrentResult = useCallback((): KalmanEmotionResult | null => {
    const filter = getFilter();
    return filter.getResult();
  }, [getFilter]);

  return {
    filteredResult,
    debugInfo,
    updateFaceEmotions,
    updateProsodyEmotions,
    resetFilter,
    getCurrentResult,
  };
} 