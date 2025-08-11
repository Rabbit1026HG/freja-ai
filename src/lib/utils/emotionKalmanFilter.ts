export interface EmotionData {
  name: string;
  score: number;
}

export interface KalmanEmotionResult {
  timestamp: number;
  primary: string;
  blend: Record<string, number>;
  confidence: number;
  evidence: {
    face_id: number;
    prosody_id: number;
  };
}

export interface EmotionState {
  emotions: EmotionData[];
  timestamp: number;
  source: 'face' | 'prosody';
}

export class EmotionKalmanFilter {
  private state: Map<string, number> = new Map(); // emotion name -> filtered score
  private covariance: Map<string, number> = new Map(); // emotion name -> uncertainty
  private lastUpdate: number = 0;
  private processNoise: number = 0.01; // Q - how much we expect emotions to change
  private measurementNoise: number = 0.1; // R - how noisy our measurements are
  private faceId: number = 0;
  private prosodyId: number = 0;

  constructor(processNoise: number = 0.01, measurementNoise: number = 0.1) {
    this.processNoise = processNoise;
    this.measurementNoise = measurementNoise;
  }

  /**
   * Update the filter with new emotion measurements
   */
  update(emotions: EmotionData[], source: 'face' | 'prosody'): void {
    const currentTime = Date.now();
    
    // Update source IDs
    if (source === 'face') {
      this.faceId++;
    } else {
      this.prosodyId++;
    }

    // Time step (convert to seconds)
    const dt = (currentTime - this.lastUpdate) / 1000;
    this.lastUpdate = currentTime;

    // If first update, initialize state
    if (this.state.size === 0) {
      emotions.forEach(emotion => {
        this.state.set(emotion.name, emotion.score);
        this.covariance.set(emotion.name, this.measurementNoise);
      });
      return;
    }

    // Predict step: emotions tend to persist over time
    const predictedState = new Map<string, number>();
    const predictedCovariance = new Map<string, number>();

    this.state.forEach((score, emotionName) => {
      // Simple prediction: emotions persist with slight decay
      predictedState.set(emotionName, score * Math.exp(-dt * 0.1));
      predictedCovariance.set(emotionName, this.covariance.get(emotionName)! + this.processNoise * dt);
    });

    // Update step: incorporate new measurements
    emotions.forEach(emotion => {
      const predictedScore = predictedState.get(emotion.name) || 0;
      const predictedVar = predictedCovariance.get(emotion.name) || this.measurementNoise;
      
      // Kalman gain
      const kalmanGain = predictedVar / (predictedVar + this.measurementNoise);
      
      // Update state
      const newScore = predictedScore + kalmanGain * (emotion.score - predictedScore);
      const newCovariance = (1 - kalmanGain) * predictedVar;
      
      this.state.set(emotion.name, newScore);
      this.covariance.set(emotion.name, newCovariance);
    });

    // Handle emotions that are no longer present (decay them)
    const currentEmotionNames = new Set(emotions.map(e => e.name));
    this.state.forEach((score, emotionName) => {
      if (!currentEmotionNames.has(emotionName)) {
        // Decay emotion that's no longer detected
        const decayedScore = score * Math.exp(-dt * 0.5);
        this.state.set(emotionName, decayedScore);
        this.covariance.set(emotionName, this.covariance.get(emotionName)! + this.processNoise * dt);
      }
    });
  }

  /**
   * Get the current filtered emotion state
   */
  getResult(): KalmanEmotionResult {
    // Find primary emotion (highest score)
    let primaryEmotion = '';
    let maxScore = 0;
    
    this.state.forEach((score, emotionName) => {
      if (score > maxScore) {
        maxScore = score;
        primaryEmotion = emotionName;
      }
    });

    // Create blend object with all emotions above threshold
    const blend: Record<string, number> = {};
    const threshold = 0.1; // Only include emotions with significant presence
    
    this.state.forEach((score, emotionName) => {
      if (score > threshold) {
        blend[emotionName] = Math.round(score * 100) / 100; // Round to 2 decimal places
      }
    });

    // Calculate confidence based on covariance (lower covariance = higher confidence)
    const avgCovariance = Array.from(this.covariance.values()).reduce((sum, cov) => sum + cov, 0) / this.covariance.size;
    const confidence = Math.max(0, Math.min(1, 1 - avgCovariance));

    return {
      timestamp: this.lastUpdate,
      primary: primaryEmotion || 'Neutral',
      blend,
      confidence: Math.round(confidence * 100) / 100,
      evidence: {
        face_id: this.faceId,
        prosody_id: this.prosodyId
      }
    };
  }

  /**
   * Reset the filter state
   */
  reset(): void {
    this.state.clear();
    this.covariance.clear();
    this.lastUpdate = 0;
    this.faceId = 0;
    this.prosodyId = 0;
  }

  /**
   * Get raw state for debugging
   */
  getDebugInfo() {
    return {
      state: Object.fromEntries(this.state),
      covariance: Object.fromEntries(this.covariance),
      lastUpdate: this.lastUpdate,
      faceId: this.faceId,
      prosodyId: this.prosodyId
    };
  }
}

/**
 * Utility function to merge face and prosody emotions
 */
export function mergeEmotions(faceEmotions: EmotionData[], prosodyEmotions: EmotionData[]): EmotionData[] {
  const merged = new Map<string, number>();
  
  // Add face emotions with weight 0.6
  faceEmotions.forEach(emotion => {
    merged.set(emotion.name, (merged.get(emotion.name) || 0) + emotion.score * 0.6);
  });
  
  // Add prosody emotions with weight 0.4
  prosodyEmotions.forEach(emotion => {
    merged.set(emotion.name, (merged.get(emotion.name) || 0) + emotion.score * 0.4);
  });
  
  return Array.from(merged.entries())
    .map(([name, score]) => ({ name, score }))
    .sort((a, b) => b.score - a.score);
} 