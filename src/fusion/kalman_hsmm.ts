import { NullProjector } from './null_projector';
import { emotionsToScores, getTopKEmotions } from '@/lib/constants/emotion_labels';
import { updateEmotionMetrics, shouldUseFallback, getFallbackState, emotionObservability } from '@/lib/utils/observability';

// Types for the fusion engine
export interface KalmanConfig {
  A: number[][]; // State transition matrix
  Q: number[][]; // Process noise covariance
  R: number[][]; // Measurement noise covariance
  x0: number[];  // Initial state
  P0: number[][]; // Initial covariance
}

export interface HSMMConfig {
  lagK: number;
  epsilon: number;
  topKForQuality: number;
}

export interface HSMMParams {
  states: string[];
  transitionLog: number[][];
  maxDuration: number;
  hazardByState: number[][];
  alphaGaussian: number;
}

export interface FusionEngineConfig {
  kalman: KalmanVAD;
  hsmm: HSMMFilter;
  projector: NullProjector;
  params: HSMMParams; // HSMM runtime params
  config: HSMMConfig;
  labelsFace: string[];
  labelsProsody: string[];
}

export interface FusionResult {
  state: {
    emotion: string;
    probability: number;
    duration: number;
    uncertainty: number;
    timestamp: number;
    isStable: boolean;
  };
  stateProbability: number;
  fusionWeights: {
    faceWeight: number;
    voiceWeight: number;
    faceQuality: number;
    voiceQuality: number;
  };
  kalmanResult: {
    V: number;
    A: number;
    D: number;
    covariance: number[][];
  };
}

// Kalman Filter for VAD space
export class KalmanVAD {
  private A: number[][];
  private Q: number[][];
  private R: number[][];
  private x: number[];
  private P: number[][];

  constructor(config: KalmanConfig) {
    this.A = config.A;
    this.Q = config.Q;
    this.R = config.R;
    this.x = [...config.x0];
    this.P = config.P0.map(row => [...row]);
  }

  update(measurement: number[]): { x: number[], P: number[][] } {
    // Predict step
    const x_pred = this.multiplyMatrixVector(this.A, this.x);
    const P_pred = this.addMatrix(
      this.multiplyMatrix(this.multiplyMatrix(this.A, this.P), this.transpose(this.A)),
      this.Q
    );

    // Update step
    const K = this.multiplyMatrix(
      this.multiplyMatrix(P_pred, this.transpose(this.A)),
      this.inverse(this.addMatrix(
        this.multiplyMatrix(this.multiplyMatrix(this.A, P_pred), this.transpose(this.A)),
        this.R
      ))
    );

    this.x = this.addVector(x_pred, this.multiplyMatrixVector(K, this.subtractVector(measurement, x_pred)));
    this.P = this.subtractMatrix(P_pred, this.multiplyMatrix(K, this.multiplyMatrix(this.A, P_pred)));

    return { x: [...this.x], P: this.P.map(row => [...row]) };
  }

  getState(): { x: number[], P: number[][] } {
    return { x: [...this.x], P: this.P.map(row => [...row]) };
  }

  reset(config: KalmanConfig) {
    this.x = [...config.x0];
    this.P = config.P0.map(row => [...row]);
  }

  // Matrix operations
  private multiplyMatrix(a: number[][], b: number[][]): number[][] {
    const result = Array(a.length).fill(0).map(() => Array(b[0].length).fill(0));
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < b[0].length; j++) {
        for (let k = 0; k < a[0].length; k++) {
          result[i][j] += a[i][k] * b[k][j];
        }
      }
    }
    return result;
  }

  private multiplyMatrixVector(a: number[][], b: number[]): number[] {
    const result = new Array(a.length).fill(0);
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < b.length; j++) {
        result[i] += a[i][j] * b[j];
      }
    }
    return result;
  }

  private addMatrix(a: number[][], b: number[][]): number[][] {
    return a.map((row, i) => row.map((val, j) => val + b[i][j]));
  }

  private subtractMatrix(a: number[][], b: number[][]): number[][] {
    return a.map((row, i) => row.map((val, j) => val - b[i][j]));
  }

  private transpose(a: number[][]): number[][] {
    return a[0].map((_, i) => a.map(row => row[i]));
  }

  private inverse(a: number[][]): number[][] {
    // Simple 3x3 inverse for VAD space
    const det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    
    if (Math.abs(det) < 1e-10) return a.map(row => row.map(() => 0));
    
    const invDet = 1 / det;
    return [
      [
        (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * invDet,
        (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * invDet,
        (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * invDet
      ],
      [
        (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * invDet,
        (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * invDet,
        (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * invDet
      ],
      [
        (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * invDet,
        (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * invDet,
        (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * invDet
      ]
    ];
  }

  private addVector(a: number[], b: number[]): number[] {
    return a.map((val, i) => val + b[i]);
  }

  private subtractVector(a: number[], b: number[]): number[] {
    return a.map((val, i) => val - b[i]);
  }
}

// HSMM Filter for temporal smoothing and stability
export class HSMMFilter {
  private params: HSMMParams;
  private lagK: number;
  private epsilon: number;
  private topKForQuality: number;
  private states: string[];
  private transitionLog: number[][];
  private hazardByState: number[][];
  private maxDuration: number;
  private alphaGaussian: number;

  // Buffers for streaming inference
  private alphaBuffer: number[][] = [];
  private backpointers: number[][] = [];
  private currentState: number = 0;
  private currentDuration: number = 0;
  private stateHistory: Array<{state: number, duration: number, timestamp: number}> = [];

  constructor(params: HSMMParams, lagK: number = 3, epsilon: number = 1e-6) {
    this.params = params;
    this.lagK = lagK;
    this.epsilon = epsilon;
    this.topKForQuality = 3;
    this.states = params.states;
    this.transitionLog = params.transitionLog;
    this.hazardByState = params.hazardByState;
    this.maxDuration = params.maxDuration;
    this.alphaGaussian = params.alphaGaussian;
  }

  update(faceScores: number[], prosodyScores: number[], kalmanResult: { x: number[], P: number[][] }): {
    state: number;
    probability: number;
    duration: number;
    timestamp: number;
  } {
    const timestamp = Date.now();
    
    // Calculate emission probabilities (categorical only when alphaGaussian=0.0)
    const emissionProbs = this.calculateEmissionProbabilities(faceScores, prosodyScores);
    
    // Update forward algorithm
    this.updateForwardAlgorithm(emissionProbs);
    
    // Get current state with lag-K smoothing
    const result = this.getCurrentState(timestamp);
    
    // Update state history
    this.stateHistory.push({
      state: result.state,
      duration: result.duration,
      timestamp: result.timestamp
    });
    
    // Keep only recent history
    if (this.stateHistory.length > this.maxDuration) {
      this.stateHistory = this.stateHistory.slice(-this.maxDuration);
    }
    
    return result;
  }

  private calculateEmissionProbabilities(faceScores: number[], prosodyScores: number[]): number[] {
    // Phase-1: Use only categorical emissions (alphaGaussian=0.0)
    const probs = new Array(this.states.length).fill(0);
    
    // Detect voice activity
    const voiceActivity = this.detectVoiceActivity(prosodyScores);
    const hasVoiceActivity = voiceActivity > 0.1; // Voice activity threshold
    
    // Calculate quality-based fusion weights
    const faceTopK = getTopKEmotions(faceScores, this.states, 3);
    const prosodyTopK = getTopKEmotions(prosodyScores, this.states, 3);
    
    const faceQuality = faceTopK.reduce((sum, item) => sum + item.quality, 0) / faceTopK.length;
    const voiceQuality = prosodyTopK.reduce((sum, item) => sum + item.quality, 0) / prosodyTopK.length;
    
    // Compute modal confidence weighting (top 3 mean)
    const totalQuality = faceQuality + voiceQuality;
    const wF = totalQuality > 0 ? faceQuality / totalQuality : 0.5;
    const wV = totalQuality > 0 ? voiceQuality / totalQuality : 0.5;
    
    // Debug logging for fusion weights
    // if (Math.random() < 0.01) { // Log 1% of the time to avoid spam
    //   console.log('Fusion Weights:', {
    //     faceQuality: faceQuality.toFixed(3),
    //     voiceQuality: voiceQuality.toFixed(3),
    //     wF: wF.toFixed(3),
    //     wV: wV.toFixed(3),
    //     hasVoiceActivity,
    //     totalQuality: totalQuality.toFixed(3)
    //   });
    // }
    
    // Handle potential mismatch between scores length and states length
    const maxLength = Math.min(this.states.length, Math.max(faceScores.length, prosodyScores.length));
    
    for (let i = 0; i < maxLength; i++) {
      const f = faceScores[i] || 0;
      const v = prosodyScores[i] || 0;
      
      // Apply modal confidence weighting with VAD degradation
      if (hasVoiceActivity) {
        // Use computed weights for fusion when voice activity is present
        probs[i] = wF * f + wV * v;
      } else {
        // Degrade to face-only when VAD is low
        probs[i] = f;
      }
    }
    
    // Normalize
    const sum = probs.reduce((s, p) => s + p, 0);
    if (sum > 0) {
      probs.forEach((_, i) => probs[i] /= sum);
    } else {
      // If no activity detected, default to neutral state
      const neutralIndex = this.states.findIndex(state => 
        state.toLowerCase().includes('calm') || 
        state.toLowerCase().includes('neutral')
      );
      if (neutralIndex >= 0) {
        probs[neutralIndex] = 1.0;
      } else {
        probs[0] = 1.0; // Fallback to first state
      }
    }
    
    return probs;
  }

  private detectVoiceActivity(prosodyScores: number[]): number {
    if (prosodyScores.length === 0) {
      return 0;
    }
    
    // Calculate total voice activity based on emotion intensity
    const totalActivity = prosodyScores.reduce((sum, score) => sum + score, 0);
    
    // Normalize by number of emotions
    return totalActivity / prosodyScores.length;
  }

  private updateForwardAlgorithm(emissionProbs: number[]): void {
    const S = this.states.length;
    
    // Initialize alpha buffer if needed
    if (this.alphaBuffer.length === 0) {
      this.alphaBuffer = [new Array(S).fill(1.0 / S)];
      this.backpointers = [[0]];
    }
    
    const prevAlpha = this.alphaBuffer[this.alphaBuffer.length - 1];
    const newAlpha = new Array(S).fill(0);
    
    // Forward pass
    for (let s = 0; s < S; s++) {
      let sum = 0;
      for (let prevS = 0; prevS < S; prevS++) {
        // Safety check for transition matrix bounds
        const transitionLog = this.transitionLog[prevS] && this.transitionLog[prevS][s] !== undefined 
          ? this.transitionLog[prevS][s] 
          : -2.3; // Default transition probability
        const transitionProb = Math.exp(transitionLog);
        sum += prevAlpha[prevS] * transitionProb;
      }
      newAlpha[s] = sum * (emissionProbs[s] || 0);
    }
    
    // Normalize
    const norm = newAlpha.reduce((s, a) => s + a, 0);
    if (norm > 0) {
      newAlpha.forEach((_, i) => newAlpha[i] /= norm);
    }
    
    this.alphaBuffer.push(newAlpha);
    
    // Keep buffer size manageable
    if (this.alphaBuffer.length > this.maxDuration) {
      this.alphaBuffer = this.alphaBuffer.slice(-this.maxDuration);
    }
  }

  private getCurrentState(timestamp: number): {
    state: number;
    probability: number;
    duration: number;
    timestamp: number;
  } {
    const S = this.states.length;
    
    if (this.alphaBuffer.length === 0) {
      return {
        state: 0,
        probability: 1.0,
        duration: 0,
        timestamp
      };
    }
    
    // Get most likely state with lag-K smoothing
    const lagIndex = Math.max(0, this.alphaBuffer.length - this.lagK - 1);
    const alpha = this.alphaBuffer[lagIndex];
    
    let maxState = 0;
    let maxProb = alpha[0];
    
    for (let s = 1; s < S; s++) {
      if (alpha[s] > maxProb) {
        maxProb = alpha[s];
        maxState = s;
      }
    }
    
    // Calculate duration
    let duration = 0;
    for (let i = this.stateHistory.length - 1; i >= 0; i--) {
      if (this.stateHistory[i].state === maxState) {
        duration++;
      } else {
        break;
      }
    }
    
    return {
      state: maxState,
      probability: maxProb,
      duration,
      timestamp
    };
  }

  reset(): void {
    this.alphaBuffer = [];
    this.backpointers = [];
    this.currentState = 0;
    this.currentDuration = 0;
    this.stateHistory = [];
  }
}

// Main Emotion Fusion Engine
export class EmotionFusionEngine {
  private kalman: KalmanVAD;
  private hsmm: HSMMFilter;
  private projector: NullProjector;
  private params: HSMMParams;
  private config: HSMMConfig;
  private labelsFace: string[];
  private labelsProsody: string[];
  
  private faceQuality: number = 0;
  private voiceQuality: number = 0;
  private fusionWeights: { faceWeight: number; voiceWeight: number } = { faceWeight: 0.5, voiceWeight: 0.5 };
  private lastVoiceActivity: number = 0;
  private voiceActivityThreshold: number = 0.1; // Minimum voice activity threshold

  constructor(config: FusionEngineConfig) {
    this.kalman = config.kalman;
    this.hsmm = config.hsmm;
    this.projector = config.projector;
    this.params = config.params;
    this.config = config.config;
    this.labelsFace = config.labelsFace;
    this.labelsProsody = config.labelsProsody;
  }

  update(
    timestamp: number,
    faceEmotions: Array<{name: string, score: number}>,
    prosodyEmotions: Array<{name: string, score: number}>
  ): FusionResult {
    const startTime = Date.now();
    
    // Convert emotions to score arrays
    const faceScores = emotionsToScores(faceEmotions, this.labelsFace);
    const prosodyScores = emotionsToScores(prosodyEmotions, this.labelsProsody);
    
    // Calculate quality metrics
    const faceTopK = getTopKEmotions(faceScores, this.labelsFace, this.config.topKForQuality);
    const prosodyTopK = getTopKEmotions(prosodyScores, this.labelsProsody, this.config.topKForQuality);
    
    this.faceQuality = faceTopK.reduce((sum, item) => sum + item.quality, 0) / faceTopK.length;
    this.voiceQuality = prosodyTopK.reduce((sum, item) => sum + item.quality, 0) / prosodyTopK.length;
    
    // Detect voice activity
    const voiceActivity = this.detectVoiceActivity(prosodyEmotions);
    const hasVoiceActivity = voiceActivity > this.voiceActivityThreshold;
    
    if (hasVoiceActivity) {
      this.lastVoiceActivity = timestamp;
    }
    
    // Update fusion weights based on quality and voice activity
    this.updateFusionWeights(hasVoiceActivity);
    
    // Project to VAD space (returns [0,0,0] in Phase-1)
    const vadMeasurement = this.projector.project(faceScores, prosodyScores);
    
    // Update Kalman filter
    const kalmanResult = this.kalman.update(vadMeasurement);
    const kalmanState = this.kalman.getState();
    
    // Update HSMM filter with safety checks for state mismatch
    const hsmmResult = this.hsmm.update(faceScores, prosodyScores, kalmanResult);
    
    // Get current emotion state with bounds checking
    const stateIndex = Math.min(hsmmResult.state, this.params.states.length - 1);
    const currentEmotion = this.params.states[stateIndex] || 'Calmness';
    
    // Create initial result
    const result = {
      state: {
        emotion: currentEmotion,
        probability: hsmmResult.probability,
        duration: hsmmResult.duration,
        uncertainty: this.calculateUncertainty(kalmanState.P),
        timestamp: hsmmResult.timestamp,
        isStable: hsmmResult.duration >= 3 && hsmmResult.probability > 0.7
      },
      stateProbability: hsmmResult.probability,
      fusionWeights: {
        faceWeight: this.fusionWeights.faceWeight,
        voiceWeight: this.fusionWeights.voiceWeight,
        faceQuality: this.faceQuality,
        voiceQuality: hasVoiceActivity ? this.voiceQuality : 0 // Zero voice quality when no activity
      },
      kalmanResult: {
        V: kalmanState.x[0],
        A: kalmanState.x[1],
        D: kalmanState.x[2],
        covariance: kalmanState.P
      }
    };
    
    // Update observability metrics
    const latencyMs = Date.now() - startTime;
    updateEmotionMetrics(result, latencyMs);
    
    // Update fallback state with stable states
    emotionObservability.updateFallbackState(result);
    
    // Check if fallback should be activated
    if (shouldUseFallback()) {
      const fallbackState = getFallbackState();
      if (fallbackState) {
        // Temporarily bypass fusion result with previous EMA / stable state
        console.warn('Fallback activated: Using EMA state due to high uncertainty or frequent state switches');
        
        // Override result with fallback state
        result.state = {
          emotion: fallbackState.emotion,
          probability: fallbackState.probability,
          duration: Math.floor(fallbackState.duration),
          uncertainty: 0.5, // Reduced uncertainty for fallback
          timestamp: fallbackState.timestamp,
          isStable: true
        };
        result.stateProbability = fallbackState.probability;
      }
    }
    
    return result;
  }

  private detectVoiceActivity(prosodyEmotions: Array<{name: string, score: number}>): number {
    // Calculate total voice activity based on emotion intensity
    if (prosodyEmotions.length === 0) {
      return 0;
    }
    
    // Sum up all emotion scores to get overall voice activity
    const totalActivity = prosodyEmotions.reduce((sum, emotion) => sum + emotion.score, 0);
    
    // Normalize by number of emotions
    return totalActivity / prosodyEmotions.length;
  }

  private updateFusionWeights(hasVoiceActivity: boolean): void {
    if (!hasVoiceActivity) {
      // When no voice activity, rely heavily on face
      this.fusionWeights.faceWeight = 0.9;
      this.fusionWeights.voiceWeight = 0.1;
    } else {
      // When voice activity is present, use quality-based weighting
      const totalQuality = this.faceQuality + this.voiceQuality;
      if (totalQuality > 0) {
        this.fusionWeights.faceWeight = this.faceQuality / totalQuality;
        this.fusionWeights.voiceWeight = this.voiceQuality / totalQuality;
      } else {
        // Fallback to equal weights if no quality data
        this.fusionWeights.faceWeight = 0.5;
        this.fusionWeights.voiceWeight = 0.5;
      }
    }
  }

  private calculateUncertainty(covariance: number[][]): number {
    // Calculate trace of covariance matrix as uncertainty measure
    return covariance[0][0] + covariance[1][1] + covariance[2][2];
  }

  reset(): void {
    this.kalman.reset({
      A: [[1,0,0],[0,1,0],[0,0,1]],
      Q: [[0.02,0,0],[0,0.02,0],[0,0,0.02]],
      R: [[0.2,0,0],[0,0.2,0],[0,0,0.2]],
      x0: [0,0,0],
      P0: [[1,0,0],[0,1,0],[0,0,1]]
    });
    this.hsmm.reset();
    this.faceQuality = 0;
    this.voiceQuality = 0;
    this.fusionWeights = { faceWeight: 0.5, voiceWeight: 0.5 };
    this.lastVoiceActivity = 0;
  }
} 