import { EmotionData, KalmanEmotionResult } from './emotionKalmanFilter';

// HSMM State and Configuration
export interface HSMMConfig {
  maxDuration: number; // D_max
  lookAhead: number; // K
  beamThreshold: number; // M
  temperature: number; // For softmax
  emotionStates: string[]; // S states (emotion macro-states)
}

export interface HSMMState {
  state: number; // Current state index
  stateProbability: number; // Confidence in current state
  duration: number; // How long we've been in this state
  covarianceTrace: number; // Uncertainty measure
  timestamp: number;
}

export interface HSMMResult {
  currentState: HSMMState;
  stateHistory: HSMMState[];
  transitionMatrix: number[][];
  durationModels: DurationModel[];
  emissionModels: EmissionModel[];
}

// Duration model (Poisson)
export interface DurationModel {
  state: number;
  lambda: number; // Poisson parameter
  type: 'poisson';
}

// Emission model (Categorical over emotions)
export interface EmissionModel {
  state: number;
  probabilities: Record<string, number>; // emotion -> probability
  type: 'categorical';
}

// Fusion weights for face/voice modalities
export interface FusionWeights {
  faceWeight: number;
  voiceWeight: number;
}

export class EmotionHSMM {
  private config: HSMMConfig;
  private transitionMatrix: number[][];
  private durationModels: DurationModel[];
  private emissionModels: EmissionModel[];
  
  // Buffers for streaming inference
  private frameBuffer: KalmanEmotionResult[] = [];
  private alphaBuffer: number[][] = []; // Forward messages
  private backpointers: number[][] = []; // For Viterbi path
  private segmentLikelihoodCache: Map<string, number> = new Map(); // L(i,j,s)
  
  // Current state tracking
  private currentState: HSMMState;
  private stateHistory: HSMMState[] = [];
  
  // Fusion tracking
  private faceQuality: number = 0;
  private voiceQuality: number = 0;
  private fusionWeights: FusionWeights = { faceWeight: 0.5, voiceWeight: 0.5 };

  constructor(config: HSMMConfig) {
    this.config = config;
    this.transitionMatrix = this.initializeTransitionMatrix();
    this.durationModels = this.initializeDurationModels();
    this.emissionModels = this.initializeEmissionModels();
    
    this.currentState = {
      state: 0,
      stateProbability: 1.0,
      duration: 0,
      covarianceTrace: 0,
      timestamp: Date.now()
    };
  }

  /**
   * Initialize transition matrix (no self-transitions)
   */
  private initializeTransitionMatrix(): number[][] {
    const S = this.config.emotionStates.length;
    const matrix = Array(S).fill(0).map(() => Array(S).fill(0));
    
    // Uniform transitions (excluding self-transitions)
    const uniformProb = 1.0 / (S - 1);
    for (let i = 0; i < S; i++) {
      for (let j = 0; j < S; j++) {
        if (i !== j) {
          matrix[i][j] = uniformProb;
        }
      }
    }
    
    return matrix;
  }

  /**
   * Initialize duration models (Poisson)
   */
  private initializeDurationModels(): DurationModel[] {
    return this.config.emotionStates.map((_, stateIndex) => ({
      state: stateIndex,
      lambda: 5.0, // Average duration of 5 frames
      type: 'poisson'
    }));
  }

  /**
   * Initialize emission models (Categorical)
   */
  private initializeEmissionModels(): EmissionModel[] {
    return this.config.emotionStates.map((emotionState, stateIndex) => ({
      state: stateIndex,
      probabilities: {
        [emotionState]: 0.8, // High probability for matching emotion
        ...Object.fromEntries(
          this.config.emotionStates
            .filter(e => e !== emotionState)
            .map(e => [e, 0.2 / (this.config.emotionStates.length - 1)])
        )
      },
      type: 'categorical'
    }));
  }

  /**
   * Compute fusion weights based on quality scores
   */
  private computeFusionWeights(faceEmotions: EmotionData[], voiceEmotions: EmotionData[]): FusionWeights {
    // Compute quality as mean of top-3 scores per modality
    const faceQuality = this.computeQualityScore(faceEmotions);
    const voiceQuality = this.computeQualityScore(voiceEmotions);
    
    this.faceQuality = faceQuality;
    this.voiceQuality = voiceQuality;
    
    // Weight modalities: w_face = q_face/(q_face+q_voice)
    const totalQuality = faceQuality + voiceQuality;
    const faceWeight = totalQuality > 0 ? faceQuality / totalQuality : 0.5;
    const voiceWeight = 1 - faceWeight;
    
    this.fusionWeights = { faceWeight, voiceWeight };
    return this.fusionWeights;
  }

  /**
   * Compute quality score as mean of top-3 scores
   */
  private computeQualityScore(emotions: EmotionData[]): number {
    if (emotions.length === 0) return 0;
    
    const sortedScores = emotions
      .map(e => e.score)
      .sort((a, b) => b - a)
      .slice(0, 3);
    
    return sortedScores.reduce((sum, score) => sum + score, 0) / sortedScores.length;
  }

  /**
   * Fuse face and voice emotions with computed weights
   */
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

  /**
   * Compute emission log-likelihood for a state given fused emotions
   */
  private computeEmissionLogLikelihood(state: number, fusedEmotions: EmotionData[]): number {
    const emissionModel = this.emissionModels[state];
    if (emissionModel.type !== 'categorical') return -Infinity;
    
    let logLikelihood = 0;
    fusedEmotions.forEach(emotion => {
      const stateProb = emissionModel.probabilities[emotion.name] || 0.01; // Small probability for unseen emotions
      logLikelihood += emotion.score * Math.log(stateProb + 1e-10); // Add small epsilon for numerical stability
    });
    
    return logLikelihood;
  }

  /**
   * Compute duration log-likelihood (Poisson)
   */
  private computeDurationLogLikelihood(state: number, duration: number): number {
    const durationModel = this.durationModels[state];
    if (durationModel.type !== 'poisson') return -Infinity;
    
    // Poisson log-likelihood: log(λ^d * e^(-λ) / d!)
    const lambda = durationModel.lambda;
    const logFactorial = this.logFactorial(duration);
    return duration * Math.log(lambda) - lambda - logFactorial;
  }

  /**
   * Compute log factorial using Stirling's approximation
   */
  private logFactorial(n: number): number {
    if (n <= 1) return 0;
    return n * Math.log(n) - n + 0.5 * Math.log(2 * Math.PI * n);
  }

  /**
   * Update segment likelihood cache
   */
  private updateSegmentLikelihoodCache(t: number, fusedEmotions: EmotionData[]): void {
    const cacheKey = `${t}`;
    const logLikelihoods: number[] = [];
    
    // Compute emission log-likelihoods for all states
    for (let s = 0; s < this.config.emotionStates.length; s++) {
      const emissionLL = this.computeEmissionLogLikelihood(s, fusedEmotions);
      logLikelihoods.push(emissionLL);
    }
    
    // Store in cache
    this.segmentLikelihoodCache.set(cacheKey, Math.max(...logLikelihoods));
  }

  /**
   * Compute segment log-likelihood L(i,j,s)
   */
  private computeSegmentLogLikelihood(i: number, j: number, state: number): number {
    let segmentLL = 0;
    
    // Sum log-likelihoods from i to j
    for (let t = i; t <= j; t++) {
      const cacheKey = `${t}`;
      const cachedLL = this.segmentLikelihoodCache.get(cacheKey);
      if (cachedLL !== undefined) {
        segmentLL += cachedLL;
      }
    }
    
    return segmentLL;
  }

  /**
   * Log-sum-exp operation for numerical stability
   */
  private logSumExp(values: number[]): number {
    if (values.length === 0) return -Infinity;
    
    const maxVal = Math.max(...values);
    const shifted = values.map(v => v - maxVal);
    const sum = shifted.reduce((acc, v) => acc + Math.exp(v), 0);
    
    return maxVal + Math.log(sum);
  }

  /**
   * Forward recursion for HSMM
   */
  private forwardRecursion(t: number): number[] {
    const S = this.config.emotionStates.length;
    const alpha = Array(S).fill(-Infinity);
    
    // For each possible current state
    for (let s = 0; s < S; s++) {
      const durations: number[] = [];
      
      // Consider all possible durations
      for (let d = 1; d <= Math.min(this.config.maxDuration, t + 1); d++) {
        if (t - d + 1 < 0) continue;
        
        // Duration log-likelihood
        const durationLL = this.computeDurationLogLikelihood(s, d);
        
        // Segment log-likelihood
        const segmentLL = this.computeSegmentLogLikelihood(t - d + 1, t, s);
        
        // Previous state contributions
        const prevStates: number[] = [];
        for (let sPrev = 0; sPrev < S; sPrev++) {
          if (sPrev === s) continue; // No self-transitions
          
          const prevAlpha = t - d >= 0 ? this.alphaBuffer[t - d]?.[sPrev] || -Infinity : 0;
          const transitionLL = Math.log(this.transitionMatrix[sPrev][s] + 1e-10);
          
          prevStates.push(prevAlpha + transitionLL);
        }
        
        const prevStateLL = this.logSumExp(prevStates);
        const totalLL = durationLL + segmentLL + prevStateLL;
        
        durations.push(totalLL);
      }
      
      // Combine all duration hypotheses
      alpha[s] = this.logSumExp(durations);
    }
    
    return alpha;
  }

  /**
   * Update HSMM with new Kalman filter results
   */
  update(faceEmotions: EmotionData[], voiceEmotions: EmotionData[], kalmanResult: KalmanEmotionResult): HSMMResult {
    const timestamp = Date.now();
    
    // Fuse emotions from both modalities
    const fusedEmotions = this.fuseEmotions(faceEmotions, voiceEmotions);
    
    // Add to frame buffer
    this.frameBuffer.push(kalmanResult);
    
    // Keep only recent frames
    if (this.frameBuffer.length > this.config.maxDuration + this.config.lookAhead) {
      this.frameBuffer.shift();
    }
    
    const t = this.frameBuffer.length - 1;
    
    // Update segment likelihood cache
    this.updateSegmentLikelihoodCache(t, fusedEmotions);
    
    // Forward recursion
    const alpha = this.forwardRecursion(t);
    this.alphaBuffer.push(alpha);
    
    // Keep only recent alpha messages
    if (this.alphaBuffer.length > this.config.maxDuration + this.config.lookAhead) {
      this.alphaBuffer.shift();
    }
    
    // Output state after look-ahead
    if (t >= this.config.lookAhead) {
      const decisionTime = t - this.config.lookAhead;
      const decisionAlpha = this.alphaBuffer[decisionTime];
      
      if (decisionAlpha) {
        // Find MAP state
        const mapState = decisionAlpha.indexOf(Math.max(...decisionAlpha));
        
        // Compute state probability with temperature scaling
        const scaledAlpha = decisionAlpha.map(a => a / this.config.temperature);
        const maxScaled = Math.max(...scaledAlpha);
        const expAlpha = scaledAlpha.map(a => Math.exp(a - maxScaled));
        const sumExp = expAlpha.reduce((sum, exp) => sum + exp, 0);
        const stateProbability = expAlpha[mapState] / sumExp;
        
        // Compute covariance trace (uncertainty measure)
        const covarianceTrace = this.computeCovarianceTrace(decisionAlpha);
        
        // Update current state
        this.currentState = {
          state: mapState,
          stateProbability,
          duration: this.currentState.state === mapState ? this.currentState.duration + 1 : 1,
          covarianceTrace,
          timestamp
        };
        
        // Add to history
        this.stateHistory.push({ ...this.currentState });
        
        // Keep only recent history
        if (this.stateHistory.length > 100) {
          this.stateHistory.shift();
        }
      }
    }
    
    return {
      currentState: this.currentState,
      stateHistory: [...this.stateHistory],
      transitionMatrix: this.transitionMatrix,
      durationModels: this.durationModels,
      emissionModels: this.emissionModels
    };
  }

  /**
   * Compute covariance trace as uncertainty measure
   */
  private computeCovarianceTrace(alpha: number[]): number {
    // Convert log-probabilities to probabilities
    const maxAlpha = Math.max(...alpha);
    const probs = alpha.map(a => Math.exp(a - maxAlpha));
    const sumProbs = probs.reduce((sum, p) => sum + p, 0);
    const normalizedProbs = probs.map(p => p / sumProbs);
    
    // Compute variance (trace of covariance matrix)
    const mean = normalizedProbs.reduce((sum, p, i) => sum + p * i, 0);
    const variance = normalizedProbs.reduce((sum, p, i) => sum + p * Math.pow(i - mean, 2), 0);
    
    return variance;
  }

  /**
   * Get current HSMM result
   */
  getResult(): HSMMResult {
    return {
      currentState: this.currentState,
      stateHistory: [...this.stateHistory],
      transitionMatrix: this.transitionMatrix,
      durationModels: this.durationModels,
      emissionModels: this.emissionModels
    };
  }

  /**
   * Reset HSMM state
   */
  reset(): void {
    this.frameBuffer = [];
    this.alphaBuffer = [];
    this.backpointers = [];
    this.segmentLikelihoodCache.clear();
    this.stateHistory = [];
    
    this.currentState = {
      state: 0,
      stateProbability: 1.0,
      duration: 0,
      covarianceTrace: 0,
      timestamp: Date.now()
    };
    
    this.faceQuality = 0;
    this.voiceQuality = 0;
    this.fusionWeights = { faceWeight: 0.5, voiceWeight: 0.5 };
  }

  /**
   * Get fusion weights for debugging
   */
  getFusionWeights(): FusionWeights & { faceQuality: number; voiceQuality: number } {
    return {
      ...this.fusionWeights,
      faceQuality: this.faceQuality,
      voiceQuality: this.voiceQuality
    };
  }
} 