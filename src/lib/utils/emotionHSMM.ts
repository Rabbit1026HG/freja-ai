import { EmotionData, KalmanEmotionResult } from './emotionKalmanFilter';

// HSMM State and Configuration
export interface HSMMConfig {
  maxDuration: number; // D_max (15-30 frames)
  lookAhead: number; // K (2-5 frames for fixed-lag smoothing)
  beamThreshold: number; // M (beam pruning threshold)
  temperature: number; // For softmax calibration
  emotionStates: string[]; // S states (emotion macro-states)
  emissionType: 'categorical' | 'gaussian'; // Emission model type
  durationType: 'poisson' | 'negative_binomial'; // Duration model type
}

export interface HSMMState {
  state: number; // Current state index
  stateProbability: number; // Confidence in current state (calibrated)
  duration: number; // How long we've been in this state
  covarianceTrace: number; // Uncertainty measure from Kalman
  timestamp: number;
  latent?: { V: number; A: number; D: number }; // VAD space (if using Gaussian emissions)
}

export interface HSMMResult {
  currentState: HSMMState;
  stateHistory: HSMMState[];
  transitionMatrix: number[][];
  durationModels: DurationModel[];
  emissionModels: EmissionModel[];
}

// Duration model (Poisson or Negative Binomial)
export interface DurationModel {
  state: number;
  lambda?: number; // Poisson parameter λ_s
  k?: number; // Negative Binomial k_s
  p?: number; // Negative Binomial p_s
  type: 'poisson' | 'negative_binomial';
}

// Emission model (Categorical or Gaussian)
export interface EmissionModel {
  state: number;
  probabilities?: Record<string, number>; // emotion -> probability (categorical)
  temperature?: number; // Temperature scaling for categorical
  mu?: number[]; // Gaussian mean μ_s (VAD space)
  sigma?: number[][]; // Gaussian covariance Σ_s (VAD space)
  type: 'categorical' | 'gaussian';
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
  
  // Buffers for streaming inference (as per pseudocode)
  private alphaBuffer: number[][] = []; // Forward messages α_t(s)
  private backpointers: number[][] = []; // For Viterbi path
  private seglogBuffer: number[][][] = []; // Segment log-likelihoods L(i,j,s) [t][s][d]
  private logEmissionBuffer: number[][] = []; // log p(y_t | s)
  
  // Current state tracking
  private currentState: HSMMState;
  private stateHistory: HSMMState[] = [];
  
  // Fusion tracking
  private faceQuality: number = 0;
  private voiceQuality: number = 0;
  private fusionWeights: FusionWeights = { faceWeight: 0.5, voiceWeight: 0.5 };
  
  // Precomputed duration log-probabilities
  private logDurationCache: number[][] = []; // log p(d | s)

  constructor(config: HSMMConfig) {
    this.config = config;
    this.transitionMatrix = this.initializeTransitionMatrix();
    this.durationModels = this.initializeDurationModels();
    this.emissionModels = this.initializeEmissionModels();
    this.precomputeDurationLogProbs();
    
    // Start with a neutral state (Calmness is a good neutral starting point)
    const neutralStateIndex = this.config.emotionStates.findIndex(e => e === 'Calmness');
    this.currentState = {
      state: neutralStateIndex >= 0 ? neutralStateIndex : 0,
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
   * Initialize duration models (Poisson or Negative Binomial)
   */
  private initializeDurationModels(): DurationModel[] {
    return this.config.emotionStates.map((_, stateIndex) => {
      if (this.config.durationType === 'poisson') {
        return {
          state: stateIndex,
          lambda: 5.0, // Average duration of 5 frames
          type: 'poisson'
        };
      } else {
        return {
          state: stateIndex,
          k: 3.0, // Negative Binomial parameters
          p: 0.6,
          type: 'negative_binomial'
        };
      }
    });
  }

  /**
   * Initialize emission models (Categorical or Gaussian)
   */
  private initializeEmissionModels(): EmissionModel[] {
    return this.config.emotionStates.map((emotionState, stateIndex) => {
      if (this.config.emissionType === 'categorical') {
        // Create a more sophisticated probability distribution
        const probabilities: Record<string, number> = {};
        
        // Primary emotion gets highest probability
        probabilities[emotionState] = 0.6;
        
        // Related emotions get medium probability
        const relatedEmotions = this.getRelatedEmotions(emotionState);
        if (relatedEmotions.length > 0) {
          const relatedProb = 0.3 / relatedEmotions.length;
          relatedEmotions.forEach(emotion => {
            if (this.config.emotionStates.includes(emotion)) {
              probabilities[emotion] = relatedProb;
            }
          });
        }
        
        // All other emotions get low probability
        const remainingEmotions = this.config.emotionStates.filter(e => 
          e !== emotionState && !relatedEmotions.includes(e)
        );
        if (remainingEmotions.length > 0) {
          const remainingProb = 0.1 / remainingEmotions.length;
          remainingEmotions.forEach(emotion => {
            probabilities[emotion] = remainingProb;
          });
        }
        
        // Ensure probabilities sum to 1
        const totalProb = Object.values(probabilities).reduce((sum, p) => sum + p, 0);
        if (totalProb > 0) {
          Object.keys(probabilities).forEach(emotion => {
            probabilities[emotion] /= totalProb;
          });
        }
        
        return {
          state: stateIndex,
          probabilities,
          temperature: 1.0,
          type: 'categorical'
        };
      } else {
        return {
          state: stateIndex,
          mu: [0, 0, 0], // VAD space mean
          sigma: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], // Identity covariance
          type: 'gaussian'
        };
      }
    });
  }

  /**
   * Get related emotions for semantic grouping
   */
  private getRelatedEmotions(emotion: string): string[] {
    const emotionGroups: Record<string, string[]> = {
      'Joy': ['Amusement', 'Excitement', 'Ecstasy', 'Triumph', 'Satisfaction', 'Contentment'],
      'Sadness': ['Distress', 'Pain', 'Empathic Pain', 'Disappointment', 'Nostalgia'],
      'Anger': ['Contempt', 'Disgust'],
      'Fear': ['Anxiety', 'Horror', 'Doubt'],
      'Surprise (positive)': ['Awe', 'Interest', 'Realization'],
      'Surprise (negative)': ['Confusion', 'Embarrassment', 'Awkwardness'],
      'Love': ['Adoration', 'Romance', 'Empathic Pain', 'Sympathy'],
      'Calmness': ['Concentration', 'Contemplation', 'Relief'],
      'Pride': ['Admiration', 'Determination'],
      'Shame': ['Guilt', 'Embarrassment'],
      'Desire': ['Craving', 'Interest'],
      'Boredom': ['Tiredness'],
      'Admiration': ['Aesthetic Appreciation', 'Awe'],
      'Envy': ['Disappointment'],
      'Relief': ['Calmness', 'Satisfaction'],
      'Confusion': ['Doubt', 'Awkwardness'],
      'Excitement': ['Interest', 'Joy'],
      'Disgust': ['Contempt', 'Horror'],
      'Interest': ['Concentration'],
      'Pain': ['Distress', 'Empathic Pain'],
      'Satisfaction': ['Contentment', 'Relief'],
      'Triumph': ['Pride', 'Joy'],
      'Anxiety': ['Fear', 'Doubt'],
      'Embarrassment': ['Shame', 'Awkwardness'],
      'Realization': ['Interest', 'Surprise (positive)'],
      'Determination': ['Pride', 'Concentration'],
      'Nostalgia': ['Sadness', 'Love'],
      'Romance': ['Love', 'Desire'],
      'Awe': ['Admiration', 'Surprise (positive)'],
      'Guilt': ['Shame', 'Pain'],
      'Horror': ['Fear', 'Disgust'],
      'Ecstasy': ['Joy', 'Excitement'],
      'Disappointment': ['Sadness', 'Anger'],
      'Craving': ['Desire', 'Pain'],
      'Doubt': ['Confusion', 'Anxiety'],
      'Awkwardness': ['Embarrassment', 'Confusion'],
      'Concentration': ['Interest', 'Calmness'],
      'Contemplation': ['Concentration', 'Calmness'],
      'Empathic Pain': ['Pain', 'Sympathy'],
      'Entrancement': ['Interest', 'Awe'],
      'Tiredness': ['Boredom', 'Calmness'],
      'Aesthetic Appreciation': ['Admiration', 'Joy'],
      'Sympathy': ['Empathic Pain', 'Love'],
      'Contentment': ['Satisfaction', 'Calmness'],
      'Distress': ['Pain', 'Anxiety']
    };
    
    return emotionGroups[emotion] || [];
  }

  /**
   * Precompute duration log-probabilities for all states and durations
   */
  private precomputeDurationLogProbs(): void {
    const S = this.config.emotionStates.length;
    this.logDurationCache = Array(S).fill(0).map(() => Array(this.config.maxDuration + 1).fill(0) as number[]);
    
    for (let s = 0; s < S; s++) {
      const durationModel = this.durationModels[s];
      
      for (let d = 1; d <= this.config.maxDuration; d++) {
        if (durationModel.type === 'poisson' && durationModel.lambda) {
          // Poisson log-likelihood: log(λ^d * e^(-λ) / d!)
          const lambda = durationModel.lambda;
          const logFactorial = this.logFactorial(d);
          this.logDurationCache[s][d] = d * Math.log(lambda) - lambda - logFactorial;
        } else if (durationModel.type === 'negative_binomial' && durationModel.k && durationModel.p) {
          // Negative Binomial log-likelihood
          const k = durationModel.k;
          const p = durationModel.p;
          const logFactorial = this.logFactorial(d + k - 1) - this.logFactorial(k - 1) - this.logFactorial(d);
          this.logDurationCache[s][d] = logFactorial + k * Math.log(p) + d * Math.log(1 - p);
        }
      }
    }
  }

  /**
   * Compute log factorial using Stirling's approximation
   */
  private logFactorial(n: number): number {
    if (n <= 1) return 0;
    return n * Math.log(n) - n + 0.5 * Math.log(2 * Math.PI * n);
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
   * Compute emission log-likelihood for categorical model
   */
  private computeCategoricalEmissionLogLikelihood(state: number, fusedEmotions: EmotionData[]): number {
    const emissionModel = this.emissionModels[state];
    if (emissionModel.type !== 'categorical' || !emissionModel.probabilities) return -Infinity;
    
    let logLikelihood = 0;
    const temperature = emissionModel.temperature || 1.0;
    
    fusedEmotions.forEach(emotion => {
      const stateProb = emissionModel.probabilities![emotion.name] || 0.01;
      // Temperature scaling: p^(1/T)
      const scaledProb = Math.pow(stateProb, 1 / temperature);
      logLikelihood += emotion.score * Math.log(scaledProb + 1e-10);
    });
    
    return logLikelihood;
  }

  /**
   * Compute emission log-likelihood for Gaussian model (VAD space)
   */
  private computeGaussianEmissionLogLikelihood(state: number, vadVector: number[]): number {
    const emissionModel = this.emissionModels[state];
    if (emissionModel.type !== 'gaussian' || !emissionModel.mu || !emissionModel.sigma) return -Infinity;
    
    const mu = emissionModel.mu;
    const sigma = emissionModel.sigma;
    
    // Compute Mahalanobis distance: (x-μ)ᵀΣ⁻¹(x-μ)
    const diff = vadVector.map((x, i) => x - mu[i]);
    
    // For simplicity, assume diagonal covariance (can be extended to full covariance)
    let mahalanobis = 0;
    for (let i = 0; i < 3; i++) {
      mahalanobis += (diff[i] * diff[i]) / sigma[i][i];
    }
    
    // Log-likelihood: -0.5 * (log|Σ| + Mahalanobis + d*log(2π))
    const logDet = Math.log(sigma[0][0] * sigma[1][1] * sigma[2][2]);
    return -0.5 * (logDet + mahalanobis + 3 * Math.log(2 * Math.PI));
  }

  /**
   * Update emission log-likelihoods for current frame
   */
  private updateEmissionLogLikelihoods(t: number, fusedEmotions: EmotionData[], kalmanResult: KalmanEmotionResult): void {
    const S = this.config.emotionStates.length;
    
    if (!this.logEmissionBuffer[t]) {
      this.logEmissionBuffer[t] = Array(S).fill(-Infinity);
    }
    
    for (let s = 0; s < S; s++) {
      if (this.config.emissionType === 'categorical') {
        this.logEmissionBuffer[t][s] = this.computeCategoricalEmissionLogLikelihood(s, fusedEmotions);
      } else {
        // Extract VAD vector from Kalman result (placeholder - you'd need to implement this)
        const vadVector = [0, 0, 0]; // Placeholder VAD values
        this.logEmissionBuffer[t][s] = this.computeGaussianEmissionLogLikelihood(s, vadVector);
      }
    }
  }

  /**
   * Update segment log-likelihood cache (cumulative sums)
   */
  private updateSegmentLogLikelihoods(t: number): void {
    const S = this.config.emotionStates.length;
    
    if (!this.seglogBuffer[t]) {
      this.seglogBuffer[t] = Array(S).fill(0).map(() => Array(this.config.maxDuration + 1).fill(0) as number[]);
    }
    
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
   * Forward recursion for HSMM (as per pseudocode)
   */
  private forwardRecursion(t: number): number[] {
    const S = this.config.emotionStates.length;
    const alpha = Array(S).fill(-Infinity);
    
    // For each possible current state
    for (let s = 0; s < S; s++) {
      const scores: number[] = [];
      
      // Consider all possible durations
      for (let d = 1; d <= Math.min(this.config.maxDuration, t + 1); d++) {
        if (t - d + 1 < 0) continue;
        
        // Duration log-likelihood
        const durationLL = this.logDurationCache[s][d];
        
        // Segment log-likelihood
        const segmentLL = this.seglogBuffer[t]?.[s]?.[d] || -Infinity;
        
        // Previous state contributions (no self-transitions)
        const prevStates: number[] = [];
        for (let sPrev = 0; sPrev < S; sPrev++) {
          if (sPrev === s) continue; // No self-transitions
          
          const prevAlpha = t - d >= 0 ? this.alphaBuffer[t - d]?.[sPrev] || -Infinity : 0;
          const transitionLL = Math.log(this.transitionMatrix[sPrev][s] + 1e-10);
          
          prevStates.push(prevAlpha + transitionLL);
        }
        
        const prevStateLL = this.logSumExp(prevStates);
        const totalLL = durationLL + segmentLL + prevStateLL;
        
        scores.push(totalLL);
      }
      
      // Combine all duration hypotheses
      alpha[s] = this.logSumExp(scores);
    }
    
    return alpha;
  }

  /**
   * Update HSMM with new Kalman filter results (streaming inference)
   */
  update(faceEmotions: EmotionData[], voiceEmotions: EmotionData[], kalmanResult: KalmanEmotionResult): HSMMResult {
    const timestamp = Date.now();
    
    // Fuse emotions from both modalities
    const fusedEmotions = this.fuseEmotions(faceEmotions, voiceEmotions);
    
    const t = this.alphaBuffer.length;
    
    // 1. Update emission log-likelihoods
    this.updateEmissionLogLikelihoods(t, fusedEmotions, kalmanResult);
    
    // 2. Update segment log-likelihood cache
    this.updateSegmentLogLikelihoods(t);
    
    // 3. Forward recursion
    const alpha = this.forwardRecursion(t);
    this.alphaBuffer.push(alpha);
    
    // 4. Output state after look-ahead (fixed-lag smoothing)
    if (t >= this.config.lookAhead) {
      const decisionTime = t - this.config.lookAhead;
      const decisionAlpha = this.alphaBuffer[decisionTime];
      
      if (decisionAlpha) {
        // Find MAP state with safety checks
        const maxAlpha = Math.max(...decisionAlpha);
        
        // If all alphas are -Infinity, use uniform distribution
        if (maxAlpha === -Infinity) {
          const uniformState = Math.floor(Math.random() * this.config.emotionStates.length);
          this.currentState = {
            state: uniformState,
            stateProbability: 1.0 / this.config.emotionStates.length,
            duration: this.currentState.state === uniformState ? this.currentState.duration + 1 : 1,
            covarianceTrace: 1.0,
            timestamp
          };
        } else {
          const mapState = decisionAlpha.indexOf(maxAlpha);
          
          // Compute state probability with temperature scaling
          const scaledAlpha = decisionAlpha.map(a => a / this.config.temperature);
          const maxScaled = Math.max(...scaledAlpha);
          const expAlpha = scaledAlpha.map(a => Math.exp(a - maxScaled));
          const sumExp = expAlpha.reduce((sum, exp) => sum + exp, 0);
                    const stateProbability = sumExp > 0 ? expAlpha[mapState] / sumExp : 1.0 / this.config.emotionStates.length;
          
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
        }
        
        // Add to history
        this.stateHistory.push({ ...this.currentState });
        
        // Keep only recent history
        if (this.stateHistory.length > 100) {
          this.stateHistory.shift();
        }
      }
    }
    
    // Keep buffer size manageable
    if (this.alphaBuffer.length > this.config.maxDuration + this.config.lookAhead) {
      this.alphaBuffer.shift();
      this.seglogBuffer.shift();
      this.logEmissionBuffer.shift();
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
    this.alphaBuffer = [];
    this.backpointers = [];
    this.seglogBuffer = [];
    this.logEmissionBuffer = [];
    this.stateHistory = [];
    
    // Start with a neutral state (Calmness is a good neutral starting point)
    const neutralStateIndex = this.config.emotionStates.findIndex(e => e === 'Calmness');
    this.currentState = {
      state: neutralStateIndex >= 0 ? neutralStateIndex : 0,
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