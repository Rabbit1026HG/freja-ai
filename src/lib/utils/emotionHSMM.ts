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
  private transitionLog: number[][]; // Log transition matrix (no self-transitions)
  private durationModels: DurationModel[];
  private emissionModels: EmissionModel[];
  private hazardByState: number[][]; // hazardByState[d-1][s] = h_s(d)
  
  // True HSMM buffers for explicit duration recursion
  private alphaSD: number[][] = []; // Forward messages α_t(s,d): S x (D_max+1)
  private logEmissionBuffer: number[][] = []; // log p(y_t | s)
  
  // Current state tracking
  private currentState: HSMMState;
  private stateHistory: HSMMState[] = [];
  
  // Fusion tracking
  private faceQuality: number = 0;
  private voiceQuality: number = 0;
  private fusionWeights: FusionWeights = { faceWeight: 0.5, voiceWeight: 0.5 };

  constructor(config: HSMMConfig) {
    this.config = config;
    this.transitionLog = this.initializeTransitionLog();
    this.durationModels = this.initializeDurationModels();
    this.emissionModels = this.initializeEmissionModels();
    this.hazardByState = this.initializeHazardByState();
    this.initializeAlphaSD();
    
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
   * Initialize log transition matrix (no self-transitions)
   */
  private initializeTransitionLog(): number[][] {
    const S = this.config.emotionStates.length;
    const matrix = Array(S).fill(0).map(() => Array(S).fill(0));
    
    // Uniform transitions (excluding self-transitions)
    const uniformLogProb = Math.log(1.0 / (S - 1));
    for (let i = 0; i < S; i++) {
      for (let j = 0; j < S; j++) {
        if (i !== j) {
          matrix[i][j] = uniformLogProb;
        } else {
          matrix[i][j] = -Infinity; // No self-transitions
        }
      }
    }
    
    return matrix;
  }

  /**
   * Initialize hazard function h_s(d) for each state and duration
   */
  private initializeHazardByState(): number[][] {
    const S = this.config.emotionStates.length;
    const D = this.config.maxDuration;
    const hazard = Array(D).fill(0).map(() => Array(S).fill(0) as number[]);
    
    // Use default hazard: increasing probability of state change with duration
    // In a real implementation, you would load this from the config file
    for (let d = 1; d <= D; d++) {
      for (let s = 0; s < S; s++) {
        // Simple hazard: h_s(d) = min(0.1 + 0.01 * d, 0.9)
        hazard[d - 1][s] = Math.min(0.1 + 0.01 * d, 0.9);
      }
    }
    
    return hazard;
  }

  /**
   * Initialize alphaSD buffer for explicit duration recursion
   */
  private initializeAlphaSD(): void {
    const S = this.config.emotionStates.length;
    const D = this.config.maxDuration;
    
    // Initialize α_0(s,1) = 1/S for all states
    this.alphaSD = Array(S).fill(0).map(() => Array(D + 1).fill(0) as number[]);
    for (let s = 0; s < S; s++) {
      this.alphaSD[s][1] = 1.0 / S;
    }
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
   * True HSMM forward recursion with explicit duration
   */
  private forwardExplicitDuration(emissionProbs_t: number[]): void {
    const S = this.config.emotionStates.length;
    const D = this.config.maxDuration;

    const next: number[][] = Array.from({ length: S }, () => Array(D + 1).fill(0));

    for (let s = 0; s < S; s++) {
      // 1) CONTINUE same state s: extend run-length d->d+1 with survival (1 - h_s(d))
      for (let d = 1; d <= D - 1; d++) {
        const survive = 1 - this.hazardByState[d - 1][s];
        next[s][d + 1] += this.alphaSD[s][d] * survive * emissionProbs_t[s];
      }

      // 2) ENTER state s with duration d=1: sum over all prev states k≠s that *ended* at t-1
      // "Ended at t-1" means hazard fired at their run-length
      let inflow = 0;
      for (let k = 0; k < S; k++) {
        if (k !== s) {
          for (let dk = 1; dk <= D; dk++) {
            const hazard_k = this.hazardByState[dk - 1][k];
            inflow += this.alphaSD[k][dk] * hazard_k * Math.exp(this.transitionLog[k][s]);
          }
        }
      }
      next[s][1] += inflow * emissionProbs_t[s];
    }

    // Normalize & rotate buffers
    const Z = next.flat().reduce((a, b) => a + b, 0) || 1;
    for (let s = 0; s < S; s++) {
      for (let d = 1; d <= D; d++) {
        next[s][d] /= Z;
      }
    }
    this.alphaSD = next;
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
   * Compute emission probabilities for categorical model with modal confidence weighting
   */
  private computeCategoricalEmissionProbs(
    state: number, 
    faceEmotions: EmotionData[], 
    voiceEmotions: EmotionData[]
  ): number {
    const emissionModel = this.emissionModels[state];
    if (emissionModel.type !== 'categorical' || !emissionModel.probabilities) return 0.01;
    
    const weights = this.fusionWeights;
    const temperature = emissionModel.temperature || 1.0;
    
    // Check for voice activity (VAD)
    const hasVoiceActivity = voiceEmotions.length > 0 && voiceEmotions.some(e => e.score > 0.1);
    
    // Get all unique emotion labels
    const allEmotions = new Set([
      ...faceEmotions.map(e => e.name),
      ...voiceEmotions.map(e => e.name)
    ]);
    
    let emissionProb = 0;
    
    // Calculate emission probability using modal confidence weighting
    allEmotions.forEach(emotionName => {
      const faceScore = faceEmotions.find(e => e.name === emotionName)?.score || 0;
      const voiceScore = voiceEmotions.find(e => e.name === emotionName)?.score || 0;
      
      // Apply modal confidence weighting with VAD degradation
      let blendedScore: number;
      if (hasVoiceActivity) {
        // Use computed weights for fusion when voice activity is present
        blendedScore = weights.faceWeight * faceScore + weights.voiceWeight * voiceScore;
      } else {
        // Degrade to face-only when VAD is low
        blendedScore = faceScore;
      }
      
      const stateProb = emissionModel.probabilities![emotionName] || 0.01;
      // Temperature scaling: p^(1/T)
      const scaledProb = Math.pow(stateProb, 1 / temperature);
      emissionProb += blendedScore * scaledProb;
    });
    
    return Math.max(emissionProb, 0.01); // Ensure non-zero probability
  }

  /**
   * Compute emission probabilities for Gaussian model (VAD space)
   */
  private computeGaussianEmissionProbs(state: number, vadVector: number[]): number {
    const emissionModel = this.emissionModels[state];
    if (emissionModel.type !== 'gaussian' || !emissionModel.mu || !emissionModel.sigma) return 0.01;
    
    const mu = emissionModel.mu;
    const sigma = emissionModel.sigma;
    
    // Compute Mahalanobis distance: (x-μ)ᵀΣ⁻¹(x-μ)
    const diff = vadVector.map((x, i) => x - mu[i]);
    
    // For simplicity, assume diagonal covariance (can be extended to full covariance)
    let mahalanobis = 0;
    for (let i = 0; i < 3; i++) {
      mahalanobis += (diff[i] * diff[i]) / sigma[i][i];
    }
    
    // Gaussian probability: exp(-0.5 * Mahalanobis) / sqrt((2π)^d * |Σ|)
    const logDet = Math.log(sigma[0][0] * sigma[1][1] * sigma[2][2]);
    const logProb = -0.5 * (mahalanobis + 3 * Math.log(2 * Math.PI) + logDet);
    
    return Math.max(Math.exp(logProb), 0.01); // Ensure non-zero probability
  }

  /**
   * Get current state probability p_t(s) = Σ_d α_t(s, d)
   */
  private getCurrentStateProbs(): number[] {
    const S = this.config.emotionStates.length;
    const D = this.config.maxDuration;
    const stateProbs = Array(S).fill(0);
    
    for (let s = 0; s < S; s++) {
      for (let d = 1; d <= D; d++) {
        stateProbs[s] += this.alphaSD[s][d];
      }
    }
    
    return stateProbs;
  }

  /**
   * Get duration for current state (argmax_d α_{t-K}(s*, d) with fixed lag K)
   */
  private getCurrentDuration(state: number): number {
    const D = this.config.maxDuration;
    let maxProb = 0;
    let maxDuration = 1;
    
    for (let d = 1; d <= D; d++) {
      if (this.alphaSD[state][d] > maxProb) {
        maxProb = this.alphaSD[state][d];
        maxDuration = d;
      }
    }
    
    return maxDuration;
  }

  /**
   * Update HSMM with new Kalman filter results (streaming inference)
   */
  update(faceEmotions: EmotionData[], voiceEmotions: EmotionData[], kalmanResult: KalmanEmotionResult): HSMMResult {
    const timestamp = Date.now();
    
    // Compute fusion weights first (needed for emission calculation)
    this.computeFusionWeights(faceEmotions, voiceEmotions);
    
    // Compute emission probabilities for current frame
    const S = this.config.emotionStates.length;
    const emissionProbs = Array(S).fill(0);
    
    for (let s = 0; s < S; s++) {
      if (this.config.emissionType === 'categorical') {
        emissionProbs[s] = this.computeCategoricalEmissionProbs(s, faceEmotions, voiceEmotions);
      } else {
        // Extract VAD vector from Kalman result (placeholder - you'd need to implement this)
        const vadVector = [0, 0, 0]; // Placeholder VAD values
        emissionProbs[s] = this.computeGaussianEmissionProbs(s, vadVector);
      }
    }
    
    // True HSMM forward recursion with explicit duration
    this.forwardExplicitDuration(emissionProbs);
    
    // Get current state probabilities
    const stateProbs = this.getCurrentStateProbs();
    
    // Find MAP state
    const maxProb = Math.max(...stateProbs);
    const mapState = stateProbs.indexOf(maxProb);
    
    // Compute state probability with temperature scaling
    const scaledProbs = stateProbs.map(p => p / this.config.temperature);
    const maxScaled = Math.max(...scaledProbs);
    const expProbs = scaledProbs.map(p => Math.exp(p - maxScaled));
    const sumExp = expProbs.reduce((sum, exp) => sum + exp, 0);
    const stateProbability = sumExp > 0 ? expProbs[mapState] / sumExp : 1.0 / S;
    
    // Get duration for current state
    const duration = this.getCurrentDuration(mapState);
    
    // Compute covariance trace (uncertainty measure)
    const covarianceTrace = this.computeCovarianceTrace(stateProbs);
    
    // Update current state
    this.currentState = {
      state: mapState,
      stateProbability,
      duration,
      covarianceTrace,
      timestamp
    };
    
    // Add to history
    this.stateHistory.push({ ...this.currentState });
    
    // Keep only recent history
    if (this.stateHistory.length > 100) {
      this.stateHistory.shift();
    }
    
    return {
      currentState: this.currentState,
      stateHistory: [...this.stateHistory],
      transitionMatrix: this.transitionLog.map(row => row.map(logProb => Math.exp(logProb))),
      durationModels: this.durationModels,
      emissionModels: this.emissionModels
    };
  }

  /**
   * Compute covariance trace as uncertainty measure
   */
  private computeCovarianceTrace(stateProbs: number[]): number {
    // Normalize probabilities
    const sumProbs = stateProbs.reduce((sum, p) => sum + p, 0);
    const normalizedProbs = stateProbs.map(p => p / sumProbs);
    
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
      transitionMatrix: this.transitionLog.map(row => row.map(logProb => Math.exp(logProb))),
      durationModels: this.durationModels,
      emissionModels: this.emissionModels
    };
  }

  /**
   * Reset HSMM state
   */
  reset(): void {
    this.initializeAlphaSD();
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