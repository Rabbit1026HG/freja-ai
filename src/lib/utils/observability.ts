import { FusionResult } from '@/fusion/kalman_hsmm';

// Prometheus-style metrics
export interface EmotionMetrics {
  // Counters
  stateSwitchesTotal: number;
  fallbackActivationsTotal: number;
  
  // Gauges
  currentStateProbability: number;
  kalmanCovarianceTrace: number;
  fusionFaceWeight: number;
  fusionVoiceWeight: number;
  
  // Histograms (simplified as averages)
  averageLatencyMs: number;
  averageUncertainty: number;
  
  // Timestamps
  lastUpdate: number;
  lastStateSwitch: number;
}

// Guardrails configuration
export interface GuardrailConfig {
  COV_TRACE_MAX: number;
  MAX_STATE_SWITCHES_PER_10S: number;
  FALLBACK_DURATION_MS: number;
  UNCERTAINTY_THRESHOLD: number;
}

// Default guardrail configuration
export const DEFAULT_GUARDRAIL_CONFIG: GuardrailConfig = {
  COV_TRACE_MAX: 2.0,
  MAX_STATE_SWITCHES_PER_10S: 4,
  FALLBACK_DURATION_MS: 5000,
  UNCERTAINTY_THRESHOLD: 0.8
};

// EMA (Exponential Moving Average) for fallback state
export interface EMAState {
  emotion: string;
  probability: number;
  duration: number;
  timestamp: number;
  alpha: number; // EMA smoothing factor
}

export class EmotionObservability {
  private metrics: EmotionMetrics;
  private config: GuardrailConfig;
  private stateSwitchHistory: number[] = []; // Timestamps of state switches
  private fallbackState: EMAState | null = null;
  private isFallbackActive: boolean = false;
  private fallbackStartTime: number = 0;
  private previousState: string = '';

  constructor(config: GuardrailConfig = DEFAULT_GUARDRAIL_CONFIG) {
    this.config = config;
    this.metrics = {
      stateSwitchesTotal: 0,
      fallbackActivationsTotal: 0,
      currentStateProbability: 0,
      kalmanCovarianceTrace: 0,
      fusionFaceWeight: 0.5,
      fusionVoiceWeight: 0.5,
      averageLatencyMs: 0,
      averageUncertainty: 0,
      lastUpdate: Date.now(),
      lastStateSwitch: 0
    };
  }

  /**
   * Update metrics with new fusion results
   */
  updateMetrics(
    fusionResult: FusionResult | null,
    latencyMs: number = 0
  ): void {
    const now = Date.now();
    
    // Update basic metrics
    this.metrics.lastUpdate = now;
    this.metrics.averageLatencyMs = this.updateEMA(this.metrics.averageLatencyMs, latencyMs, 0.1);
    
    if (fusionResult) {
      const { state, fusionWeights, kalmanResult } = fusionResult;
      this.metrics.currentStateProbability = state.probability;
      this.metrics.averageUncertainty = this.updateEMA(this.metrics.averageUncertainty, state.uncertainty, 0.1);
      this.metrics.kalmanCovarianceTrace = this.calculateCovarianceTrace(kalmanResult.covariance);
      this.metrics.fusionFaceWeight = fusionWeights.faceWeight;
      this.metrics.fusionVoiceWeight = fusionWeights.voiceWeight;
      
      // Track state switches
      if (this.previousState !== '' && this.previousState !== state.emotion) {
        this.metrics.stateSwitchesTotal++;
        this.metrics.lastStateSwitch = now;
        this.stateSwitchHistory.push(now);
        
        // Keep only recent state switches (last 10 seconds)
        this.stateSwitchHistory = this.stateSwitchHistory.filter(
          timestamp => now - timestamp < 10000
        );
      }
      this.previousState = state.emotion;
    }
  }

  /**
   * Check if fallback should be activated
   */
  shouldActivateFallback(): boolean {
    const now = Date.now();
    
    // Check if fallback is already active
    if (this.isFallbackActive) {
      if (now - this.fallbackStartTime > this.config.FALLBACK_DURATION_MS) {
        this.isFallbackActive = false;
        return false;
      }
      return true;
    }
    
    // Check covariance trace threshold
    if (this.metrics.kalmanCovarianceTrace > this.config.COV_TRACE_MAX) {
      this.activateFallback();
      return true;
    }
    
    // Check state switch frequency
    const recentSwitches = this.stateSwitchHistory.filter(
      timestamp => now - timestamp < 10000
    ).length;
    
    if (recentSwitches > this.config.MAX_STATE_SWITCHES_PER_10S) {
      this.activateFallback();
      return true;
    }
    
    // Check uncertainty threshold
    if (this.metrics.averageUncertainty > this.config.UNCERTAINTY_THRESHOLD) {
      this.activateFallback();
      return true;
    }
    
    return false;
  }

  /**
   * Activate fallback mode
   */
  private activateFallback(): void {
    this.isFallbackActive = true;
    this.fallbackStartTime = Date.now();
    this.metrics.fallbackActivationsTotal++;
  }

  /**
   * Get fallback state (EMA of previous stable states)
   */
  getFallbackState(): EMAState | null {
    return this.fallbackState;
  }

  /**
   * Update fallback state with current stable state
   */
  updateFallbackState(fusionResult: FusionResult | null): void {
    if (!fusionResult || !this.isStateStable(fusionResult)) {
      return;
    }
    
    const { state } = fusionResult;
    
    if (!this.fallbackState) {
      // Initialize fallback state
      this.fallbackState = {
        emotion: state.emotion,
        probability: state.probability,
        duration: state.duration,
        timestamp: Date.now(),
        alpha: 0.1 // Conservative smoothing
      };
    } else {
      // Update EMA
      this.fallbackState.emotion = state.emotion;
      this.fallbackState.probability = this.updateEMA(
        this.fallbackState.probability,
        state.probability,
        this.fallbackState.alpha
      );
      this.fallbackState.duration = this.updateEMA(
        this.fallbackState.duration,
        state.duration,
        this.fallbackState.alpha
      );
      this.fallbackState.timestamp = Date.now();
    }
  }

  /**
   * Check if current state is stable enough for fallback
   */
  private isStateStable(fusionResult: FusionResult): boolean {
    const { state } = fusionResult;
    return state.isStable && state.probability > 0.7;
  }

  /**
   * Calculate covariance trace from Kalman covariance matrix
   */
  private calculateCovarianceTrace(covariance: number[][]): number {
    if (!covariance || covariance.length === 0) return 0;
    
    let trace = 0;
    for (let i = 0; i < Math.min(covariance.length, covariance[0].length); i++) {
      trace += covariance[i][i] || 0;
    }
    return trace;
  }

  /**
   * Update Exponential Moving Average
   */
  private updateEMA(currentEMA: number, newValue: number, alpha: number): number {
    return alpha * newValue + (1 - alpha) * currentEMA;
  }

  /**
   * Get current metrics
   */
  getMetrics(): EmotionMetrics {
    return { ...this.metrics };
  }

  /**
   * Get metrics in Prometheus format
   */
  getPrometheusMetrics(): string {
    const lines: string[] = [];
    
    // Counters
    lines.push(`# HELP emotion_state_switches_total Total number of emotion state switches`);
    lines.push(`# TYPE emotion_state_switches_total counter`);
    lines.push(`emotion_state_switches_total ${this.metrics.stateSwitchesTotal}`);
    
    lines.push(`# HELP emotion_fallback_activations_total Total number of fallback activations`);
    lines.push(`# TYPE emotion_fallback_activations_total counter`);
    lines.push(`emotion_fallback_activations_total ${this.metrics.fallbackActivationsTotal}`);
    
    // Gauges
    lines.push(`# HELP emotion_state_probability Current emotion state probability`);
    lines.push(`# TYPE emotion_state_probability gauge`);
    lines.push(`emotion_state_probability ${this.metrics.currentStateProbability}`);
    
    lines.push(`# HELP emotion_kalman_covariance_trace Kalman filter covariance trace`);
    lines.push(`# TYPE emotion_kalman_covariance_trace gauge`);
    lines.push(`emotion_kalman_covariance_trace ${this.metrics.kalmanCovarianceTrace}`);
    
    lines.push(`# HELP emotion_fusion_face_weight Face modality fusion weight`);
    lines.push(`# TYPE emotion_fusion_face_weight gauge`);
    lines.push(`emotion_fusion_face_weight ${this.metrics.fusionFaceWeight}`);
    
    lines.push(`# HELP emotion_fusion_voice_weight Voice modality fusion weight`);
    lines.push(`# TYPE emotion_fusion_voice_weight gauge`);
    lines.push(`emotion_fusion_voice_weight ${this.metrics.fusionVoiceWeight}`);
    
    lines.push(`# HELP emotion_average_latency_ms Average processing latency in milliseconds`);
    lines.push(`# TYPE emotion_average_latency_ms gauge`);
    lines.push(`emotion_average_latency_ms ${this.metrics.averageLatencyMs}`);
    
    lines.push(`# HELP emotion_average_uncertainty Average uncertainty measure`);
    lines.push(`# TYPE emotion_average_uncertainty gauge`);
    lines.push(`emotion_average_uncertainty ${this.metrics.averageUncertainty}`);
    
    return lines.join('\n');
  }

  /**
   * Reset metrics (useful for testing)
   */
  reset(): void {
    this.metrics = {
      stateSwitchesTotal: 0,
      fallbackActivationsTotal: 0,
      currentStateProbability: 0,
      kalmanCovarianceTrace: 0,
      fusionFaceWeight: 0.5,
      fusionVoiceWeight: 0.5,
      averageLatencyMs: 0,
      averageUncertainty: 0,
      lastUpdate: Date.now(),
      lastStateSwitch: 0
    };
    this.stateSwitchHistory = [];
    this.fallbackState = null;
    this.isFallbackActive = false;
    this.fallbackStartTime = 0;
    this.previousState = '';
  }
}

// Global observability instance
export const emotionObservability = new EmotionObservability();

// Utility functions for easy access
export function updateEmotionMetrics(
  fusionResult: FusionResult | null,
  latencyMs: number = 0
): void {
  emotionObservability.updateMetrics(fusionResult, latencyMs);
}

export function shouldUseFallback(): boolean {
  return emotionObservability.shouldActivateFallback();
}

export function getFallbackState(): EMAState | null {
  return emotionObservability.getFallbackState();
}

export function getEmotionMetrics(): EmotionMetrics {
  return emotionObservability.getMetrics();
}

export function getPrometheusMetrics(): string {
  return emotionObservability.getPrometheusMetrics();
} 