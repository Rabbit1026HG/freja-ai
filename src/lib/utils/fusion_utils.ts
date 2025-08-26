import { FusionResult } from '@/fusion/kalman_hsmm';

interface TTSStyle {
  voice: string;
  speed: number;
  pitch: number;
  volume: number;
}

// TTS Style mapping based on emotions
const EMOTION_TO_TTS_STYLE: Record<string, TTSStyle> = {
  'Joy': {
    voice: 'cheerful',
    speed: 1.1,
    pitch: 1.2,
    volume: 1.1
  },
  'Sadness': {
    voice: 'melancholic',
    speed: 0.9,
    pitch: 0.8,
    volume: 0.9
  },
  'Anger': {
    voice: 'intense',
    speed: 1.2,
    pitch: 1.3,
    volume: 1.3
  },
  'Fear': {
    voice: 'nervous',
    speed: 1.1,
    pitch: 1.1,
    volume: 0.8
  },
  'Surprise': {
    voice: 'excited',
    speed: 1.3,
    pitch: 1.4,
    volume: 1.2
  },
  'Disgust': {
    voice: 'disdainful',
    speed: 0.8,
    pitch: 0.9,
    volume: 0.9
  },
  'Contempt': {
    voice: 'sarcastic',
    speed: 0.9,
    pitch: 0.8,
    volume: 0.8
  },
  'Neutral': {
    voice: 'calm',
    speed: 1.0,
    pitch: 1.0,
    volume: 1.0
  },
  'Calmness': {
    voice: 'serene',
    speed: 0.95,
    pitch: 0.95,
    volume: 0.95
  },
  'Excitement': {
    voice: 'enthusiastic',
    speed: 1.2,
    pitch: 1.2,
    volume: 1.1
  },
  'Love': {
    voice: 'warm',
    speed: 0.9,
    pitch: 1.1,
    volume: 1.0
  },
  'Pain': {
    voice: 'pained',
    speed: 0.8,
    pitch: 0.7,
    volume: 0.8
  },
  'Pride': {
    voice: 'confident',
    speed: 1.0,
    pitch: 1.1,
    volume: 1.1
  },
  'Shame': {
    voice: 'subdued',
    speed: 0.8,
    pitch: 0.8,
    volume: 0.7
  },
  'Triumph': {
    voice: 'victorious',
    speed: 1.1,
    pitch: 1.2,
    volume: 1.2
  }
};

// Default TTS style
const DEFAULT_TTS_STYLE: TTSSettings = {
  voice: 'neutral',
  speed: 1.0,
  pitch: 1.0,
  volume: 1.0,
  metadata: {
    emotion: 'Neutral',
    confidence: 0.0,
    stability: false,
    duration: 0,
    uncertainty: 0.0
  }
};

export interface TTSSettings extends TTSStyle {
  metadata: {
    emotion: string;
    confidence: number;
    stability: boolean;
    duration: number;
    uncertainty: number;
  };
}

/**
 * Build TTS settings based on fusion engine results
 */
export function buildTTSSettings(fusionResult: FusionResult | null): TTSSettings {
  if (!fusionResult) {
    return DEFAULT_TTS_STYLE;
  }

  const { state } = fusionResult;
  const baseStyle = EMOTION_TO_TTS_STYLE[state.emotion] || DEFAULT_TTS_STYLE;
  
  // Adjust based on probability and stability
  const confidenceMultiplier = Math.min(state.probability * 1.5, 1.0);
  const stabilityMultiplier = state.isStable ? 1.1 : 0.9;
  
  return {
    ...baseStyle,
    speed: baseStyle.speed * stabilityMultiplier,
    pitch: baseStyle.pitch * confidenceMultiplier,
    volume: baseStyle.volume * confidenceMultiplier,
    // Add emotion-specific metadata
    metadata: {
      emotion: state.emotion,
      confidence: state.probability,
      stability: state.isStable,
      duration: state.duration,
      uncertainty: state.uncertainty
    }
  };
}

/**
 * Build system prompt with emotion context
 */
export function buildSystemPrompt(
  basePrompt: string,
  fusionResult: FusionResult | null,
  includeEmotionContext: boolean = true
): string {
  if (!fusionResult || !includeEmotionContext) {
    return basePrompt;
  }

  const { state, fusionWeights } = fusionResult;
  
  // Emotion context for the AI
  const emotionContext = `
Current User Emotion: ${state.emotion} (${(state.probability * 100).toFixed(1)}% confidence)
Emotion Stability: ${state.isStable ? 'Stable' : 'Unstable'} (${state.duration} frames)
Modal Fusion: Face ${(fusionWeights.faceWeight * 100).toFixed(0)}% | Voice ${(fusionWeights.voiceWeight * 100).toFixed(0)}%

Respond appropriately to the user's emotional state. If they appear ${state.emotion.toLowerCase()}, adjust your tone and responses accordingly.
`;

  return `${basePrompt}\n\n${emotionContext}`;
}

/**
 * Get emotion-based conversation suggestions
 */
export function getEmotionSuggestions(fusionResult: FusionResult | null): string[] {
  if (!fusionResult) {
    return [];
  }

  const { state } = fusionResult;
  const suggestions: Record<string, string[]> = {
    'Joy': [
      "Share their enthusiasm",
      "Ask about what's making them happy",
      "Use positive and uplifting language"
    ],
    'Sadness': [
      "Show empathy and understanding",
      "Offer gentle support",
      "Ask if they'd like to talk about it"
    ],
    'Anger': [
      "Stay calm and composed",
      "Acknowledge their feelings",
      "Help them find constructive solutions"
    ],
    'Fear': [
      "Provide reassurance",
      "Ask what's concerning them",
      "Offer to help address their concerns"
    ],
    'Surprise': [
      "Share in their excitement",
      "Ask for more details",
      "Express genuine interest"
    ],
    'Neutral': [
      "Maintain a balanced conversation",
      "Ask open-ended questions",
      "Explore topics of interest"
    ],
    'Calmness': [
      "Match their relaxed tone",
      "Engage in thoughtful discussion",
      "Respect their peaceful state"
    ]
  };

  return suggestions[state.emotion] || [
    "Respond naturally to their emotional state",
    "Maintain appropriate empathy and engagement"
  ];
}

/**
 * Get emotion intensity level
 */
export function getEmotionIntensity(fusionResult: FusionResult | null): 'low' | 'medium' | 'high' {
  if (!fusionResult) {
    return 'low';
  }

  const { state } = fusionResult;
  const intensity = state.probability * (state.isStable ? 1.2 : 0.8);
  
  if (intensity > 0.7) return 'high';
  if (intensity > 0.4) return 'medium';
  return 'low';
}

/**
 * Check if emotion change is significant
 */
export function isSignificantEmotionChange(
  previousResult: FusionResult | null,
  currentResult: FusionResult | null,
  threshold: number = 0.3
): boolean {
  if (!previousResult || !currentResult) {
    return false;
  }

  const emotionChanged = previousResult.state.emotion !== currentResult.state.emotion;
  const probabilityChange = Math.abs(
    previousResult.state.probability - currentResult.state.probability
  );

  return emotionChanged || probabilityChange > threshold;
} 