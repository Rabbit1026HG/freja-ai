import React from 'react';
import { FusionResult } from '@/fusion/kalman_hsmm';

interface FusionEmotionDisplayProps {
  result: FusionResult | null;
  className?: string;
}

export function FusionEmotionDisplay({ result, className = "" }: FusionEmotionDisplayProps) {
  console.log('Fusion result',result);
  if (!result) {
    return (
      <div className={`bg-gray-800 text-white p-4 rounded-lg ${className}`}>
        <h3 className="text-lg font-semibold mb-2">Phase-1 Fusion Engine</h3>
        <p className="text-gray-400">Waiting for emotion data...</p>
      </div>
    );
  }

  const { state, fusionWeights, kalmanResult } = result;

  // Color mapping for emotions
  const getEmotionColor = (emotion: string) => {
    const colors: Record<string, string> = {
      'Joy': 'bg-yellow-500',
      'Sadness': 'bg-blue-500',
      'Anger': 'bg-red-500',
      'Fear': 'bg-purple-500',
      'Surprise': 'bg-orange-500',
      'Disgust': 'bg-green-500',
      'Contempt': 'bg-gray-500',
      'Neutral': 'bg-gray-400',
      'Calmness': 'bg-cyan-500',
      'Excitement': 'bg-pink-500',
      'Love': 'bg-rose-500',
      'Pain': 'bg-red-600',
      'Pride': 'bg-amber-500',
      'Shame': 'bg-indigo-500',
      'Triumph': 'bg-emerald-500'
    };
    return colors[emotion] || 'bg-gray-500';
  };

  return (
    <div className={`bg-gray-800 text-white p-4 rounded-lg ${className}`}>
      <h3 className="text-lg font-semibold mb-4">Phase-1 Fusion Engine</h3>
      
      {/* Current State */}
      <div className="mb-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm font-medium">Current Emotion:</span>
          <div className={`px-3 py-1 rounded-full text-sm font-bold ${getEmotionColor(state.emotion)}`}>
            {state.emotion}
          </div>
        </div>
        
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="text-gray-400">Probability:</span>
            <span className="ml-2 font-medium">{(state.probability * 100).toFixed(1)}%</span>
          </div>
          <div>
            <span className="text-gray-400">Duration:</span>
            <span className="ml-2 font-medium">{state.duration} frames</span>
          </div>
          <div>
            <span className="text-gray-400">Uncertainty:</span>
            <span className="ml-2 font-medium">{state.uncertainty.toFixed(3)}</span>
          </div>
          <div>
            <span className="text-gray-400">Stable:</span>
            <span className={`ml-2 font-medium ${state.isStable ? 'text-green-400' : 'text-yellow-400'}`}>
              {state.isStable ? 'Yes' : 'No'}
            </span>
          </div>
        </div>
      </div>

      {/* Fusion Weights */}
      <div className="mb-4">
        <h4 className="text-sm font-medium mb-2">Modal Fusion Weights</h4>
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-sm text-gray-400">Face Expression:</span>
            <div className="flex items-center space-x-2">
              <div className="w-20 bg-gray-600 rounded-full h-2">
                <div 
                  className="bg-blue-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${fusionWeights.faceWeight * 100}%` }}
                />
              </div>
              <span className="text-sm font-medium w-12">{(fusionWeights.faceWeight * 100).toFixed(0)}%</span>
            </div>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-sm text-gray-400">Voice Prosody:</span>
            <div className="flex items-center space-x-2">
              <div className="w-20 bg-gray-600 rounded-full h-2">
                <div 
                  className="bg-purple-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${fusionWeights.voiceWeight * 100}%` }}
                />
              </div>
              <span className="text-sm font-medium w-12">{(fusionWeights.voiceWeight * 100).toFixed(0)}%</span>
            </div>
          </div>
        </div>
        
        <div className="grid grid-cols-2 gap-4 mt-2 text-xs">
          <div>
            <span className="text-gray-500">Face Quality:</span>
            <span className="ml-1 font-medium">{(fusionWeights.faceQuality * 100).toFixed(1)}%</span>
          </div>
          <div>
            <span className="text-gray-500">Voice Quality:</span>
            <span className="ml-1 font-medium">{(fusionWeights.voiceQuality * 100).toFixed(1)}%</span>
          </div>
        </div>
      </div>

      {/* Kalman VAD Results */}
      <div>
        <h4 className="text-sm font-medium mb-2">Kalman VAD State</h4>
        <div className="grid grid-cols-3 gap-2 text-xs">
          <div className="bg-gray-700 p-2 rounded">
            <div className="text-gray-400">Valence</div>
            <div className="font-medium">{kalmanResult.V.toFixed(3)}</div>
          </div>
          <div className="bg-gray-700 p-2 rounded">
            <div className="text-gray-400">Arousal</div>
            <div className="font-medium">{kalmanResult.A.toFixed(3)}</div>
          </div>
          <div className="bg-gray-700 p-2 rounded">
            <div className="text-gray-400">Dominance</div>
            <div className="font-medium">{kalmanResult.D.toFixed(3)}</div>
          </div>
        </div>
        
        {/* VAD Activity Detection */}
        <div className="mt-2 p-2 bg-gray-700 rounded">
          <div className="flex items-center justify-between text-xs">
            <span className="text-gray-400">Voice Activity:</span>
            <div className="flex items-center space-x-2">
              <div className={`w-2 h-2 rounded-full ${fusionWeights.voiceQuality > 0.1 ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`}></div>
              <span className={`font-medium ${fusionWeights.voiceQuality > 0.1 ? 'text-green-400' : 'text-red-400'}`}>
                {fusionWeights.voiceQuality > 0.1 ? 'Active' : 'Inactive'}
              </span>
            </div>
          </div>
          <div className="mt-1 text-xs text-gray-500">
            Voice Quality: {(fusionWeights.voiceQuality * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Phase-1 Info */}
      <div className="mt-4 pt-3 border-t border-gray-600">
        <div className="text-xs text-gray-400">
          <div className="flex items-center space-x-2">
            <span className="w-2 h-2 bg-green-500 rounded-full"></span>
            <span>Phase-1: αGaussian=0.0 (Categorical Only)</span>
          </div>
          <div className="mt-1 text-gray-500">
            No training required • 48 states • Poisson dwell • Lag-K=3
          </div>
        </div>
      </div>
    </div>
  );
} 