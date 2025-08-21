import React from 'react';
import { HSMMResult, FusionWeights } from '@/lib/utils/emotionHSMM';

interface HSMMEmotionDisplayProps {
  result: HSMMResult | null;
  fusionWeights: (FusionWeights & { faceQuality: number; voiceQuality: number }) | null;
  className?: string;
}

export const HSMMEmotionDisplay: React.FC<HSMMEmotionDisplayProps> = ({
  result,
  fusionWeights,
  className = ""
}) => {
  console.log('HSMM result',result);
  if (!result) {
    return (
      <div className={`bg-gray-800 text-white p-4 rounded-lg ${className}`}>
        <h3 className="text-lg font-semibold mb-2">HSMM Emotion Analysis</h3>
        <p className="text-gray-400">No HSMM data available</p>
      </div>
    );
  }

  const { currentState, stateHistory } = result;
  
  // Use the full 48 emotion states from HSMM configuration
  const emotionStates = [
    'Admiration', 'Adoration', 'Aesthetic Appreciation', 'Amusement', 'Anger', 'Anxiety', 'Awe', 'Awkwardness',
    'Boredom', 'Calmness', 'Concentration', 'Confusion', 'Contemplation', 'Contempt', 'Contentment', 'Craving',
    'Desire', 'Determination', 'Disappointment', 'Disgust', 'Distress', 'Doubt', 'Ecstasy', 'Embarrassment',
    'Empathic Pain', 'Entrancement', 'Envy', 'Excitement', 'Fear', 'Guilt', 'Horror', 'Interest', 'Joy',
    'Love', 'Nostalgia', 'Pain', 'Pride', 'Realization', 'Relief', 'Romance', 'Sadness', 'Satisfaction',
    'Shame', 'Surprise (negative)', 'Surprise (positive)', 'Sympathy', 'Tiredness', 'Triumph'
  ];
  
  const currentEmotion = emotionStates[currentState.state] || `Unknown (${currentState.state})`;

  // Calculate stability metrics
  const recentStates = stateHistory.slice(-10);
  const stateChanges = recentStates.filter((state, i) => 
    i > 0 && state.state !== recentStates[i - 1].state
  ).length;
  const isStable = currentState.duration >= 3 && currentState.stateProbability > 0.7;

  return (
    <div className={`bg-gray-800 text-white p-4 rounded-lg ${className}`}>
      <h3 className="text-lg font-semibold mb-4">HSMM Emotion Analysis</h3>
      
      {/* Current State */}
      <div className="mb-4">
        <h4 className="text-md font-medium mb-2">Current State</h4>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-sm text-gray-400">Emotion</p>
            <p className="text-lg font-bold text-blue-400">{currentEmotion}</p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Confidence</p>
            <p className="text-lg font-bold text-green-400">
              {(currentState.stateProbability * 100).toFixed(1)}%
            </p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Duration</p>
            <p className="text-lg font-bold text-yellow-400">
              {currentState.duration} frames
            </p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Uncertainty</p>
            <p className="text-lg font-bold text-red-400">
              {currentState.covarianceTrace.toFixed(3)}
            </p>
          </div>
        </div>
      </div>

      {/* Stability Analysis */}
      <div className="mb-4">
        <h4 className="text-md font-medium mb-2">Stability Analysis</h4>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-sm text-gray-400">State Changes (last 10)</p>
            <p className="text-lg font-bold text-purple-400">{stateChanges}</p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Status</p>
            <p className={`text-lg font-bold ${isStable ? 'text-green-400' : 'text-red-400'}`}>
              {isStable ? 'Stable' : 'Unstable'}
            </p>
          </div>
        </div>
      </div>

      {/* Fusion Weights */}
      {fusionWeights && (
        <div className="mb-4">
          <h4 className="text-md font-medium mb-2">Modality Fusion</h4>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <p className="text-sm text-gray-400">Face Weight</p>
              <div className="flex items-center space-x-2">
                <div className="flex-1 bg-gray-700 rounded-full h-2">
                  <div 
                    className="bg-blue-500 h-2 rounded-full" 
                    style={{ width: `${fusionWeights.faceWeight * 100}%` }}
                  ></div>
                </div>
                <span className="text-sm font-bold">
                  {(fusionWeights.faceWeight * 100).toFixed(1)}%
                </span>
              </div>
              <p className="text-xs text-gray-500">
                Quality: {(fusionWeights.faceQuality * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-sm text-gray-400">Voice Weight</p>
              <div className="flex items-center space-x-2">
                <div className="flex-1 bg-gray-700 rounded-full h-2">
                  <div 
                    className="bg-green-500 h-2 rounded-full" 
                    style={{ width: `${fusionWeights.voiceWeight * 100}%` }}
                  ></div>
                </div>
                <span className="text-sm font-bold">
                  {(fusionWeights.voiceWeight * 100).toFixed(1)}%
                </span>
              </div>
              <p className="text-xs text-gray-500">
                Quality: {(fusionWeights.voiceQuality * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>
      )}

      {/* State History */}
      <div>
        <h4 className="text-md font-medium mb-2">Recent State History</h4>
        <div className="max-h-32 overflow-y-auto">
          {stateHistory.slice(-8).reverse().map((state, index) => (
            <div key={index} className="flex justify-between items-center py-1 border-b border-gray-700">
              <span className="text-sm text-gray-300">
                {emotionStates[state.state] || `Unknown (${state.state})`}
              </span>
              <div className="flex space-x-4 text-xs text-gray-400">
                <span>{(state.stateProbability * 100).toFixed(0)}%</span>
                <span>{state.duration}f</span>
                <span>{state.covarianceTrace.toFixed(2)}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}; 