import React from 'react';
import { KalmanEmotionResult } from '@/lib/utils/emotionKalmanFilter';

interface KalmanEmotionDisplayProps {
  result: KalmanEmotionResult | null;
  className?: string;
}

export function KalmanEmotionDisplay({ result, className = '' }: KalmanEmotionDisplayProps) {
  if (!result) {
    return (
      <div className={`bg-gray-100 rounded-lg p-4 ${className}`}>
        <p className="text-gray-500 text-center">No emotion data available</p>
      </div>
    );
  }

  const formatTimestamp = (timestamp: number) => {
    return new Date(timestamp).toLocaleTimeString();
  };

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-green-600';
    if (confidence >= 0.6) return 'text-yellow-600';
    return 'text-red-600';
  };

  const getConfidenceBarColor = (confidence: number) => {
    if (confidence >= 0.8) return 'bg-green-500';
    if (confidence >= 0.6) return 'bg-yellow-500';
    return 'bg-red-500';
  };

  return (
    <div className={`bg-white bg-opacity-10 rounded-lg p-4 shadow-md ${className}`}>
      <div className="mb-4">
        <h3 className="text-lg font-semibold text-gray-800 mb-2">Kalman Filter Results</h3>
        <div className="text-sm text-gray-600">
          Last updated: {formatTimestamp(result.timestamp)}
        </div>
      </div>

      {/* Primary Emotion */}
      <div className="mb-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm font-medium text-gray-700">Primary Emotion:</span>
          <span className="text-lg font-bold text-blue-600">{result.primary}</span>
        </div>
      </div>

      {/* Confidence */}
      <div className="mb-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm font-medium text-gray-700">Confidence:</span>
          <span className={`text-sm font-semibold ${getConfidenceColor(result.confidence)}`}>
            {(result.confidence * 100).toFixed(1)}%
          </span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-2">
          <div
            className={`h-2 rounded-full transition-all duration-300 ${getConfidenceBarColor(result.confidence)}`}
            style={{ width: `${result.confidence * 100}%` }}
          />
        </div>
      </div>

      {/* Emotion Blend */}
      <div className="mb-4">
        <h4 className="text-sm font-medium text-gray-700 mb-2">Emotion Blend:</h4>
        <div className="space-y-2">
          {Object.entries(result.blend)
            .sort(([, a], [, b]) => b - a)
            .slice(0, 5)
            .map(([emotion, score]) => (
              <div key={emotion} className="flex items-center justify-between">
                <span className="text-sm text-gray-600">{emotion}:</span>
                <div className="flex items-center space-x-2">
                  <div className="w-16 bg-gray-200 rounded-full h-1.5">
                    <div
                      className="bg-blue-500 h-1.5 rounded-full transition-all duration-300"
                      style={{ width: `${score * 100}%` }}
                    />
                  </div>
                  <span className="text-sm font-medium text-gray-800 w-8 text-right">
                    {(score * 100).toFixed(0)}%
                  </span>
                </div>
              </div>
            ))}
        </div>
      </div>

      {/* Evidence */}
      <div className="pt-3 border-t border-gray-200">
        <h4 className="text-sm font-medium text-gray-700 mb-2">Evidence Sources:</h4>
        <div className="flex space-x-4 text-xs text-gray-600">
          <div>
            <span className="font-medium">Face:</span> {result.evidence.face_id} samples
          </div>
          <div>
            <span className="font-medium">Prosody:</span> {result.evidence.prosody_id} samples
          </div>
        </div>
      </div>
    </div>
  );
} 