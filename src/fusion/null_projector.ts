
/**
 * Enhanced Projector for Phase-1 HSMM with basic VAD detection
 * Provides basic VAD space projection based on emotion intensity
 */
export class NullProjector {
  /**
   * Project emotion scores to VAD space
   * @param faceScores - 48-dimensional face emotion scores
   * @param prosodyScores - 48-dimensional prosody emotion scores
   * @returns [V, A, D] values with basic VAD detection
   */
  project(faceScores: number[], prosodyScores: number[]): [number, number, number] {
    // Basic VAD detection based on emotion intensity
    const vad = this.calculateBasicVAD(faceScores, prosodyScores);
    return vad;
  }

  /**
   * Calculate basic VAD values from emotion scores
   */
  private calculateBasicVAD(faceScores: number[], prosodyScores: number[]): [number, number, number] {
    // Combine face and prosody scores with weights
    const combinedScores = this.combineScores(faceScores, prosodyScores);
    
    // Calculate VAD values based on emotion categories
    const V = this.calculateValence(combinedScores);
    const A = this.calculateArousal(combinedScores);
    const D = this.calculateDominance(combinedScores);
    
    return [V, A, D];
  }

  /**
   * Combine face and prosody scores with appropriate weights
   */
  private combineScores(faceScores: number[], prosodyScores: number[]): number[] {
    const maxLength = Math.max(faceScores.length, prosodyScores.length);
    const combined = new Array(maxLength).fill(0);
    
    for (let i = 0; i < maxLength; i++) {
      const faceScore = faceScores[i] || 0;
      const prosodyScore = prosodyScores[i] || 0;
      
      // Weight face more heavily when prosody is weak
      const prosodyStrength = prosodyScores.reduce((sum, score) => sum + score, 0) / prosodyScores.length;
      const faceWeight = prosodyStrength < 0.1 ? 0.9 : 0.6;
      const prosodyWeight = 1 - faceWeight;
      
      combined[i] = faceScore * faceWeight + prosodyScore * prosodyWeight;
    }
    
    return combined;
  }

  /**
   * Calculate Valence (positive vs negative emotions)
   */
  private calculateValence(scores: number[]): number {
    // Positive emotions (high valence)
    const positiveEmotions = [0, 1, 2, 3, 6, 14, 15, 21, 22, 32, 33, 35, 38, 41, 42, 46]; // Joy, Love, etc.
    // Negative emotions (low valence)
    const negativeEmotions = [4, 5, 7, 8, 13, 16, 18, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 36, 37, 39, 40, 43, 44, 45, 47]; // Anger, Sadness, etc.
    
    const positiveScore = positiveEmotions.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    const negativeScore = negativeEmotions.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    
    const total = positiveScore + negativeScore;
    if (total === 0) return 0;
    
    // Normalize to [-1, 1] range
    return (positiveScore - negativeScore) / total;
  }

  /**
   * Calculate Arousal (high vs low energy)
   */
  private calculateArousal(scores: number[]): number {
    // High arousal emotions
    const highArousal = [4, 5, 6, 7, 21, 22, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]; // Anger, Fear, Joy, etc.
    // Low arousal emotions
    const lowArousal = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27]; // Calmness, Boredom, etc.
    
    const highScore = highArousal.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    const lowScore = lowArousal.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    
    const total = highScore + lowScore;
    if (total === 0) return 0;
    
    // Normalize to [0, 1] range
    return highScore / total;
  }

  /**
   * Calculate Dominance (control vs submission)
   */
  private calculateDominance(scores: number[]): number {
    // High dominance emotions
    const highDominance = [4, 13, 17, 18, 21, 22, 32, 33, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]; // Anger, Pride, Joy, etc.
    // Low dominance emotions
    const lowDominance = [5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34]; // Fear, Sadness, etc.
    
    const highScore = highDominance.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    const lowScore = lowDominance.reduce((sum, idx) => sum + (scores[idx] || 0), 0);
    
    const total = highScore + lowScore;
    if (total === 0) return 0;
    
    // Normalize to [0, 1] range
    return highScore / total;
  }

  /**
   * Get projector dimensions
   */
  getDimensions(): { inputDim: number; outputDim: number } {
    return { inputDim: 96, outputDim: 3 }; // 48+48 -> 3 (VAD)
  }
}
