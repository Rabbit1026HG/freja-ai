
/**
 * Null Projector for Phase-1 HSMM (no training)
 * Returns [0,0,0] for V-A-D space when alphaGaussian=0.0
 */
export class NullProjector {
  /**
   * Project emotion scores to VAD space
   * @param faceScores - 48-dimensional face emotion scores
   * @param prosodyScores - 48-dimensional prosody emotion scores
   * @returns [V, A, D] values (all zeros in Phase-1)
   */
  project(faceScores: number[], prosodyScores: number[]): [number, number, number] {
    // Phase-1: Return zeros since alphaGaussian=0.0 disables Gaussian emissions
    return [0, 0, 0];
  }

  /**
   * Get projector dimensions
   */
  getDimensions(): { inputDim: number; outputDim: number } {
    return { inputDim: 96, outputDim: 3 }; // 48+48 -> 3 (VAD)
  }
}
