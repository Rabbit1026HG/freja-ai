// Emotion labels in the exact order received from Hume API
// These must match the order of scores returned by the API

export const FACE_LABELS_48: string[] = [
  "Admiration", "Adoration", "Aesthetic Appreciation", "Amusement", "Anger", "Anxiety", "Awe", "Awkwardness",
  "Boredom", "Calmness", "Concentration", "Confusion", "Contemplation", "Contempt", "Contentment", "Craving",
  "Desire", "Determination", "Disappointment", "Disgust", "Distress", "Doubt", "Ecstasy", "Embarrassment",
  "Empathic Pain", "Entrancement", "Envy", "Excitement", "Fear", "Guilt", "Horror", "Interest",
  "Joy", "Love", "Nostalgia", "Pain", "Pride", "Realization", "Relief", "Romance",
  "Sadness", "Satisfaction", "Shame", "Surprise (negative)", "Surprise (positive)", "Sympathy", "Tiredness", "Triumph"
];

export const PROSODY_LABELS_48: string[] = [
  "Admiration", "Adoration", "Aesthetic Appreciation", "Amusement", "Anger", "Anxiety", "Awe", "Awkwardness",
  "Boredom", "Calmness", "Concentration", "Confusion", "Contemplation", "Contempt", "Contentment", "Craving",
  "Desire", "Determination", "Disappointment", "Disgust", "Distress", "Doubt", "Ecstasy", "Embarrassment",
  "Empathic Pain", "Entrancement", "Envy", "Excitement", "Fear", "Guilt", "Horror", "Interest",
  "Joy", "Love", "Nostalgia", "Pain", "Pride", "Realization", "Relief", "Romance",
  "Sadness", "Satisfaction", "Shame", "Surprise (negative)", "Surprise (positive)", "Sympathy", "Tiredness", "Triumph"
];

// Helper function to convert emotion objects to score arrays
export function emotionsToScores(emotions: Array<{name: string, score: number}>, labels: string[]): number[] {
  const scores = new Array(labels.length).fill(0);
  
  emotions.forEach(emotion => {
    const index = labels.indexOf(emotion.name);
    if (index !== -1) {
      scores[index] = emotion.score;
    }
  });
  
  return scores;
}

// Helper function to get top-K emotions with quality weighting
export function getTopKEmotions(scores: number[], labels: string[], k: number = 3): Array<{name: string, score: number, quality: number}> {
  const indexed = scores.map((score, index) => ({ name: labels[index], score, index }));
  const sorted = indexed.sort((a, b) => b.score - a.score);
  const topK = sorted.slice(0, k);
  
  // Calculate quality as mean of top-K scores
  const meanScore = topK.reduce((sum, item) => sum + item.score, 0) / topK.length;
  
  return topK.map(item => ({
    name: item.name,
    score: item.score,
    quality: meanScore
  }));
} 