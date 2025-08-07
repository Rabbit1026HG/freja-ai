export interface User {
  id: string;
  name: string;
  email: string;
  avatar?: string;
}

export interface NavItem {
  title: string;
  href: string;
  disabled?: boolean;
}

export interface ButtonProps {
  variant?: "primary" | "secondary" | "outline" | "ghost";
  size?: "sm" | "md" | "lg";
  disabled?: boolean;
  children: React.ReactNode;
  onClick?: () => void;
  className?: string;
}

export interface CardProps {
  title?: string;
  description?: string;
  children: React.ReactNode;
  className?: string;
}

// expression measurement scope

export type AudioPrediction = {
  emotions: Emotion[];
  time: TimeRange;
};

export type TimeRange = {
  begin: number;
  end: number;
};

export type Emotion = {
  name: EmotionName;
  score: number;
};

export type EmotionName =
  | "Admiration"
  | "Adoration"
  | "Aesthetic Appreciation"
  | "Amusement"
  | "Anger"
  | "Anxiety"
  | "Awe"
  | "Awkwardness"
  | "Boredom"
  | "Calmness"
  | "Concentration"
  | "Confusion"
  | "Contemplation"
  | "Contempt"
  | "Contentment"
  | "Craving"
  | "Desire"
  | "Determination"
  | "Disappointment"
  | "Disgust"
  | "Distress"
  | "Doubt"
  | "Ecstasy"
  | "Embarrassment"
  | "Empathic Pain"
  | "Entrancement"
  | "Envy"
  | "Excitement"
  | "Fear"
  | "Guilt"
  | "Horror"
  | "Interest"
  | "Joy"
  | "Love"
  | "Nostalgia"
  | "Pain"
  | "Pride"
  | "Realization"
  | "Relief"
  | "Romance"
  | "Sadness"
  | "Satisfaction"
  | "Shame"
  | "Surprise (negative)"
  | "Surprise (positive)"
  | "Sympathy"
  | "Tiredness"
  | "Triumph";

// Face expression scope
export type BoundingBox = {
  x: number;
  y: number;
  w: number;
  h: number;
};

export type TrackedFace = {
  boundingBox: BoundingBox;
};

export type FacePrediction = {
  face_id: string;
  bbox: BoundingBox;
  emotions: Emotion[];
};
