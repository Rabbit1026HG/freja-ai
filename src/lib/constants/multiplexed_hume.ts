import { HumeClient } from "hume";
import type { ChatSocket } from "hume/api/resources/empathicVoice/resources/chat";
import {
  convertBlobToBase64,
  
  
  getBrowserSupportedMimeType,
  MimeType,
} from "hume";
import { Emotion, AudioPrediction, FacePrediction } from "@/types";

// Types for multiplexed WebSocket messages
export interface MultiplexedMessage {
  type: "chunk" | "frame" | "keepalive";
  seq: number;
  data?: string; // base64 encoded data
  models?: {
    prosody?: Record<string, unknown>;
    face?: Record<string, unknown>;
    evi?: Record<string, unknown>;
  };
  stream_window_ms?: number;
}

export interface MultiplexedResponse {
  type: string;
  seq?: number;
  data?: unknown;
  models?: {
    prosody?: {
      predictions?: AudioPrediction[];
      warning?: string;
    };
    face?: {
      predictions?: FacePrediction[];
      warning?: string;
    };
    evi?: Record<string, unknown>;
  };
  error?: string;
}

// Audio and video recording utilities
export class AudioRecorder {
  private mediaRecorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;

  static async create(): Promise<AudioRecorder> {
    const recorder = new AudioRecorder();
    await recorder.initialize();
    return recorder;
  }

  private async initialize() {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          sampleRate: 16000, // 16 kHz as requested
          channelCount: 1,
        },
      });

      const mimeTypeResult = getBrowserSupportedMimeType();

      const mimeType = mimeTypeResult.success
        ? mimeTypeResult.mimeType
        : MimeType.WEBM;

      this.mediaRecorder = new MediaRecorder(this.stream, { mimeType });
    } catch (error) {
      console.error("Failed to initialize audio recorder:", error);
      throw error;
    }
  }

  async record(durationMs: number): Promise<Blob> {
    return new Promise((resolve, reject) => {
      if (!this.mediaRecorder) {
        reject(new Error("MediaRecorder not initialized"));
        return;
      }

      const chunks: Blob[] = [];
      
      this.mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunks.push(event.data);
        }
      };

      this.mediaRecorder.onstop = () => {
        const blob = new Blob(chunks, { type: this.mediaRecorder?.mimeType });
        resolve(blob);
      };

      this.mediaRecorder.onerror = (error) => {
        reject(error);
      };

      this.mediaRecorder.start();
      setTimeout(() => {
        this.mediaRecorder?.stop();
      }, durationMs);
    });
  }

  stopRecording() {
    this.mediaRecorder?.stop();
    this.stream?.getTracks().forEach(track => track.stop());
  }
}

export class VideoRecorder {
  private videoElement: HTMLVideoElement;
  private canvasElement: HTMLCanvasElement;
  private stream: MediaStream | null = null;

  constructor(videoElement: HTMLVideoElement, canvasElement: HTMLCanvasElement) {
    this.videoElement = videoElement;
    this.canvasElement = canvasElement;
  }

  static async create(
    videoElement: HTMLVideoElement,
    canvasElement: HTMLCanvasElement
  ): Promise<VideoRecorder> {
    const recorder = new VideoRecorder(videoElement, canvasElement);
    await recorder.initialize();
    return recorder;
  }

  private async initialize() {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 }, // 720p equivalent
          height: { ideal: 720 },
          frameRate: { ideal: 15 }, // 15 fps as requested
        },
      });

      this.videoElement.srcObject = this.stream;
      this.videoElement.play();
    } catch (error) {
      console.error("Failed to initialize video recorder:", error);
      throw error;
    }
  }

  async takePhoto(): Promise<Blob> {
    return new Promise((resolve, reject) => {
      try {
        const context = this.canvasElement.getContext("2d");
        if (!context) {
          reject(new Error("Could not get canvas context"));
          return;
        }

        // Set canvas size to match video
        this.canvasElement.width = this.videoElement.videoWidth;
        this.canvasElement.height = this.videoElement.videoHeight;

        // Draw video frame to canvas
        context.drawImage(this.videoElement, 0, 0);

        // Convert to blob
        this.canvasElement.toBlob((blob) => {
          if (blob) {
            resolve(blob);
          } else {
            reject(new Error("Failed to create blob from canvas"));
          }
        }, "image/jpeg", 0.8);
      } catch (error) {
        reject(error);
      }
    });
  }

  stopRecording() {
    this.stream?.getTracks().forEach(track => track.stop());
  }
}

// Multiplexed WebSocket Manager
export class MultiplexedHumeSocket {
  private socket: WebSocket | null = null;
  private sequenceNumber = 0;
  private keepAliveInterval: NodeJS.Timeout | null = null;
  private audioRecorder: AudioRecorder | null = null;
  private videoRecorder: VideoRecorder | null = null;
  private isConnected = false;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 3;

  // Event handlers
  private onMessage?: (response: MultiplexedResponse) => void;
  private onError?: (error: string) => void;
  private onStatusChange?: (status: string) => void;

  constructor(
    private apiKey: string,
    private configId?: string
  ) {}

  async connect(
    handlers: {
      onMessage?: (response: MultiplexedResponse) => void;
      onError?: (error: string) => void;
      onStatusChange?: (status: string) => void;
    }
  ) {
    this.onMessage = handlers.onMessage;
    this.onError = handlers.onError;
    this.onStatusChange = handlers.onStatusChange;

    const socketUrl = `wss://api.hume.ai/v0/stream/models?apikey=${this.apiKey}`;
    
    this.onStatusChange?.("Connecting to Hume API...");
    
    this.socket = new WebSocket(socketUrl);
    
    this.socket.onopen = () => {
      this.isConnected = true;
      this.reconnectAttempts = 0;
      this.onStatusChange?.("Connected");
      this.startKeepAlive();
      this.initializeRecorders();
    };

    this.socket.onmessage = (event) => {
      try {
        const response: MultiplexedResponse = JSON.parse(event.data);
        this.onMessage?.(response);
      } catch (error) {
        console.error("Failed to parse message:", error);
        this.onError?.("Failed to parse server response");
      }
    };

    this.socket.onclose = () => {
      this.isConnected = false;
      this.stopKeepAlive();
      this.onStatusChange?.("Disconnected");
      
      if (this.reconnectAttempts < this.maxReconnectAttempts) {
        this.reconnectAttempts++;
        this.onStatusChange?.(`Reconnecting... (${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
        setTimeout(() => this.connect(handlers), 1000 * this.reconnectAttempts);
      } else {
        this.onError?.("Max reconnection attempts reached");
      }
    };

    this.socket.onerror = (error) => {
      console.error("WebSocket error:", error);
      this.onError?.("WebSocket connection error");
    };
  }

  private startKeepAlive() {
    this.keepAliveInterval = setInterval(() => {
      this.sendKeepAlive();
    }, 10000); // 10 seconds as requested
  }

  private stopKeepAlive() {
    if (this.keepAliveInterval) {
      clearInterval(this.keepAliveInterval);
      this.keepAliveInterval = null;
    }
  }

  private async initializeRecorders() {
    try {
      // Initialize audio recorder for 16 kHz PCM chunks
      this.audioRecorder = await AudioRecorder.create();
      
      // Start audio streaming loop
      this.startAudioStreaming();
      
      // Video recorder will be initialized when video element is ready
    } catch (error) {
      console.error("Failed to initialize recorders:", error);
      this.onError?.("Failed to initialize audio/video recorders");
    }
  }

  private async startAudioStreaming() {
    if (!this.audioRecorder) return;

    const streamAudio = async () => {
      if (!this.isConnected || !this.audioRecorder) return;

      try {
        const audioBlob = await this.audioRecorder.record(160); // 160ms chunks as requested
        await this.sendAudioChunk(audioBlob);
        
        // Continue streaming
        setTimeout(streamAudio, 0);
      } catch (error) {
        console.error("Audio streaming error:", error);
        this.onError?.("Audio streaming failed");
      }
    };

    streamAudio();
  }

  async initializeVideoRecorder(videoElement: HTMLVideoElement, canvasElement: HTMLCanvasElement) {
    try {
      this.videoRecorder = await VideoRecorder.create(videoElement, canvasElement);
      this.startVideoStreaming();
    } catch (error) {
      console.error("Failed to initialize video recorder:", error);
      this.onError?.("Failed to initialize video recorder");
    }
  }

  private async startVideoStreaming() {
    if (!this.videoRecorder) return;

    const streamVideo = async () => {
      if (!this.isConnected || !this.videoRecorder) return;

      try {
        const photoBlob = await this.videoRecorder.takePhoto();
        await this.sendVideoFrame(photoBlob);
        
        // Continue streaming at 15 fps (approximately 67ms intervals)
        setTimeout(streamVideo, 67);
      } catch (error) {
        console.error("Video streaming error:", error);
        this.onError?.("Video streaming failed");
      }
    };

    streamVideo();
  }

  private async sendAudioChunk(audioBlob: Blob) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;

    try {
      const base64Data = await convertBlobToBase64(audioBlob);
      const message: MultiplexedMessage = {
        type: "chunk",
        seq: ++this.sequenceNumber,
        data: base64Data,
        models: {
          prosody: {},
          evi: {},
        },
        stream_window_ms: 5000,
      };

      this.socket.send(JSON.stringify(message));
    } catch (error) {
      console.error("Failed to send audio chunk:", error);
    }
  }

  private async sendVideoFrame(photoBlob: Blob) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;

    try {
      const base64Data = await convertBlobToBase64(photoBlob);
      const message: MultiplexedMessage = {
        type: "frame",
        seq: ++this.sequenceNumber,
        data: base64Data,
        models: {
          face: {},
        },
      };

      this.socket.send(JSON.stringify(message));
    } catch (error) {
      console.error("Failed to send video frame:", error);
    }
  }

  private sendKeepAlive() {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;

    const message: MultiplexedMessage = {
      type: "keepalive",
      seq: ++this.sequenceNumber,
    };

    this.socket.send(JSON.stringify(message));
  }

  disconnect() {
    this.isConnected = false;
    this.stopKeepAlive();
    
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }
    
    if (this.audioRecorder) {
      this.audioRecorder.stopRecording();
      this.audioRecorder = null;
    }
    
    if (this.videoRecorder) {
      this.videoRecorder.stopRecording();
      this.videoRecorder = null;
    }
  }

  getConnectionStatus(): boolean {
    return this.isConnected;
  }
}

// Utility function to extract top emotions
export function extractTopThreeEmotions(emotions: Emotion[]): Emotion[] {
  const sortedData = emotions.sort((a, b) => b.score - a.score);
  const topThreeEmotions = sortedData.slice(0, 3).map((item) => ({
    name: item.name,
    score: Number(item.score.toFixed(3)),
  }));
  return topThreeEmotions;
} 