"use client";
import Image from "next/image";
import { useEffect, useRef, useState } from "react";
import Button from "@/components/ui/Button";
import { Phone, PhoneOff } from "lucide-react";
// Hume ts modules
import { EVIWebAudioPlayer } from "hume";
import type {
  ChatSocket,
  SubscribeEvent,
} from "hume/api/resources/empathicVoice/resources/chat";
import type { CloseEvent } from "hume/core/websocket/events";
import {
  connectEVI,
  extractTopThreeEmotions,
  startAudioCapture,
} from "@/lib/constants/evi_ts";
import {
  AudioRecorder,
  blobToBase64,
} from "@/lib/constants/expression_measurement";
import { AudioPrediction, Emotion, FacePrediction, TrackedFace } from "@/types";
import { VideoRecorder } from "@/lib/constants/face_measurement";
import { FaceTrackedVideo } from "@/components/voice/FaceTrackedVideo";
import { useEmotionKalmanFilter } from "@/hooks/useEmotionKalmanFilter";
import { useEmotionHSMM } from "@/hooks/useEmotionHSMM";
import { useEmotionFusion } from "@/hooks/useEmotionFusion";
// import { KalmanEmotionDisplay } from "@/components/voice/KalmanEmotionDisplay";
// import { HSMMEmotionDisplay } from "@/components/voice/HSMMEmotionDisplay";
// import { FusionEmotionDisplay } from "@/components/voice/FusionEmotionDisplay";
import { buildTTSSettings, buildSystemPrompt, TTSSettings } from "@/lib/utils/fusion_utils";
import { getEmotionMetrics, EmotionMetrics } from "@/lib/utils/observability";

type ConnectionStatus = "disconnected" | "connecting" | "connected" | "error";

export default function VoiceTS() {
  const apiKey = process.env.NEXT_PUBLIC_HUME_API_KEY!;
  const configId = process.env.NEXT_PUBLIC_HUME_CONFIG_ID!;
  const [isConnected, setIsConnected] = useState(false);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("disconnected");
  const [transcript, setTranscript] = useState<string[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  
  // Base prompt for the AI assistant
  const BASE_PROMPT = `You are Freja, an empathetic AI assistant. You help users with their questions and concerns in a warm, understanding manner. Always be helpful, respectful, and emotionally intelligent in your responses.
  Always transcribe user speech and respond only in English. Do not switch languages or use non-English content for any part of the conversation.
Regardless of the input language, transcribe and respond exclusively in English (en-US). Ignore auto language detection and do not use other languages.`;
  
  // State for TTS settings and system prompt
  const [, setTtsSettings] = useState<TTSSettings | null>(null);
  const [, setSystemPrompt] = useState<string>(BASE_PROMPT);
  
  // State for observability metrics
  const [, setMetrics] = useState<EmotionMetrics | null>(null);

  // Kalman filter for emotion smoothing
  const {
    // filteredResult,
    // // debugInfo,
    updateFaceEmotions,
    updateProsodyEmotions,
    resetFilter,
    getCurrentResult,
  } = useEmotionKalmanFilter(0.01, 0.1);

  // HSMM for fusion and stability
  const {
    updateEmotions: updateHSMMEmotions,
    resetHSMM,
    // hsmmResult,
    // fusionWeights,
  } = useEmotionHSMM();

  // Phase-1 Fusion Engine
  const {
    updateEmotions: updateFusionEmotions,
    resetFusion,
    fusionResult,
    isInitialized: fusionInitialized,
  } = useEmotionFusion();

  
  // Hume Face expression script
  const faceSocketRef = useRef<WebSocket | null>(null);
  const faceRecorderRef = useRef<VideoRecorder | null>(null);
  const facePhotoRef = useRef<HTMLCanvasElement | null>(null);
  const faceMountRef = useRef(true);
  const faceRecorderCreated = useRef(false);
  const faceNumReconnects = useRef(0);
  const [trackedFaces, setTrackedFaces] = useState<TrackedFace[]>([]);
  const [faceEmotions, setFaceEmotions] = useState<Emotion[]>([]);
  const [, setFaceStatus] = useState("");
  const faceEmotionsRef = useRef<Emotion[]>([]);

  // Hume expression measurement streaming script
  const modelName = "prosody";
  const recordingLengthMs = 500;
  const streamWindowLengthMs = 5000;
  const expressionSocketRef = useRef<WebSocket | null>(null);
  const expression_recorderRef = useRef<AudioRecorder | null>(null);
  const audioBufferRef = useRef<Blob[]>([]);
  const expression_mountRef = useRef(true);
  const expression_numReconnects = useRef(0);
  const serverReadyRef = useRef(true);
  const [predictions, setPredictions] = useState<AudioPrediction[]>([]);
  const voiceEmotionsRef = useRef<Emotion[]>([]);
  const [voiceEmotions, setVoiceEmotions] = useState<Emotion[]>([]);
  const [, setExpressionStatus] = useState("");
  const maxReconnects = 3;

  // Auto-scroll transcript
  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [transcript]);

  useEffect(() => {
    faceEmotionsRef.current = faceEmotions;
  }, [faceEmotions]);

  useEffect(() => {
    voiceEmotionsRef.current = voiceEmotions;
  }, [voiceEmotions]);

  // Update TTS settings and system prompt when fusion results change
  useEffect(() => {
    if (fusionResult) {
      const tts = buildTTSSettings(fusionResult);
      const system = buildSystemPrompt(BASE_PROMPT, fusionResult, true);
      // console.log("TTS settings:", system);
      setTtsSettings(tts);
      setSystemPrompt(system);
    }
  }, [fusionResult, BASE_PROMPT]);

  // Update observability metrics periodically
  useEffect(() => {
    const interval = setInterval(() => {
      const currentMetrics = getEmotionMetrics();
      setMetrics(currentMetrics);
    }, 1000); // Update every second

    return () => clearInterval(interval);
  }, []);

  // Ensure we clean up all streams/sockets when component unmounts
  useEffect(() => {
    return () => {
      try {
        disconnect();
      } catch {}
      try {
        expressionStopEverything();
      } catch {}
      try {
        faceStopEverything();
      } catch {}
    };
  }, []);

  const handleConnect = async () => {
    if (isConnected || connectionStatus === "connecting") return;
    setConnectionStatus("connecting");
    setErrorMessage(null);
    expression_mountRef.current = true;
    faceMountRef.current = true;
    chatSocketConnect();
    faceConnect();
    expressionConnect();
  };
  const handleDisconnect = async () => {
    disconnect();
    expressionStopEverything();
    faceStopEverything();
    setTranscript([]);
    setErrorMessage(null);
    resetFilter();
    resetHSMM();
    resetFusion();
  };
  // Get connection status display
  const getStatusColor = () => {
    switch (connectionStatus) {
      case "connected":
        return "text-green-400";
      case "connecting":
        return "text-yellow-400";
      case "error":
        return "text-red-400";
      default:
        return "text-gray-400";
    }
  };

  const getStatusText = () => {
    switch (connectionStatus) {
      case "connected":
        return "Connected";
      case "connecting":
        return "Connecting...";
      case "error":
        return "Connection Error";
      default:
        return "Disconnected";
    }
  };

  const getTop3Emotions = (prosodyScores: unknown) => {
    if (!prosodyScores || typeof prosodyScores !== 'object') {
      return '';
    }
    
    // Convert object to array of [expression, score] pairs
    const emotions = Object.entries(prosodyScores as Record<string, unknown>)
      .map(([expression, score]) => ({ expression, score: Number(score) }))
      .sort((a, b) => b.score - a.score) // Sort by score descending
      .slice(0, 3); // Get top 3
    
    if (emotions.length === 0) {
      return '';
    }
    
    // Format as {score1, expression1, score2, expression2, score3, expression3}
    return `{${emotions.map(emotion => 
      `${emotion.score.toFixed(3)}, ${emotion.expression}`
    ).join(', ')}}`;
  };

  // Hume voice script
  const chatSocketRef = useRef<ChatSocket | null>(null);
  const voiceRecorderRef = useRef<MediaRecorder | null>(null);
  const playerRef = useRef<EVIWebAudioPlayer | null>(null);

  async function handleChatSocketOpen() {
    try {
      console.log("Chat Socket opened");
      if (!playerRef.current) {
        playerRef.current = new EVIWebAudioPlayer();
      }
      await playerRef.current.init();
      voiceRecorderRef.current = await startAudioCapture(chatSocketRef.current!);
      setIsConnected(true);
      setConnectionStatus("connected");
      setErrorMessage(null);
    } catch (err) {
      console.error("Failed during chat socket open:", err);
      setConnectionStatus("error");
      setErrorMessage(
        "Failed to initialize audio. Please check microphone permissions and try again."
      );
    }
  }

  async function handleChatSocketMessage(msg: SubscribeEvent) {
    try {
      switch (msg.type) {
        case "chat_metadata":
          break;
        case "user_message": {
          playerRef.current?.stop();
          // Defensive check
          if (!msg.message?.content) break;
          
          const messageText = msg.message.content;
          if (!msg.interim) {
            // Calculate top 3 face emotions from current state
            const currentFaceEmotionsTop = extractTopThreeEmotions(faceEmotionsRef.current);
            const faceEmotionsString = currentFaceEmotionsTop.length > 0 
              ? currentFaceEmotionsTop.map(emotion => `${emotion.score} , ${emotion.name}`).join(' , ')
              : 'no face detected';
            const emotion_result = `voice: ${getTop3Emotions(msg.models.prosody?.scores)}, face: {${faceEmotionsString}}`
            console.log("Emotion result:", emotion_result);
            chatSocketRef.current?.sendSessionSettings({
              systemPrompt: emotion_result
            });
            setTranscript((prev) => [...prev, `Robert: ${messageText}`]);
          }
          break;
        }
        case "assistant_message": {
          if (!msg.message?.content) break;
          const messageText = msg.message.content;
          // Update transcript (React state setter assumed to be available in scope)
          setTranscript((prev) => [...prev, `Freja: ${messageText}`]);
          break;
        }

        case "audio_output":
          // Enqueue audio data for playback asynchronously
          try {
            await playerRef.current?.enqueue(msg);
          } catch (err) {
            console.error("Audio playback failed:", err);
          }
          break;

        case "user_interruption":
          console.log("User interruption detected.");
          playerRef.current?.stop();
          break;

        case "error":
          console.error(
            `EVI Error: Code=${msg.code}, Slug=${msg.slug}, Message=${msg.message}`
          );
          setErrorMessage(`Voice service error: ${msg.message ?? "Unknown error"}`);
          break;

        case "assistant_prosody":
          // console.log("Assistant prosody",msg);
          break;

        case "assistant_end":
          break;

        default:
          console.warn("Unhandled message type:", msg.type, msg);
      }
    } catch (err) {
      console.error("Error processing EVI message:", err, msg);
      setErrorMessage("Error processing voice data. See console for details.");
    }
  }

  function handleChatSocketError(err: Event | Error) {
    console.error("Socket error:", err);
    setConnectionStatus("error");
    setErrorMessage("Voice connection error. Please try reconnecting.");
  }

  function handleChatSocketClose(e: CloseEvent) {
    console.log("Socket closed:", e);
    disconnect();
  }

  function chatSocketConnect() {
    if (
      chatSocketRef.current &&
      chatSocketRef.current?.readyState < WebSocket.CLOSING
    )
      return;
    try {
      const handlers = {
        open: handleChatSocketOpen,
        message: handleChatSocketMessage,
        error: handleChatSocketError,
        close: handleChatSocketClose,
      };
      chatSocketRef.current = connectEVI(apiKey, handlers, configId);
    } catch (err) {
      console.error("Failed to connect EVI:", err);
      chatSocketRef.current = null;
      setIsConnected(false);
      setConnectionStatus("error");
      setErrorMessage(
        "Unable to connect to voice service. Check your network and API key."
      );
    }
  }

  function disconnect() {
    try {
      if (
        chatSocketRef.current &&
        chatSocketRef.current.readyState < WebSocket.CLOSING
      )
        chatSocketRef.current.close();
      chatSocketRef.current = null;

      voiceRecorderRef.current?.stream.getTracks().forEach((t) => t.stop());
      voiceRecorderRef.current = null;

      playerRef.current?.dispose();
      playerRef.current = null;
    } finally {
      setConnectionStatus("disconnected");
      setIsConnected(false);
    }
  }




  async function expressionConnect() {
    const socketUrl = `wss://api.hume.ai/v0/stream/models?apikey=${apiKey}`;

    serverReadyRef.current = true;

    setExpressionStatus(`Connecting to server...`);
    expressionSocketRef.current = new WebSocket(socketUrl);

    expressionSocketRef.current.onopen = expressionSocketOnOpen;
    expressionSocketRef.current.onmessage = expressionSocketOnMessage;
    expressionSocketRef.current.onclose = expressionSocketOnClose;
    expressionSocketRef.current.onerror = expressionSocketOnError;
  }

  async function expressionSocketOnOpen() {

    setExpressionStatus("");

    expression_recorderRef.current = await AudioRecorder.create();

    while (expression_mountRef.current) {
      const blob = await expression_recorderRef.current.record(
        recordingLengthMs
      );
      audioBufferRef.current.push(blob);
      if (serverReadyRef.current) {
        expressionSendRequest();
      }
    }
  }

  async function expressionSocketOnMessage(event: MessageEvent) {
    setExpressionStatus("");
    const response = JSON.parse(event.data);

    const newPredictions: AudioPrediction[] =
      response[modelName]?.predictions || [];
 
    const error = response.error;
    if (error) {
      setExpressionStatus(error);
      console.error(error);
      expressionStopEverything();
      return;
    }
    setPredictions(newPredictions);
    if (newPredictions.length == 0) {
      setExpressionStatus("No speech detected");
      // Update fusion with empty prosody emotions when no speech detected
      const currentFaceEmotions = faceEmotions || [];
      if (fusionInitialized) {
        updateFusionEmotions(currentFaceEmotions, []);
      }
    } else {
      // Update Kalman filter with prosody emotions
      const prosodyEmotions = newPredictions[0]?.emotions || [];
      setVoiceEmotions(prosodyEmotions);
      updateProsodyEmotions(prosodyEmotions);
      
      // Update HSMM with both face and voice emotions
      const currentFaceEmotions = faceEmotions || [];
      const kalmanResult = getCurrentResult();
      if (kalmanResult) {
        updateHSMMEmotions(currentFaceEmotions, prosodyEmotions, kalmanResult);
      }
      
      // Update Phase-1 Fusion Engine
      if (fusionInitialized) {
        updateFusionEmotions(currentFaceEmotions, prosodyEmotions);
      }
    }

    if (audioBufferRef.current.length > 0) {
      expressionSendRequest();
    } else {
      serverReadyRef.current = true;
    }
  }

  async function expressionSocketOnClose() {

    if (expression_mountRef.current === true) {
      setExpressionStatus("Reconnecting");
      expressionConnect();
    } else {
      console.log("Expression component unmounted, will not reconnect...");
    }
  }

  async function expressionSocketOnError(event: Event) {
    console.error("Expression Socket failed to connect: ", event);
    if (expression_numReconnects.current > maxReconnects) {
      setExpressionStatus(`Failed to connect to the Hume API.
      Please log out and verify that your API key is correct.`);
      setErrorMessage(
        "Failed to connect for voice expression analysis. Please verify API key and retry."
      );
      expressionStopEverything();
    } else {
      expression_numReconnects.current++;
      console.warn(`Connection attempt ${expression_numReconnects.current}`);
    }
  }

  function expressionStopEverything() {
    // console.log("Stopping expression everything...");
    expression_mountRef.current = false;
    const expressionSocket = expressionSocketRef.current;
    if (expressionSocket) {
      // console.log("Closing expression expressionSocket");
      expressionSocket.close();
      expressionSocketRef.current = null;
    } else {
      console.warn("Could not close expression socket, not initialized yet");
    }
    const recorder = expression_recorderRef.current;
    if (recorder) {
      // console.log("Stopping expression recorder");
      recorder.stopRecording();
      expression_recorderRef.current = null;
    } else {
      console.warn("Could not stop expression recorder, not initialized yet");
    }
  }

  async function expressionSendRequest() {

    const expressionSocket = expressionSocketRef.current;

    if (!expressionSocket) {
      // console.log("No expression socket on state");
      return;
    }

    if (expressionSocket.readyState === WebSocket.OPEN) {
      const combinedBlob = new Blob(audioBufferRef.current);
      serverReadyRef.current = false;
      audioBufferRef.current = [];

      const encodedBlob = await blobToBase64(combinedBlob);
      const response = JSON.stringify({
        data: encodedBlob,
        models: {
          [modelName]: {},
        },
        stream_window_ms: streamWindowLengthMs,
      });

      expressionSocket.send(response);
    } else {
      expressionSocket.close();
    }
  }


function faceConnect() {
    const faceOldSocket = faceSocketRef.current;
    if (faceOldSocket && faceOldSocket.readyState === WebSocket.OPEN) {
      console.log("Socket already exists, will not create");
    } else {
      const endpointUrl = `wss://api.hume.ai/v0/stream/models`;
      const socketUrl = `${endpointUrl}?apikey=${apiKey}`;
      // console.log(`Connecting to websocket... (using ${endpointUrl})`);
      setFaceStatus(`Connecting to server...`);
      const faceSocket = new WebSocket(socketUrl);
      faceSocket.onopen = faceSocketOnOpen;
      faceSocket.onmessage = faceSocketOnMessage;
      faceSocket.onclose = faceSocketOnClose;
      faceSocket.onerror = faceSocketOnError;
      faceSocketRef.current = faceSocket;
    }
  }

  async function faceSocketOnOpen() {
    // console.log("Connected to websocket");
    setFaceStatus("Connecting to webcam...");
    if (faceRecorderRef.current) {
      // console.log("Video recorder found, will use open socket");
      await capturePhoto();
    } else {
      console.warn("No video recorder exists yet to use with the open socket");
    }
  }

  async function faceSocketOnMessage(event: MessageEvent) {
    setFaceStatus("");
    const response = JSON.parse(event.data);
    // console.log("Got response", response);
    const facePredictions: FacePrediction[] = response.face?.predictions || [];
    const warning = response.face?.warning || "";
    const error = response.error;
    if (error) {
      setFaceStatus(error);
      console.error(error);
      faceStopEverything();
      return;
    }

    if (facePredictions.length === 0) {
      setFaceStatus(warning.replace(".", ""));
      setFaceEmotions([]);
    }

    const newTrackedFaces: TrackedFace[] = [];
    facePredictions.forEach(async (pred: FacePrediction, dataIndex: number) => {
      newTrackedFaces.push({ boundingBox: pred.bbox });
      if (dataIndex === 0) {
        const newEmotions = pred.emotions;
        setFaceEmotions(newEmotions);
        // Update Kalman filter with face emotions
        updateFaceEmotions(newEmotions);
        
        // Update HSMM with both face and voice emotions
        const currentProsodyEmotions = predictions.length > 0 ? predictions[0]?.emotions || [] : [];
        const kalmanResult = getCurrentResult();
        if (kalmanResult) {
          updateHSMMEmotions(newEmotions, currentProsodyEmotions, kalmanResult);
        }

        // Update Phase-1 Fusion Engine
            if (fusionInitialized) {
              updateFusionEmotions(newEmotions, currentProsodyEmotions);
            }
      }
    });
    setTrackedFaces(newTrackedFaces);

    await capturePhoto();
  }

  async function faceSocketOnClose() {
    // console.log("Socket closed");

    if (faceMountRef.current === true) {
      setFaceStatus("Reconnecting");
      // console.log("Component still mounted, will reconnect...");
      faceConnect();
    } else {
      console.log("Component unmounted, will not reconnect...");
    }
  }

  async function faceSocketOnError(event: Event) {
    console.error("Socket failed to connect: ", event);
    if (faceNumReconnects.current >= maxReconnects) {
      setFaceStatus(`Failed to connect to the Hume API.
      Please log out and verify that your API key is correct.`);
      setErrorMessage(
        "Failed to connect for face expression analysis. Please verify API key and retry."
      );
      faceStopEverything();
    } else {
      faceNumReconnects.current++;
      console.warn(`Connection attempt ${faceNumReconnects.current}`);
    }
  }

  function faceStopEverything() {
    // console.log("Stopping everything...");
    faceMountRef.current = false;
    const socket = faceSocketRef.current;
    if (socket) {
      // console.log("Closing socket");
      socket.close();
      faceSocketRef.current = null;
    } else {
      console.warn("Could not close socket, not initialized yet");
    }
    const recorder = faceRecorderRef.current;
    if (recorder) {
      // console.log("Stopping recorder");
      recorder.stopRecording();
      faceRecorderRef.current = null;
      faceRecorderCreated.current = false;
    } else {
      console.warn("Could not stop recorder, not initialized yet");
    }
  }

  async function onVideoReady(videoElement: HTMLVideoElement) {
    // console.log("Video element is ready");

    if (!facePhotoRef.current) {
      console.error("No photo element found");
      return;
    }

    if (!faceRecorderRef.current && faceRecorderCreated.current === false) {
      // console.log("No recorder yet, creating one now");
      faceRecorderCreated.current = true;
      const recorder = await VideoRecorder.create(
        videoElement,
        facePhotoRef.current
      );

      faceRecorderRef.current = recorder;
      const socket = faceSocketRef.current;
      if (socket && socket.readyState === WebSocket.OPEN) {
        // console.log("Socket open, will use the new recorder");
        await capturePhoto();
      } else {
        console.warn("No socket available for sending photos");
      }
    }
  }

  async function capturePhoto() {
    const recorder = faceRecorderRef.current;

    if (!recorder) {
      // console.error("No recorder found");
      return;
    }

    const photoBlob = await recorder.takePhoto();
    faceSendRequest(photoBlob);
  }

  async function faceSendRequest(photoBlob: Blob) {
    const socket = faceSocketRef.current;

    if (!socket) {
      // console.error("No socket found");
      return;
    }

    const encodedBlob = await blobToBase64(photoBlob);
    const requestData = JSON.stringify({
      data: encodedBlob,
      models: {
        face: {},
      },
    });

    if (socket.readyState === WebSocket.OPEN) {
      socket.send(requestData);
    } else {
      console.error("Socket connection not open. Will not capture a photo");
      socket.close();
    }
  }

  // async function modelsConnect() {
  //   const endpointUrl = `wss://api.hume.ai/v0/stream/models`;
  //   const socketUrl = `${endpointUrl}?apikey=${apiKey}`;
  //   setExpressionStatus(`Connecting to server...`);
  //   setFaceStatus(`Connecting to server...`);
  //   const socket = new WebSocket(socketUrl);
  //   modelsSocketRef.current = socket;

  //   socket.onopen = async () => {
  //     setExpressionStatus("");
  //     setFaceStatus("");
  //     // Start audio recorder for prosody
  //     expression_recorderRef.current = await AudioRecorder.create();
  //     // Start prosody loop
  //     (async () => {
  //       while (expression_mountRef.current) {
  //         const blob = await expression_recorderRef.current!.record(recordingLengthMs);
  //         audioBufferRef.current.push(blob);
  //         if (serverReadyRef.current) {
  //           modelsSendProsodyRequest();
  //         }
  //       }
  //     })();
  //     // If face recorder already exists and socket open, start capture loop via existing logic
  //     if (faceRecorderRef.current) {
  //       await capturePhotoUnified();
  //     }
  //   };

  //   socket.onmessage = async (event: MessageEvent) => {
  //     const response = JSON.parse(event.data);
  //     const error = response.error;
  //     if (error) {
  //       setExpressionStatus(error);
  //       setFaceStatus(error);
  //       // console.error(error);
  //       modelsStopEverything();
  //       return;
  //     }

  //     // Prosody branch
  //     const newPredictions: AudioPrediction[] = response[modelName]?.predictions || [];
  //     if (newPredictions.length !== 0 || response[modelName]) {
  //       setPredictions(newPredictions);
  //       if (newPredictions.length === 0) {
  //         setExpressionStatus("No speech detected");
  //         // Update fusion with empty prosody emotions when no speech detected
  //         const currentFace = faceEmotions || [];
  //         if (fusionInitialized) {
  //           updateFusionEmotions(currentFace, []);
  //         }
  //       } else {
  //         const prosodyEmotions = newPredictions[0]?.emotions || [];
  //         updateProsodyEmotions(prosodyEmotions);
  //         const currentFace = faceEmotions || [];
  //         const kalman = getCurrentResult();
  //         if (kalman) updateHSMMEmotions(currentFace, prosodyEmotions, kalman);
          
  //         // Update Phase-1 Fusion Engine with voice activity
  //         if (fusionInitialized) {
  //           updateFusionEmotions(currentFace, prosodyEmotions);
  //         }
  //       }
  //       if (audioBufferRef.current.length > 0) {
  //         modelsSendProsodyRequest();
  //       } else {
  //         serverReadyRef.current = true;
  //       }
  //     }

  //     // Face branch
  //     const facePredictions: FacePrediction[] = response.face?.predictions || [];
  //     const faceWarning = response.face?.warning || "";
  //     if (response.face) {
  //       if (facePredictions.length === 0) {
  //         setFaceStatus(faceWarning.replace(".", ""));
  //         setFaceEmotions([]);
  //       }
  //       const newTrackedFaces: TrackedFace[] = [];
  //       facePredictions.forEach(async (pred: FacePrediction, dataIndex: number) => {
  //         newTrackedFaces.push({ boundingBox: pred.bbox });
  //         if (dataIndex === 0) {
  //           const newEmotions = pred.emotions;
  //           setFaceEmotions(newEmotions);
  //           updateFaceEmotions(newEmotions);
  //           const currentProsody = predictions.length > 0 ? predictions[0]?.emotions || [] : [];
  //           const kalman = getCurrentResult();
  //           if (kalman) updateHSMMEmotions(newEmotions, currentProsody, kalman);
            
  //           // Update Phase-1 Fusion Engine
  //           if (fusionInitialized) {
  //             updateFusionEmotions(newEmotions, currentProsody);
  //           }
  //         }
  //       });
  //       setTrackedFaces(newTrackedFaces);
  //       await capturePhotoUnified();
  //     }
  //   };

  //   socket.onclose = () => {
  //     if (expression_mountRef.current || faceMountRef.current) {
  //       setExpressionStatus("Reconnecting");
  //       setFaceStatus("Reconnecting");
  //       modelsConnect();
  //     }
  //   };

  //   socket.onerror = (event: Event) => {
  //     console.error("Models socket error:", event);
  //     setExpressionStatus("Connection error");
  //     setFaceStatus("Connection error");
  //   };
  // }

  // function modelsStopEverything() {
  //   expression_mountRef.current = false;
  //   faceMountRef.current = false;
  //   const socket = modelsSocketRef.current;
  //   if (socket) {
  //     socket.close();
  //     modelsSocketRef.current = null;
  //   }
  //   const recorder = expression_recorderRef.current;
  //   if (recorder) {
  //     recorder.stopRecording();
  //     expression_recorderRef.current = null;
  //   }
  //   const vrec = faceRecorderRef.current;
  //   if (vrec) {
  //     vrec.stopRecording();
  //     faceRecorderRef.current = null;
  //     faceRecorderCreated.current = false;
  //   }
  // }

  // async function modelsSendProsodyRequest() {
  //   const socket = modelsSocketRef.current;
  //   if (!socket) return;
  //   if (socket.readyState === WebSocket.OPEN) {
  //     const combinedBlob = new Blob(audioBufferRef.current);
  //     serverReadyRef.current = false;
  //     audioBufferRef.current = [];
  //     const encodedBlob = await blobToBase64(combinedBlob);
  //     const request = JSON.stringify({
  //       data: encodedBlob,
  //       models: { [modelName]: {} },
  //       stream_window_ms: streamWindowLengthMs,
  //     });
  //     socket.send(request);
  //   }
  // }

  // async function capturePhotoUnified() {
  //   const recorder = faceRecorderRef.current;
  //   const socket = modelsSocketRef.current;
  //   if (!recorder || !socket) return;
  //   const photoBlob = await recorder.takePhoto();
  //   await faceSendRequestUnified(photoBlob);
  // }

  // async function faceSendRequestUnified(photoBlob: Blob) {
  //   const socket = modelsSocketRef.current;
  //   if (!socket) return;
  //   const encodedBlob = await blobToBase64(photoBlob);
  //   const requestData = JSON.stringify({ data: encodedBlob, models: { face: {} } });
  //   if (socket.readyState === WebSocket.OPEN) {
  //     socket.send(requestData);
  //   } else {
  //     console.error("Models socket not open");
  //     socket.close();
  //   }
  // }

  if (!apiKey || !configId) return null;

  return (
    <div
      className="flex flex-col h-screen w-full relative"
      style={{
        backgroundImage: "url('/background.png')",
        backgroundSize: "cover",
        backgroundPosition: "center top",
        backgroundRepeat: "no-repeat",
      }}
    >
      <div className="absolute top-[100px] right-0">
        <div className="md:flex">
          <FaceTrackedVideo
            className="mb-6"
            onVideoReady={onVideoReady}
            trackedFaces={trackedFaces}
            width={500}
            height={375}
          />
        </div>
        <canvas className="hidden" ref={facePhotoRef}></canvas>
      </div>
      {/* Background overlay */}
      <div className="absolute inset-0 bg-gradient-to-br from-black/40 via-black/20 to-black/40"></div>
      <div className="absolute inset-0 bg-black/10 backdrop-blur-[1px]"></div>

      {/* Header Section */}
      <div className="relative z-10 bg-gradient-to-r from-blue-600/90 to-purple-600/90 backdrop-blur-sm py-2 px-4 shadow-lg border-b border-white/20">
        <div className="container mx-auto px-4">
          <div className="flex items-center justify-between">
            {/* Logo */}
            <div className="flex items-center">
              <Image
                src="/logo.png"
                alt="Logo"
                width={50}
                height={25}
                className="h-6 w-auto"
                priority
              />
            </div>

            {/* Connection Status */}
            <div className="flex items-center space-x-2 bg-white/20 backdrop-blur-sm rounded-lg px-3 py-1 border border-white/30">
              <div
                className={`w-2 h-2 rounded-full ${
                  connectionStatus === "connected"
                    ? "bg-green-500 animate-pulse shadow-lg shadow-green-500/50"
                    : connectionStatus === "connecting"
                    ? "bg-yellow-500 animate-ping shadow-lg shadow-yellow-500/50"
                    : connectionStatus === "error"
                    ? "bg-red-500 animate-bounce shadow-lg shadow-red-500/50"
                    : "bg-gray-400"
                }`}
              />
              <span className={`font-medium text-sm ${getStatusColor()}`}>
                {getStatusText()}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Error Banner */}
      {errorMessage && (
        <div className="relative z-10 bg-red-600/80 text-white text-sm px-4 py-2 border-b border-white/20">
          <div className="container mx-auto px-4">{errorMessage}</div>
        </div>
      )}

      {/* Participants Bar */}
      <div className="relative z-10 bg-white/10 backdrop-blur-sm py-2 px-4 border-b border-white/20 max-h-[500px]">
        <div className="container mx-auto px-4">
          <div className="flex items-center justify-between">
            {/* User Info */}
            <div className="flex items-center space-x-2">
              <div className="relative">
                <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-full border-2 border-white shadow-lg flex items-center justify-center text-sm">
                  👨‍💼
                </div>
                <div className="absolute -bottom-0.5 -right-0.5 w-2 h-2 bg-green-500 rounded-full border border-white animate-pulse"></div>
              </div>
              <div>
                <h3 className="font-bold text-white text-xs">Robert</h3>
                <p className="text-xs text-white/70">You</p>
              </div>
            </div>

            {/* AI Info */}
            <div className="flex items-center space-x-2">
              <div>
                <h3 className="font-bold text-white text-xs text-right">
                  Freja
                </h3>
                <p className="text-xs text-white/70 text-right">AI Assistant</p>
              </div>
              <div className="relative">
                <Image
                  src="/chatuser.png"
                  alt="Freja"
                  width={32}
                  height={32}
                  className="w-8 h-8 rounded-full border-2 border-white shadow-lg"
                />
                <div
                  className={`absolute -bottom-0.5 -right-0.5 w-2 h-2 rounded-full border border-white ${
                    isConnected ? "bg-purple-500 animate-pulse" : "bg-gray-400"
                  }`}
                ></div>
              </div>
            </div>
            
            {/* VAD Status */}
            <div className="flex items-center space-x-2 bg-white/10 backdrop-blur-sm rounded-lg px-2 py-1 border border-white/20">
              <div className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`}></div>
              <span className="text-xs text-white/80">
                {isConnected ? 'Voice Active' : 'Voice Inactive'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Conversation Area */}
      <div className="relative z-10 flex-1 flex flex-col overflow-hidden">
        <div
          ref={transcriptRef}
          className="flex-1 overflow-y-auto px-4 py-6 space-y-3 custom-scrollbar"
        >
          <div className="container mx-auto px-4 max-w-3xl h-full">
            {transcript.length === 0 ? (
              <div className="flex flex-col items-center justify-center h-full text-center">
                <div />
              </div>
            ) : (
              transcript.map((message, index) => {
                const isUser = message.startsWith("Robert:");
                const speaker = isUser ? "Robert" : "Freja";
                const content = message
                  .substring(message.indexOf(":") + 1)
                  .trim();

                return (
                  <div
                    key={index}
                    className={`flex mb-4 animate-fade-in ${
                      isUser ? "justify-end" : "justify-start"
                    }`}
                  >
                    <div
                      className={`flex items-start space-x-2 max-w-sm lg:max-w-md ${
                        isUser ? "flex-row-reverse space-x-reverse" : ""
                      }`}
                    >
                      <div className="flex-shrink-0">
                        {isUser ? (
                          <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-full border-2 border-white shadow-lg flex items-center justify-center text-sm">
                            👨‍💼
                          </div>
                        ) : (
                          <Image
                            src="/chatuser.png"
                            alt={speaker}
                            width={32}
                            height={32}
                            className="w-8 h-8 rounded-full border-2 border-white shadow-lg"
                          />
                        )}
                      </div>
                      <div
                        className={`rounded-xl px-4 py-3 shadow-lg backdrop-blur-sm border border-white/20 ${
                          isUser
                            ? "bg-gradient-to-r from-blue-500/90 to-blue-600/90 text-white"
                            : "bg-gradient-to-r from-purple-500/90 to-pink-500/90 text-white"
                        }`}
                      >
                        <p className="text-xs font-semibold mb-1 opacity-90">
                          {speaker}
                        </p>
                        <p className="text-sm leading-relaxed">{content}</p>
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* Control Button Footer */}
      <div className="relative z-10 bg-white/10 backdrop-blur-sm py-3 px-4 border-t border-white/20">
        <div className="container mx-auto px-4 flex justify-center">
          {!isConnected ? (
            <Button
              onClick={handleConnect}
              disabled={connectionStatus === "connecting"}
              variant="primary"
              size="lg"
              className="flex items-center space-x-2 px-6 py-3 text-base font-bold bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 transform hover:scale-105 transition-all duration-300 shadow-xl rounded-lg border-2 border-white/30"
            >
              <Phone className="w-5 h-5" />
              <span>
                {connectionStatus === "connecting"
                  ? "Connecting..."
                  : "Start Voice Chat"}
              </span>
            </Button>
          ) : (
            <Button
              onClick={handleDisconnect}
              variant="secondary"
              size="lg"
              className="flex items-center space-x-2 px-6 py-3 text-base font-bold bg-gradient-to-r from-red-500 to-pink-500 hover:from-red-600 hover:to-pink-600 text-white transform hover:scale-105 transition-all duration-300 shadow-xl rounded-lg border-2 border-white/30"
            >
              <PhoneOff className="w-5 h-5" />
              <span>End Call</span>
            </Button>
          )}
        </div>
      </div>
      {/* Kalman Filter Results */}
      {/* <div className="w-full z-10 p-4">
        <KalmanEmotionDisplay result={filteredResult} className="w-full" />
      </div> */}

      {/* HSMM Results */}
      {/* <div className="w-full z-10 p-4">
        <HSMMEmotionDisplay 
          result={hsmmResult} 
          fusionWeights={fusionWeights} 
          className="w-full" 
        />
      </div> */}

      {/* Phase-1 Fusion Engine Results */}
      {/* <div className="w-full z-10 p-4">
        <FusionEmotionDisplay 
          result={fusionResult} 
          className="w-full" 
        />
      </div> */}

      {/* TTS Settings and System Prompt Display */}
      {/* <div className="w-full z-10 p-4">
        <div className="bg-white/10 backdrop-blur-sm rounded-lg p-4 border border-white/20">
          <h3 className="text-white font-semibold mb-2">TTS Settings & System Prompt</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <h4 className="text-white/80 text-sm font-medium mb-1">TTS Settings</h4>
              {ttsSettings ? (
                <div className="text-xs text-white/70 space-y-1">
                  <p>Voice: {ttsSettings.voice}</p>
                  <p>Speed: {ttsSettings.speed.toFixed(2)}</p>
                  <p>Pitch: {ttsSettings.pitch.toFixed(2)}</p>
                  <p>Volume: {ttsSettings.volume.toFixed(2)}</p>
                  <p>Emotion: {ttsSettings.metadata.emotion}</p>
                  <p>Confidence: {(ttsSettings.metadata.confidence * 100).toFixed(1)}%</p>
                </div>
              ) : (
                <p className="text-white/50 text-xs">No TTS settings available</p>
              )}
            </div>
            <div>
              <h4 className="text-white/80 text-sm font-medium mb-1">System Prompt</h4>
              <div className="text-xs text-white/70 max-h-32 overflow-y-auto">
                <p className="whitespace-pre-wrap">{systemPrompt}</p>
              </div>
            </div>
          </div>
        </div>
      </div> */}

      {/* Observability Metrics Display */}
      {/* <div className="w-full z-10 p-4">
        <div className="bg-white/10 backdrop-blur-sm rounded-lg p-4 border border-white/20">
          <h3 className="text-white font-semibold mb-2">Observability Metrics</h3>
          {metrics ? (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
              <div className="text-white/70">
                <p className="font-medium">State Switches</p>
                <p className="text-white">{metrics.stateSwitchesTotal}</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Fallback Activations</p>
                <p className="text-white">{metrics.fallbackActivationsTotal}</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">State Probability</p>
                <p className="text-white">{(metrics.currentStateProbability * 100).toFixed(1)}%</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Covariance Trace</p>
                <p className="text-white">{metrics.kalmanCovarianceTrace.toFixed(3)}</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Face Weight</p>
                <p className="text-white">{(metrics.fusionFaceWeight * 100).toFixed(0)}%</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Voice Weight</p>
                <p className="text-white">{(metrics.fusionVoiceWeight * 100).toFixed(0)}%</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Avg Latency</p>
                <p className="text-white">{metrics.averageLatencyMs.toFixed(1)}ms</p>
              </div>
              <div className="text-white/70">
                <p className="font-medium">Avg Uncertainty</p>
                <p className="text-white">{metrics.averageUncertainty.toFixed(3)}</p>
              </div>
            </div>
          ) : (
            <p className="text-white/50 text-xs">No metrics available</p>
          )}
        </div>
      </div> */}

      {/* Raw Emotion Data */}
      <div className="w-full h-[100px] bg-gray-100 z-10 text-black p-5 rounded-md">
        <div className="flex gap-2 w-full h-full">
          <div className="flex-1 flex flex-col gap-2 border-r-2 border-black">
            <p className="text-md text-center font-semibold">Raw Voice Expression</p>
            <div className="flex gap-2">
              {extractTopThreeEmotions(voiceEmotionsRef.current).map((emotion, index) => (
                <div className="flex gap-2 w-full items-center" key={index}>
                  <p className="flex-1 text-md">{emotion.name} :</p>
                  <p className="flex-1 text-md">{emotion.score}</p>
                </div>
              ))}
            </div>
          </div>
          <div className="flex-1 flex flex-col gap-2">
            <p className="text-md text-center font-semibold">Raw Face Expression</p>
            <div className="flex gap-2">
              {extractTopThreeEmotions(faceEmotionsRef.current).map((emotion, index) => (
                <div className="flex gap-2 w-full items-center" key={index}>
                  <p className="flex-1 text-md">{emotion.name} :</p>
                  <p className="flex-1 text-md">{emotion.score}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>


      {/* Custom styles */}
      <style jsx global>{`
        .custom-scrollbar {
          scrollbar-width: thin;
          scrollbar-color: rgba(255, 255, 255, 0.3) transparent;
        }

        .custom-scrollbar::-webkit-scrollbar {
          width: 8px;
        }

        .custom-scrollbar::-webkit-scrollbar-track {
          background: rgba(255, 255, 255, 0.1);
          border-radius: 10px;
        }

        .custom-scrollbar::-webkit-scrollbar-thumb {
          background: rgba(255, 255, 255, 0.3);
          border-radius: 10px;
          transition: background 0.3s ease;
        }

        .custom-scrollbar::-webkit-scrollbar-thumb:hover {
          background: rgba(255, 255, 255, 0.5);
        }

        @keyframes fade-in {
          from {
            opacity: 0;
            transform: translateY(20px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        .animate-fade-in {
          animation: fade-in 0.5s ease-out;
        }
      `}</style>
    </div>
  );
}
