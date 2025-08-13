"use client";
import Image from "next/image";
import { useEffect, useRef, useState } from "react";
import Button from "@/components/ui/Button";
import { Phone, PhoneOff } from "lucide-react";
// Hume ts modules
import { EVIWebAudioPlayer } from "hume";
// import type {
//   ChatSocket,
//   SubscribeEvent,
// } from "hume/api/resources/empathicVoice/resources/chat";
// import type { CloseEvent } from "hume/core/websocket/events";
// import { AudioPrediction, Emotion, FacePrediction, TrackedFace } from "@/types";
import {  Emotion, TrackedFace } from "@/types";
import { FaceTrackedVideo } from "@/components/voice/FaceTrackedVideo";
import { useEmotionKalmanFilter } from "@/hooks/useEmotionKalmanFilter";
import { KalmanEmotionDisplay } from "@/components/voice/KalmanEmotionDisplay";
import { 
  MultiplexedHumeSocket, 
  MultiplexedResponse, 
  extractTopThreeEmotions 
} from "@/lib/constants/multiplexed_hume";

type ConnectionStatus = "disconnected" | "connecting" | "connected" | "error";

export default function VoiceMultiplexed() {
  const apiKey = process.env.NEXT_PUBLIC_HUME_API_KEY!;
  const configId = process.env.NEXT_PUBLIC_HUME_CONFIG_ID!;
  const [isConnected, setIsConnected] = useState(false);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("disconnected");
  const [transcript, setTranscript] = useState<string[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Kalman filter for emotion smoothing
  const {
    filteredResult,
    updateFaceEmotions,
    updateProsodyEmotions,
    resetFilter,
  } = useEmotionKalmanFilter(0.01, 0.1);

  // Multiplexed WebSocket manager
  const multiplexedSocketRef = useRef<MultiplexedHumeSocket | null>(null);
  const playerRef = useRef<EVIWebAudioPlayer | null>(null);
  const facePhotoRef = useRef<HTMLCanvasElement | null>(null);

  // State for different data streams
  const [prosodyEmotions, setProsodyEmotions] = useState<Emotion[]>([]);
  const [faceEmotions, setFaceEmotions] = useState<Emotion[]>([]);
  const [trackedFaces, setTrackedFaces] = useState<TrackedFace[]>([]);
  const [status, setStatus] = useState("");

  // Auto-scroll transcript
  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [transcript]);

  // Ensure we clean up when component unmounts
  useEffect(() => {
    return () => {
      try {
        handleDisconnect();
      } catch {}
    };
  }, []);

  const handleConnect = async () => {
    if (isConnected || connectionStatus === "connecting") return;
    
    setConnectionStatus("connecting");
    setErrorMessage(null);
    resetFilter();

    try {
      // Initialize the multiplexed socket
      multiplexedSocketRef.current = new MultiplexedHumeSocket(apiKey, configId);
      
      await multiplexedSocketRef.current.connect({
        onMessage: handleMultiplexedMessage,
        onError: handleMultiplexedError,
        onStatusChange: handleStatusChange,
      });

      // Initialize audio player for EVI responses
      if (!playerRef.current) {
        playerRef.current = new EVIWebAudioPlayer();
        await playerRef.current.init();
      }

      setIsConnected(true);
      setConnectionStatus("connected");
      setErrorMessage(null);
    } catch (error) {
      console.error("Failed to connect:", error);
      setConnectionStatus("error");
      setErrorMessage("Failed to connect to Hume API. Please check your API key and try again.");
    }
  };

  const handleDisconnect = async () => {
    try {
      multiplexedSocketRef.current?.disconnect();
      multiplexedSocketRef.current = null;

      playerRef.current?.dispose();
      playerRef.current = null;

      setTranscript([]);
      setProsodyEmotions([]);
      setFaceEmotions([]);
      setTrackedFaces([]);
      setErrorMessage(null);
      resetFilter();
    } finally {
      setConnectionStatus("disconnected");
      setIsConnected(false);
    }
  };

  const handleMultiplexedMessage = (response: MultiplexedResponse) => {
    try {
      // Handle prosody (voice emotion) responses
      if (response.models?.prosody?.predictions) {
        const predictions = response.models.prosody.predictions;
        if (predictions.length > 0) {
          const emotions = predictions[0].emotions || [];
          setProsodyEmotions(emotions);
          updateProsodyEmotions(emotions);
        }
      }

      // Handle face emotion responses
      if (response.models?.face?.predictions) {
        const predictions = response.models.face.predictions;
        if (predictions.length > 0) {
          const emotions = predictions[0].emotions || [];
          setFaceEmotions(emotions);
          updateFaceEmotions(emotions);

          // Update tracked faces for video overlay
          const newTrackedFaces: TrackedFace[] = predictions.map(pred => ({
            boundingBox: pred.bbox
          }));
          setTrackedFaces(newTrackedFaces);
        }
      }

      // Handle EVI (voice chat) responses
      if (response.models?.evi) {
        // This would handle voice chat responses
        // The exact structure depends on how EVI responses are formatted
        console.log("EVI response:", response.models.evi);
      }

      // Handle errors
      if (response.error) {
        console.error("API Error:", response.error);
        setErrorMessage(`API Error: ${response.error}`);
      }

    } catch (error) {
      console.error("Error processing multiplexed message:", error);
      setErrorMessage("Error processing server response");
    }
  };

  const handleMultiplexedError = (error: string) => {
    console.error("Multiplexed socket error:", error);
    setErrorMessage(error);
    setConnectionStatus("error");
  };

  const handleStatusChange = (status: string) => {
    setStatus(status);
    console.log("Status:", status);
  };

  // Video ready handler
  const onVideoReady = async (videoElement: HTMLVideoElement) => {
    if (!multiplexedSocketRef.current || !facePhotoRef.current) return;

    try {
      await multiplexedSocketRef.current.initializeVideoRecorder(
        videoElement,
        facePhotoRef.current
      );
    } catch (error) {
      console.error("Failed to initialize video recorder:", error);
      setErrorMessage("Failed to initialize video recording");
    }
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

  // Extract top emotions for display
  const prosody_emotions_top = extractTopThreeEmotions(prosodyEmotions);
  const face_emotions_top = extractTopThreeEmotions(faceEmotions);

  if (!apiKey || !configId) return null;

  return (
    <div
      className="flex flex-col min-h-screen w-full relative"
      style={{
        // backgroundImage: "url('/background.png')",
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

      {/* Status Banner */}
      {status && (
        <div className="relative z-10 bg-blue-600/80 text-white text-sm px-4 py-2 border-b border-white/20">
          <div className="container mx-auto px-4">{status}</div>
        </div>
      )}

      {/* Participants Bar */}
      <div className="relative z-10 bg-white/10 backdrop-blur-sm py-2 px-4 border-b border-white/20">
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
          </div>
        </div>
      </div>

      {/* Conversation Area */}
      <div className="relative z-10 flex-1 flex flex-col overflow-hidden max-h-[500px]">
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
                  : "Start Multiplexed Voice Chat"}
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
      <div className="w-full z-10 p-4">
        <KalmanEmotionDisplay result={filteredResult} className="w-full" />
      </div>

      {/* Raw Emotion Data */}
      <div className="w-full h-[100px] bg-gray-100 z-10 text-black p-5 rounded-md">
        <div className="flex gap-2 w-full h-full">
          <div className="flex-1 flex flex-col gap-2 border-r-2 border-black">
            <p className="text-md text-center font-semibold">Raw Voice Expression</p>
            <div className="flex gap-2">
              {prosody_emotions_top.map((emotion, index) => (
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
              {face_emotions_top.map((emotion, index) => (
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