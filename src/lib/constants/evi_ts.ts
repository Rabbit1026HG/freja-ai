import {
  AssistantMessage,
  UserMessage,
} from "hume/api/resources/empathicVoice";
import { HumeClient } from "hume";
import type { ChatSocket } from "hume/api/resources/empathicVoice/resources/chat";
import {
  convertBlobToBase64,
  ensureSingleValidAudioTrack,
  getAudioStream,
  getBrowserSupportedMimeType,
  MimeType,
} from "hume";
import { Emotion } from "@/types";

export function extractTopThreeEmotions(emotions: Emotion[]): Emotion[] {
  const sortedData = emotions.sort((a, b) => b.score - a.score);
  const topThreeEmotions = sortedData.slice(0, 3).map((item) => ({
    name: item.name,
    score: Number(item.score.toFixed(3)),
  }));
  return topThreeEmotions;
}

let client: HumeClient | null = null;

function getClient(apiKey: string): HumeClient {
  if (!client) {
    client = new HumeClient({ apiKey });
  }
  return client;
}

export function connectEVI(
  apiKey: string,
  handlers: ChatSocket.EventHandlers,
  configId?: string
): ChatSocket {
  if (!apiKey) {
    throw new Error("VITE_HUME_API_KEY is not set.");
  }

  const client = getClient(apiKey);
  const socket = client.empathicVoice.chat.connect({
    configId: configId,
    verboseTranscription: true,
  });

  socket.on("open", handlers.open);
  socket.on("message", handlers.message);
  socket.on("error", handlers.error);
  socket.on("close", handlers.close);

  return socket;
}

export async function startAudioCapture(
  socket: ChatSocket,
  timeSliceMs = 80
): Promise<MediaRecorder> {
  const mimeTypeResult = getBrowserSupportedMimeType();
  const mimeType = mimeTypeResult.success
    ? mimeTypeResult.mimeType
    : MimeType.WEBM;

  const micAudioStream = await getAudioStream();
  ensureSingleValidAudioTrack(micAudioStream);

  const recorder = new MediaRecorder(micAudioStream, { mimeType });
  recorder.ondataavailable = async (e: BlobEvent) => {
    if (e.data.size > 0 && socket.readyState === WebSocket.OPEN) {
      const data = await convertBlobToBase64(e.data);
      socket.sendAudioInput({ data });
    }
  };
  recorder.onerror = (e) => console.error("MediaRecorder error:", e);
  recorder.start(timeSliceMs);

  return recorder;
}
