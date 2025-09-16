let nextTimestamp = 0;
export function sleep(delay: number) {
  return new Promise((resolve) => setTimeout(resolve, delay));
}
/* eslint-disable @typescript-eslint/no-explicit-any */
export const audioChunks: Uint8Array[] = []; // stores Uint8Array decoded from base64 chunks
let accumulatedLength = 0;

export function appendBase64AudioChunk(base64Chunk: string) {
  // Decode base64 chunk to binary Uint8Array
  const binaryString = atob(base64Chunk);
  const chunkBytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i++) {
    chunkBytes[i] = binaryString.charCodeAt(i);
  }

  audioChunks.push(chunkBytes);
  accumulatedLength += chunkBytes.length;
}

export function getAccumulatedAudioBuffer() {
  // Create a new Uint8Array with total length
  const combined = new Uint8Array(accumulatedLength);
  let offset = 0;
  for (const chunk of audioChunks) {
    combined.set(chunk, offset);
    offset += chunk.length;
  }
  return combined.buffer;
}

export function clearAudioChunks() {
  audioChunks.length = 0;
  accumulatedLength = 0;
}







export const getOriginalMediaStream = (bytes: Uint8Array<ArrayBuffer>
) => {

  // // Decode base64 to binary
  // const binaryString = atob(data);
  // const bytes = new Uint8Array(binaryString.length);
  // for (let i = 0; i < binaryString.length; i++) {
  //   bytes[i] = binaryString.charCodeAt(i);
  // }

  // Create blob and audio element
  const audioBlob = new Blob([bytes], { type: 'audio/wav' });
  const audioElem = new Audio(URL.createObjectURL(audioBlob));

  audioElem.muted = true;
  audioElem.volume = 0;
  audioElem.play();
  const stream: MediaStream = (audioElem as any).captureStream();
  return stream;
}
export const getMediaStream = () => {

  // // 1. Create an AudioContext.
  // const audioContext = new window.AudioContext();

  // // 2. Create a MediaStreamAudioDestinationNode to capture audio.
  // const streamDestination = audioContext.createMediaStreamDestination();

  // // 3. The output stream for Trulience is available on the destination node.
  // const customAudioStream = streamDestination.stream;

  // Create audio track generator
  const generator = new (window as any).MediaStreamTrackGenerator({
    kind: "audio",
  });
  // const generator = new MediaStreamTrackGenerator({ kind: 'audio' });
  const writableStream = generator.writable;

  // Convert writable to writer
  const writer = writableStream.getWriter();

  // Media stream from generated track
  const stream = new MediaStream([generator]);
  // Player usage
  const audioElem = new Audio();
  audioElem.srcObject = stream;
  audioElem.play();
  return { stream, writer };

  // // Decode base64 to binary
  // const binaryString = atob(msg.data);
  // const bytes = new Uint8Array(binaryString.length);
  // for (let i = 0; i < binaryString.length; i++) {
  //   bytes[i] = binaryString.charCodeAt(i);
  // }

  // // Create blob and audio element
  // const audioBlob = new Blob([bytes], { type: 'audio/wav' });
  // const audioElem = new Audio(URL.createObjectURL(audioBlob));

  // // audioElem.muted = true;
  // // audioElem.volume = 0;
  // audioElem.play();
  // const stream: MediaStream = (audioElem as any).captureStream();
  // return stream;
};
export async function writeChunk(
  writer: WritableStreamDefaultWriter<AudioData | VideoFrame>,
  data: string
) {
  const binaryString = atob(data);
  const bytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  const audioContext = new AudioContext();

  //   const destination = audioContext.createMediaStreamDestination()
  // destination.stream


  const audioBuffer = await audioContext.decodeAudioData(bytes.buffer);

  const planarData = audioBufferToPlanarFloat32(audioBuffer);

  const durationUs = (audioBuffer.length / audioBuffer.sampleRate) * 1e6;
  const audioData = new AudioData({
    format: "f32-planar",
    sampleRate: audioBuffer.sampleRate,
    numberOfChannels: audioBuffer.numberOfChannels,
    numberOfFrames: audioBuffer.length,
    data: planarData.buffer,

    timestamp: nextTimestamp,

    transfer: [planarData.buffer],

    // format: 'f32', sampleRate: 48000, numberOfFrames: planarData.length, numberOfChannels: 1,
    // data: planarData.buffer, transfer: [planarData.buffer]

  });
  console.log("HERE", audioData)
  nextTimestamp += durationUs;
  await writer.write(audioData);
  audioData.close()
}
function audioBufferToPlanarFloat32(
  audioBuffer: AudioBuffer
): Float32Array<ArrayBuffer> {
  const numberOfChannels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const result = new Float32Array(length * numberOfChannels);

  for (let channel = 0; channel < numberOfChannels; channel++) {
    const channelData = audioBuffer.getChannelData(channel);
    // Place the channel data sequentially for planar format
    result.set(channelData, channel * length);
  }

  return result;
}
