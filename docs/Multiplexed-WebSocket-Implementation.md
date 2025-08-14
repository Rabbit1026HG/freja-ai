# Multiplexed WebSocket Implementation for Hume AI

## Overview

This implementation consolidates three separate WebSocket connections (voice chat, prosody analysis, and face analysis) into a single multiplexed WebSocket connection to Hume's API. This approach provides better efficiency, reduced connection overhead, and improved reliability.

## Key Features

### Single Connection Architecture

- **One WebSocket**: Instead of 3 separate connections, we use a single WebSocket to `wss://api.hume.ai/v0/stream/models`
- **Message Types**: Uses `{type: "chunk"|"frame"|"keepalive", seq, data}` format
- **Sequence Numbers**: Each message has a sequential number for tracking and potential resume functionality
- **Keep-alive**: Sends keep-alive messages every 10 seconds to maintain connection

### Audio Specifications

- **Sample Rate**: 16 kHz PCM audio
- **Chunk Size**: 160ms audio chunks
- **Format**: Mono channel audio
- **Codec**: H.264 baseline compatible

### Video Specifications

- **Resolution**: 720p (1280x720)
- **Frame Rate**: 15 fps
- **Format**: JPEG frames captured from webcam
- **Quality**: 80% JPEG compression

## Implementation Details

### Message Structure

```typescript
interface MultiplexedMessage {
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
```

### Response Structure

```typescript
interface MultiplexedResponse {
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
```

### Key Classes

#### MultiplexedHumeSocket

- Manages the single WebSocket connection
- Handles automatic reconnection with exponential backoff
- Coordinates audio and video streaming
- Manages keep-alive messages

#### AudioRecorder

- Records 16 kHz mono audio
- Streams 160ms chunks
- Handles audio format compatibility

#### VideoRecorder

- Captures 720p video at 15 fps
- Converts frames to JPEG blobs
- Manages webcam permissions

## Benefits Over Previous Implementation

### 1. Connection Efficiency

- **Before**: 3 separate WebSocket connections
- **After**: 1 multiplexed connection
- **Result**: Reduced server load, lower latency, better resource utilization

### 2. Reliability

- **Before**: If one connection fails, others continue but data is incomplete
- **After**: Single connection with automatic reconnection and sequence tracking
- **Result**: More consistent data flow and better error recovery

### 3. Bandwidth Optimization

- **Before**: Multiple connection overheads
- **After**: Single connection with optimized message batching
- **Result**: Lower bandwidth usage and better performance

### 4. Simplified State Management

- **Before**: Managing 3 separate connection states
- **After**: Single connection state with unified error handling
- **Result**: Cleaner code and easier debugging

## Usage

### Basic Setup

```typescript
import { MultiplexedHumeSocket } from "@/lib/constants/multiplexed_hume";

const socket = new MultiplexedHumeSocket(apiKey, configId);

await socket.connect({
  onMessage: (response) => {
    // Handle prosody, face, and EVI responses
    if (response.models?.prosody) {
      // Handle voice emotion analysis
    }
    if (response.models?.face) {
      // Handle face emotion analysis
    }
    if (response.models?.evi) {
      // Handle voice chat responses
    }
  },
  onError: (error) => {
    console.error("Connection error:", error);
  },
  onStatusChange: (status) => {
    console.log("Status:", status);
  },
});
```

### Video Integration

```typescript
// Initialize video recorder when video element is ready
await socket.initializeVideoRecorder(videoElement, canvasElement);
```

### Cleanup

```typescript
// Disconnect and clean up resources
socket.disconnect();
```

## Technical Specifications

### Audio Streaming

- **Format**: 16 kHz PCM mono
- **Chunk Duration**: 160ms
- **Encoding**: Base64
- **Models**: prosody, evi

### Video Streaming

- **Resolution**: 1280x720 (720p)
- **Frame Rate**: 15 fps
- **Format**: JPEG
- **Quality**: 80%
- **Models**: face

### Connection Management

- **Keep-alive Interval**: 10 seconds
- **Max Reconnection Attempts**: 3
- **Reconnection Backoff**: Exponential (1s, 2s, 3s)
- **Sequence Tracking**: Incremental sequence numbers

## Performance Considerations

### Bandwidth Targets

- **Audio**: ~16 kbps (16 kHz mono PCM)
- **Video**: ~500 kbps (720p 15fps JPEG)
- **Total**: ~516 kbps + overhead

### Latency Optimization

- **Audio Chunks**: 160ms for real-time processing
- **Video Frames**: 67ms intervals (15 fps)
- **Keep-alive**: 10s to maintain connection

### Memory Management

- **Audio Buffers**: Minimal buffering for real-time streaming
- **Video Frames**: Single frame capture and send
- **Connection State**: Lightweight state tracking

## Error Handling

### Connection Errors

- Automatic reconnection with exponential backoff
- Maximum 3 reconnection attempts
- Clear error messages for debugging

### Media Errors

- Graceful fallback for unsupported audio/video formats
- Permission handling for camera/microphone access
- Resource cleanup on errors

### API Errors

- Structured error responses from Hume API
- Error propagation to UI components
- Retry logic for transient failures

## Future Enhancements

### Resume Functionality

- Sequence number tracking for message resumption
- Buffering of missed messages during reconnection
- State synchronization after reconnection

### Adaptive Quality

- Dynamic video quality based on bandwidth
- Audio quality adjustment for network conditions
- Automatic fallback to lower quality when needed

### Enhanced Monitoring

- Connection health metrics
- Performance analytics
- Real-time bandwidth monitoring

## Conclusion

The multiplexed WebSocket implementation provides a more efficient, reliable, and maintainable solution for integrating with Hume's AI services. By consolidating multiple data streams into a single connection, we achieve better performance, reduced complexity, and improved user experience.
