"use client";
import { TrulienceAvatar } from "@trulience/react-sdk";
import { useEffect, useRef } from "react";
/* eslint-disable @typescript-eslint/no-explicit-any */
const SyncLips = ({ mediaStream }: { mediaStream: MediaStream }) => {
  // your avatar id and token (if using an avatar that requires authentication)
  const config = {
    avatarId: "9093399301918639013",
    avatarToken:
      "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJUb2tlbiBmcm9tIGN1c3RvbSBzdHJpbmciLCJleHAiOjQ4NzU0MDAzNTV9.V6mF18dS0uMZQlu1rilAh7V14Cga-MQHABOpn4BNXfM_NSbqzorMWpmdHWMBbDre4E7xN3aV5ackTvuAEugiBg",
  };

  // handle trulience events
  const eventCallbacks = {
    "trl-chat": (data: any) => {
      console.log("trl", data);
    },
  };

  const avatarRef = useRef(null);
  useEffect(() => {
    if (!mediaStream) return;
    if (!avatarRef) return;
    const trulienceObj: TrulienceAvatar = (
      avatarRef?.current as any
    )?.getTrulienceObject();
    trulienceObj?.setMediaStream(mediaStream);
  }, [avatarRef.current, mediaStream]);

  return (
    <div>
      <TrulienceAvatar
        // mediaStream={mediaStream}
        ref={avatarRef}
        avatarId={config.avatarId}
        token={config.avatarToken}
        eventCallbacks={eventCallbacks}
        width="100%"
        height="500px"
      />
    </div>
  );
};

export default SyncLips;
