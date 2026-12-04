"""Optional WebRTC media-plane transport for open-speaker browser Echo Cancellation."""

from talking_head.transport.webrtc import (
    MediaSyncBridge,
    WebRTCManager,
    is_webrtc_available,
    resample_pcm16_mono,
)

__all__ = [
    "MediaSyncBridge",
    "WebRTCManager",
    "is_webrtc_available",
    "resample_pcm16_mono",
]
