-- Migration 006: end-of-turn wait and delivery timings per turn (docs/FOUNDATION_PLAN.md,
-- section M). Delivery and client fields may be filled after the row is written.
ALTER TABLE turn_metrics ADD COLUMN vad_endpoint_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN delivery_first_frame_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN delivery_playback_end_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_first_frame_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_playback_end_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_rtc_audio_jitter_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_rtc_video_jitter_ms REAL;
