use thiserror::Error;

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("live audio capture is disabled (enable the `live-audio` Cargo feature)")]
    FeatureDisabled,
    #[error("no default audio input device found")]
    NoInputDevice,
    #[error("audio device configuration error: {0}")]
    DeviceError(String),
}

/// Configuration for live hardware audio capture.
#[derive(Debug, Clone, Copy)]
pub struct AudioInputConfig {
    pub sample_rate: u32,
    pub ring_capacity: usize,
}

impl Default for AudioInputConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            ring_capacity: 16_384,
        }
    }
}

#[cfg(feature = "live-audio")]
mod live {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{SampleFormat, Stream, StreamConfig};

    use super::{AudioInputConfig, CaptureError};
    use crate::ring_buffer::{AudioConsumer, AudioRingBuffer};

    /// Active live hardware audio capture stream feeding a lock-free SPSC ring buffer.
    pub struct LiveAudioCapture {
        _stream: Stream,
        sample_rate: u32,
    }

    impl LiveAudioCapture {
        /// Open the system default audio input device and start streaming mono `f32` samples
        /// into the returned `AudioConsumer`.
        pub fn start(
            config: AudioInputConfig,
        ) -> Result<(Self, AudioConsumer), CaptureError> {
            let host = cpal::default_host();
            let device = host
                .default_input_device()
                .ok_or(CaptureError::NoInputDevice)?;
            let default_cfg = device
                .default_input_config()
                .map_err(|e| CaptureError::DeviceError(e.to_string()))?;

            let channels = default_cfg.channels().max(1) as usize;
            let sample_rate = default_cfg.sample_rate().0;
            let stream_cfg: StreamConfig = default_cfg.clone().into();

            let (mut producer, consumer) = AudioRingBuffer::new(config.ring_capacity);
            let err_fn = |err| {
                eprintln!("[fretsight-audio] cpal input stream error: {err}");
            };

            let stream = match default_cfg.sample_format() {
                SampleFormat::F32 => device.build_input_stream(
                    &stream_cfg,
                    move |data: &[f32], _| {
                        let inv_ch = 1.0 / channels as f32;
                        for frame in data.chunks_exact(channels) {
                            let mono: f32 = frame.iter().copied().sum::<f32>() * inv_ch;
                            let _ = producer.try_push(mono);
                        }
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::I16 => device.build_input_stream(
                    &stream_cfg,
                    move |data: &[i16], _| {
                        let inv_ch = 1.0 / (channels as f32 * 32768.0);
                        for frame in data.chunks_exact(channels) {
                            let mono: f32 =
                                frame.iter().map(|&s| s as f32).sum::<f32>() * inv_ch;
                            let _ = producer.try_push(mono);
                        }
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::U16 => device.build_input_stream(
                    &stream_cfg,
                    move |data: &[u16], _| {
                        let inv_ch = 1.0 / channels as f32;
                        for frame in data.chunks_exact(channels) {
                            let mono: f32 = frame
                                .iter()
                                .map(|&s| (s as f32 / 32768.0) - 1.0)
                                .sum::<f32>()
                                * inv_ch;
                            let _ = producer.try_push(mono);
                        }
                    },
                    err_fn,
                    None,
                ),
                other => {
                    return Err(CaptureError::DeviceError(format!(
                        "unsupported sample format: {other:?}"
                    )));
                }
            }
            .map_err(|e| CaptureError::DeviceError(e.to_string()))?;

            stream
                .play()
                .map_err(|e| CaptureError::DeviceError(e.to_string()))?;

            Ok((
                Self {
                    _stream: stream,
                    sample_rate,
                },
                consumer,
            ))
        }

        pub fn sample_rate(&self) -> u32 {
            self.sample_rate
        }
    }
}

#[cfg(feature = "live-audio")]
pub use live::LiveAudioCapture;

#[cfg(not(feature = "live-audio"))]
pub struct LiveAudioCapture;

#[cfg(not(feature = "live-audio"))]
impl LiveAudioCapture {
    pub fn start(
        _config: AudioInputConfig,
    ) -> Result<(Self, crate::ring_buffer::AudioConsumer), CaptureError> {
        Err(CaptureError::FeatureDisabled)
    }
}
