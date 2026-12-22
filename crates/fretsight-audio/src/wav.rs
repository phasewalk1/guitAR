use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use thiserror::Error;

use crate::ring_buffer::AudioProducer;

#[derive(Debug, Error)]
pub enum WavError {
    #[error("WAV I/O or format error: {0}")]
    Hound(#[from] hound::Error),
    #[error("unsupported WAV bit depth: {0}")]
    UnsupportedBitDepth(u16),
}

/// Offline WAV replay source that decodes mono or stereo PCM/float WAV files into normalized
/// mono `f32` samples (`[-1.0, 1.0]`) for deterministic offline audio+vision benchmarking.
#[derive(Debug, Clone)]
pub struct WavReplay {
    sample_rate: u32,
    samples: Vec<f32>,
    cursor: usize,
}

impl WavReplay {
    /// Load a WAV file from disk and downmix to mono `f32`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, WavError> {
        let mut reader = WavReader::open(path)?;
        let spec = reader.spec();
        let channels = spec.channels.max(1) as usize;

        let interleaved: Vec<f32> = match spec.sample_format {
            SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<Result<Vec<_>, _>>()?,
            SampleFormat::Int => {
                let scale = match spec.bits_per_sample {
                    8 => 128.0_f32,
                    16 => 32768.0_f32,
                    24 => 8_388_608.0_f32,
                    32 => 2_147_483_648.0_f32,
                    other => return Err(WavError::UnsupportedBitDepth(other)),
                };
                reader
                    .samples::<i32>()
                    .map(|r| r.map(|v| (v as f32 / scale).clamp(-1.0, 1.0)))
                    .collect::<Result<Vec<_>, _>>()?
            }
        };

        let samples = if channels == 1 {
            interleaved
        } else {
            let frames = interleaved.len() / channels;
            let inv_ch = 1.0 / channels as f32;
            let mut mono = Vec::with_capacity(frames);
            for frame in interleaved.chunks_exact(channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv_ch);
            }
            mono
        };

        Ok(Self {
            sample_rate: spec.sample_rate,
            samples,
            cursor: 0,
        })
    }

    /// Wrap an in-memory mono `f32` sample buffer as a replay source.
    pub fn from_samples(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self {
            sample_rate,
            samples,
            cursor: 0,
        }
    }

    /// Write mono `f32` samples to a 32-bit float WAV file (useful for fixtures and tests).
    pub fn write_mono_f32(
        path: impl AsRef<Path>,
        sample_rate: u32,
        samples: &[f32],
    ) -> Result<(), WavError> {
        let spec = WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut writer = WavWriter::create(path, spec)?;
        for &s in samples {
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        Ok(())
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    #[inline]
    pub fn duration_sec(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate.max(1) as f64
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.samples.len().saturating_sub(self.cursor)
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Read the next chunk of up to `chunk_len` samples.
    pub fn next_chunk(&mut self, chunk_len: usize) -> Option<&[f32]> {
        if self.cursor >= self.samples.len() {
            return None;
        }
        let end = (self.cursor + chunk_len).min(self.samples.len());
        let slice = &self.samples[self.cursor..end];
        self.cursor = end;
        Some(slice)
    }

    /// Push up to `max_samples` into an `AudioProducer` ring buffer; returns samples pushed.
    pub fn feed_ring_buffer(&mut self, producer: &mut AudioProducer, max_samples: usize) -> usize {
        if self.cursor >= self.samples.len() {
            return 0;
        }
        let avail = (self.samples.len() - self.cursor)
            .min(max_samples)
            .min(producer.vacant_len());
        if avail == 0 {
            return 0;
        }
        let written = producer.push_slice(&self.samples[self.cursor..self.cursor + avail]);
        self.cursor += written;
        written
    }
}
