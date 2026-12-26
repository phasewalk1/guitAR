use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VideoError {
    #[error("failed to spawn {tool}: {source} (is ffmpeg/ffprobe installed on PATH?)")]
    Spawn {
        tool: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("ffprobe failed for {path}: {stderr}")]
    ProbeFailed { path: String, stderr: String },
    #[error("failed to parse ffprobe output: {0}")]
    ProbeParse(String),
    #[error("video I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ffmpeg exited with non-zero status: {0}")]
    FfmpegStatus(String),
}

/// Video stream metadata discovered via `ffprobe`.
#[derive(Debug, Clone, Copy)]
pub struct VideoMeta {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub nb_frames: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    width: usize,
    height: usize,
    r_frame_rate: String,
    nb_frames: Option<String>,
}

/// Probe video dimensions, FPS, and frame count using `ffprobe`.
pub fn probe_video(path: impl AsRef<Path>) -> Result<VideoMeta, VideoError> {
    let path_ref = path.as_ref();
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
        ])
        .arg(path_ref)
        .output()
        .map_err(|source| VideoError::Spawn {
            tool: "ffprobe",
            source,
        })?;

    if !out.status.success() {
        return Err(VideoError::ProbeFailed {
            path: path_ref.display().to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&out.stdout).map_err(|e| VideoError::ProbeParse(e.to_string()))?;
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| VideoError::ProbeParse("no video stream found".into()))?;

    let fps = parse_rational(&stream.r_frame_rate).unwrap_or(30.0);
    let nb_frames = stream.nb_frames.and_then(|s| s.parse::<usize>().ok());

    Ok(VideoMeta {
        width: stream.width,
        height: stream.height,
        fps,
        nb_frames,
    })
}

fn parse_rational(s: &str) -> Option<f64> {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.trim().parse().ok()?;
        let d: f64 = den.trim().parse().ok()?;
        if d > 0.0 {
            Some(n / d)
        } else {
            None
        }
    } else {
        s.trim().parse::<f64>().ok()
    }
}

/// Streaming RGB24 video decoder backed by an `ffmpeg` subprocess pipe.
pub struct VideoDecoder {
    meta: VideoMeta,
    child: Child,
    reader: BufReader<ChildStdout>,
    frame_bytes: usize,
}

impl VideoDecoder {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, VideoError> {
        let path_ref = path.as_ref();
        let meta = probe_video(path_ref)?;
        let frame_bytes = meta.width * meta.height * 3;

        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path_ref)
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|source| VideoError::Spawn {
                tool: "ffmpeg",
                source,
            })?;

        let stdout = child.stdout.take().expect("piped stdout");
        let reader = BufReader::with_capacity(frame_bytes.max(1024 * 1024), stdout);
        Ok(Self {
            meta,
            child,
            reader,
            frame_bytes,
        })
    }

    pub fn meta(&self) -> VideoMeta {
        self.meta
    }

    /// Read the next RGB24 frame into `buf`. Returns `Ok(false)` on clean EOF.
    pub fn read_frame(&mut self, buf: &mut Vec<u8>) -> Result<bool, VideoError> {
        buf.resize(self.frame_bytes, 0);
        let mut total = 0usize;
        while total < self.frame_bytes {
            let n = self.reader.read(&mut buf[total..])?;
            if n == 0 {
                if total == 0 {
                    return Ok(false);
                }
                return Err(VideoError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("truncated frame: got {total}/{} bytes", self.frame_bytes),
                )));
            }
            total += n;
        }
        Ok(true)
    }

    pub fn finish(mut self) -> Result<(), VideoError> {
        drop(self.reader);
        let status = self.child.wait()?;
        if !status.success() {
            return Err(VideoError::FfmpegStatus(status.to_string()));
        }
        Ok(())
    }
}

/// Streaming RGB24 video encoder + audio muxer backed by an `ffmpeg` subprocess pipe.
pub struct VideoEncoder {
    child: Child,
    writer: Option<BufWriter<ChildStdin>>,
    frame_bytes: usize,
}

impl VideoEncoder {
    pub fn open(
        out_path: impl AsRef<Path>,
        width: usize,
        height: usize,
        fps: f64,
        audio_path: Option<&Path>,
    ) -> Result<Self, VideoError> {
        let out_ref = out_path.as_ref();
        if let Some(parent) = out_ref.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let frame_bytes = width * height * 3;
        let size_arg = format!("{width}x{height}");
        let fps_arg = format!("{fps:.6}");

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "pipe:0",
        ]);

        if let Some(audio) = audio_path {
            cmd.arg("-i").arg(audio);
            cmd.args(["-map", "0:v:0", "-map", "1:a:0"]);
        } else {
            cmd.args(["-map", "0:v:0"]);
        }

        cmd.args([
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]);

        if audio_path.is_some() {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        cmd.arg(out_ref);

        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|source| VideoError::Spawn {
                tool: "ffmpeg",
                source,
            })?;

        let stdin = child.stdin.take().expect("piped stdin");
        let writer = BufWriter::with_capacity(frame_bytes.max(1024 * 1024), stdin);

        Ok(Self {
            child,
            writer: Some(writer),
            frame_bytes,
        })
    }

    pub fn write_frame(&mut self, rgb: &[u8]) -> Result<(), VideoError> {
        debug_assert_eq!(rgb.len(), self.frame_bytes);
        if let Some(ref mut w) = self.writer {
            w.write_all(&rgb[..self.frame_bytes])?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), VideoError> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
        }
        let status = self.child.wait()?;
        if !status.success() {
            return Err(VideoError::FfmpegStatus(status.to_string()));
        }
        Ok(())
    }
}

/// Live `.mp4` demo recorder: streams rendered RGB24 frames to an `ffmpeg` subprocess while
/// collecting live mono `f32` audio samples, then remuxes audio+video into a self-contained `.mp4`
/// on `finish()`.
pub struct LiveClipRecorder {
    final_path: std::path::PathBuf,
    temp_video_path: std::path::PathBuf,
    temp_wav_path: std::path::PathBuf,
    encoder: VideoEncoder,
    sample_rate: u32,
    audio_samples: Vec<f32>,
}

impl LiveClipRecorder {
    pub fn start(
        final_path: impl AsRef<Path>,
        width: usize,
        height: usize,
        fps: f64,
        sample_rate: u32,
    ) -> Result<Self, VideoError> {
        let final_path = final_path.as_ref().to_path_buf();
        if let Some(parent) = final_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let stem = final_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("live_take");
        let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
        let temp_video_path = parent.join(format!(".{stem}_video_only.mp4"));
        let temp_wav_path = parent.join(format!(".{stem}_audio.wav"));

        let encoder = VideoEncoder::open(&temp_video_path, width, height, fps, None)?;
        Ok(Self {
            final_path,
            temp_video_path,
            temp_wav_path,
            encoder,
            sample_rate,
            audio_samples: Vec::with_capacity(sample_rate as usize * 30),
        })
    }

    pub fn push_frame(&mut self, rgb: &[u8], audio_chunk: &[f32]) -> Result<(), VideoError> {
        self.encoder.write_frame(rgb)?;
        if !audio_chunk.is_empty() {
            self.audio_samples.extend_from_slice(audio_chunk);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<std::path::PathBuf, VideoError> {
        self.encoder.finish()?;

        if self.audio_samples.is_empty() {
            std::fs::rename(&self.temp_video_path, &self.final_path)?;
            return Ok(self.final_path);
        }

        // Write collected mono f32 audio to temporary WAV and mux with copy-stream H.264 video.
        if let Err(err) =
            fretsight_audio::WavReplay::write_mono_f32(&self.temp_wav_path, self.sample_rate, &self.audio_samples)
        {
            let _ = std::fs::rename(&self.temp_video_path, &self.final_path);
            return Err(VideoError::FfmpegStatus(format!("wav write failed: {err}")));
        }

        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-i"])
            .arg(&self.temp_video_path)
            .arg("-i")
            .arg(&self.temp_wav_path)
            .args([
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-ac", "1", "-c:a", "aac",
                "-b:a", "192k", "-shortest",
            ])
            .arg(&self.final_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|source| VideoError::Spawn {
                tool: "ffmpeg",
                source,
            })?;

        let _ = std::fs::remove_file(&self.temp_video_path);
        let _ = std::fs::remove_file(&self.temp_wav_path);

        if !status.success() {
            return Err(VideoError::FfmpegStatus(status.to_string()));
        }
        Ok(self.final_path)
    }
}

