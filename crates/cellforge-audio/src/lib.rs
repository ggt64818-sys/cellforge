//! PS3 `cellAudio` 8-port 48 kHz f32 ring-buffer mixer + optional Windows WASAPI (`cpal`) output.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE};
use thiserror::Error;

pub const AUDIO_RAM_BASE: u32 = 0xB000_0000;
pub const AUDIO_PORT_STRIDE: u32 = 512 * 1024; // 512 KiB per port (fits 8ch * 32blk * 256 * 4 = 256 KiB)
pub const AUDIO_RAM_SIZE: u32 = PAGE_SIZE + (MAX_AUDIO_PORTS as u32) * AUDIO_PORT_STRIDE;
pub const AUDIO_BLOCK_SAMPLES: usize = 256;
pub const AUDIO_SAMPLE_RATE: u32 = 48_000;
pub const MAX_AUDIO_PORTS: usize = 8;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("audio not initialized")]
    NotInitialized,
    #[error("invalid audio port {0}")]
    InvalidPort(u32),
    #[error("no free audio ports")]
    OutOfPorts,
    #[error("invalid audio port parameters")]
    InvalidParam,
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
    #[error("host audio output error: {0}")]
    HostAudio(String),
}

#[derive(Debug, Clone, Copy)]
pub struct AudioPortConfig {
    pub read_index_addr: u32,
    pub status: u32,
    pub n_channel: u64,
    pub n_block: u64,
    pub port_size: u32,
    pub port_addr: u32,
}

#[derive(Debug, Clone)]
pub struct AudioPort {
    pub open: bool,
    pub running: bool,
    pub channels: u32,
    pub blocks: u32,
    pub level: f32,
    pub port_addr: u32,
    pub port_size: u32,
    pub read_index_addr: u32,
    pub read_index: u64,
}

impl Default for AudioPort {
    fn default() -> Self {
        Self {
            open: false,
            running: false,
            channels: 2,
            blocks: 8,
            level: 1.0,
            port_addr: 0,
            port_size: 0,
            read_index_addr: 0,
            read_index: 0,
        }
    }
}

pub struct AudioEngine {
    pub initialized: bool,
    ports: [AudioPort; MAX_AUDIO_PORTS],
    output_queue: Arc<Mutex<VecDeque<f32>>>,
    _stream: Option<cpal::Stream>,
    sim_wasapi_stop: Option<Arc<AtomicBool>>,
    pub wasapi_underruns: Arc<AtomicU64>,
    pub host_sample_rate: u32,
    pub blocks_mixed: u64,
    pub last_peak: f32,
    pub max_peak: f32,
    // Objective audio quality telemetry
    pub active_blocks: u64,
    pub zero_dropouts: u64,
    pub boundary_clicks: u64,
    pub max_zero_run_in_active: u64,
    cur_zero_run: u64,
    seen_audio: bool,
    prev_peak: f32,
    prev_last_l: f32,
    prev_last_r: f32,
    wav_samples: Option<Vec<i16>>,
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        if let Some(stop) = self.sim_wasapi_stop.take() {
            stop.store(true, Ordering::Relaxed);
        }
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioEngine {
    pub fn new() -> Self {
        Self {
            initialized: false,
            ports: std::array::from_fn(|_| AudioPort::default()),
            output_queue: Arc::new(Mutex::new(VecDeque::with_capacity(
                AUDIO_BLOCK_SAMPLES * 2 * 32,
            ))),
            _stream: None,
            sim_wasapi_stop: None,
            wasapi_underruns: Arc::new(AtomicU64::new(0)),
            host_sample_rate: AUDIO_SAMPLE_RATE,
            blocks_mixed: 0,
            last_peak: 0.0,
            max_peak: 0.0,
            active_blocks: 0,
            zero_dropouts: 0,
            boundary_clicks: 0,
            max_zero_run_in_active: 0,
            cur_zero_run: 0,
            seen_audio: false,
            prev_peak: 0.0,
            prev_last_l: 0.0,
            prev_last_r: 0.0,
            wav_samples: if std::env::var_os("CELLFORGE_DUMP_WAV").is_some() {
                Some(Vec::with_capacity(48_000 * 2 * 60))
            } else {
                None
            },
        }
    }

    pub fn has_running_port(&self) -> bool {
        self.initialized && self.ports.iter().any(|p| p.open && p.running)
    }

    /// Returns true if the next block to be consumed across all running ports is currently all-zero
    /// in guest RAM (used to avoid racing ahead of an in-flight async SPU audio DMA write).
    pub fn is_next_block_silent(&self, mem: &MemoryBus) -> bool {
        if !self.initialized {
            return true;
        }
        let mut probe = [0u8; 64];
        for port in &self.ports {
            if !port.open || !port.running {
                continue;
            }
            let ch = port.channels as usize;
            let block_bytes = AUDIO_BLOCK_SAMPLES * ch * 4;
            let block_idx = (port.read_index % u64::from(port.blocks)) as u32;
            let addr = port.port_addr + block_idx * (block_bytes as u32);
            // Probe start, middle, and end of the 256-sample block (fast O(1) check)
            for &off in &[0u32, (block_bytes / 2) as u32, (block_bytes.saturating_sub(64)) as u32] {
                if mem.read_bytes(addr + off, &mut probe).is_ok()
                    && probe.iter().any(|&b| b != 0)
                {
                    return false;
                }
            }
        }
        true
    }

    pub fn set_port_level(&mut self, port: u32, level: f32) -> Result<(), AudioError> {
        let p = self
            .ports
            .get_mut(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        if level.is_finite() {
            p.level = level.clamp(0.0, 2.0);
        }
        Ok(())
    }

    pub fn port_read_index(&self, port: u32) -> Result<u64, AudioError> {
        let p = self
            .ports
            .get(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        Ok(p.read_index)
    }

    pub fn has_host_output(&self) -> bool {
        self._stream.is_some() || self.sim_wasapi_stop.is_some()
    }

    pub fn wasapi_underruns(&self) -> u64 {
        self.wasapi_underruns.load(Ordering::Relaxed)
    }

    /// Starts a headless 48 kHz real-time consumer thread (480 stereo frames every 10 ms)
    /// that mimics Windows WASAPI shared-mode draining so headless tests measure true
    /// host-side underruns objectively.
    pub fn start_simulated_wasapi_output(&mut self) {
        if self.has_host_output() {
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let queue = Arc::clone(&self.output_queue);
        let underruns = Arc::clone(&self.wasapi_underruns);
        self.sim_wasapi_stop = Some(stop);
        std::thread::spawn(move || {
            const PERIOD: std::time::Duration = std::time::Duration::from_millis(10);
            const FRAMES_PER_PERIOD: usize = 480; // 10 ms at 48 kHz
            const PREBUFFER_SAMPLES: usize = AUDIO_BLOCK_SAMPLES * 2 * 6; // 32 ms pre-buffer
            let mut next = std::time::Instant::now() + PERIOD;
            let mut buffering = true;
            let mut ever_started = false;
            while !stop_bg.load(Ordering::Relaxed) {
                let now = std::time::Instant::now();
                if now < next {
                    std::thread::sleep(next - now);
                }
                next += PERIOD;
                let mut q = queue.lock().unwrap();
                if buffering {
                    if q.len() >= PREBUFFER_SAMPLES {
                        buffering = false;
                        ever_started = true;
                    } else {
                        continue;
                    }
                }
                let mut had_underrun = false;
                for _ in 0..FRAMES_PER_PERIOD {
                    if q.len() >= 2 {
                        let _ = q.pop_front();
                        let _ = q.pop_front();
                    } else {
                        had_underrun = true;
                    }
                }
                if had_underrun && ever_started {
                    underruns.fetch_add(1, Ordering::Relaxed);
                    buffering = true;
                }
            }
        });
    }

    pub fn queued_stereo_frames(&self) -> usize {
        self.output_queue.lock().map(|q| q.len() / 2).unwrap_or(0)
    }

    pub fn init(&mut self, mem: &MemoryBus) -> Result<(), AudioError> {
        if !self.initialized {
            if !mem.is_mapped(AUDIO_RAM_BASE, AUDIO_RAM_SIZE) {
                mem.map_region(AUDIO_RAM_BASE, AUDIO_RAM_SIZE)?;
            }
            self.initialized = true;
        }
        Ok(())
    }

    pub fn quit(&mut self) {
        self.initialized = false;
        self._stream = None;
        if let Some(stop) = self.sim_wasapi_stop.take() {
            stop.store(true, Ordering::Relaxed);
        }
        for p in &mut self.ports {
            *p = AudioPort::default();
        }
        self.output_queue.lock().unwrap().clear();
    }

    /// Starts live Windows WASAPI output via `cpal` using the host's native output config
    /// (with automatic linear resampling if the host device isn't 48 kHz).
    pub fn start_host_output(&mut self) -> Result<(), AudioError> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        if self._stream.is_some() {
            return Ok(());
        }
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AudioError::HostAudio("no default output device".into()))?;
        let def_cfg = device
            .default_output_config()
            .map_err(|e| AudioError::HostAudio(e.to_string()))?;
        let out_channels = usize::from(def_cfg.channels().max(1));
        let out_rate = def_cfg.sample_rate().0.max(8_000);
        self.host_sample_rate = out_rate;
        let config: cpal::StreamConfig = def_cfg.into();
        let queue = Arc::clone(&self.output_queue);
        let underruns = Arc::clone(&self.wasapi_underruns);
        const STARTUP_PREBUFFER_SAMPLES: usize = AUDIO_BLOCK_SAMPLES * 2 * 6; // 32 ms initial pre-buffer
        const RECOVER_PREBUFFER_SAMPLES: usize = AUDIO_BLOCK_SAMPLES * 2 * 3; // 16 ms fast recovery
        let ratio = (AUDIO_SAMPLE_RATE as f64) / (out_rate as f64);
        let mut frac: f64 = 0.0;
        let mut cur_l: f32 = 0.0;
        let mut cur_r: f32 = 0.0;
        let mut next_l: f32 = 0.0;
        let mut next_r: f32 = 0.0;
        let mut last_l: f32 = 0.0;
        let mut last_r: f32 = 0.0;
        let mut primed = false;
        let mut buffering = true;
        let mut ever_started = false;

        let stream = device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    let mut q = queue.lock().unwrap();
                    if buffering {
                        let target = if ever_started {
                            RECOVER_PREBUFFER_SAMPLES
                        } else {
                            STARTUP_PREBUFFER_SAMPLES
                        };
                        if q.len() >= target {
                            buffering = false;
                            ever_started = true;
                        } else {
                            for frame in data.chunks_exact_mut(out_channels) {
                                last_l *= 0.992;
                                last_r *= 0.992;
                                if out_channels == 1 {
                                    frame[0] = (last_l + last_r) * 0.5;
                                } else {
                                    frame[0] = last_l;
                                    frame[1] = last_r;
                                    for extra in &mut frame[2..] {
                                        *extra = 0.0;
                                    }
                                }
                            }
                            return;
                        }
                    }
                    let mut had_underrun = false;
                    if out_rate == AUDIO_SAMPLE_RATE {
                        for frame in data.chunks_exact_mut(out_channels) {
                            let (l, r) = if q.len() >= 2 {
                                let l = q.pop_front().unwrap();
                                let r = q.pop_front().unwrap();
                                last_l = l;
                                last_r = r;
                                (l, r)
                            } else {
                                had_underrun = true;
                                // Smooth exponential fade-out on underrun prevents audible clicks/pops
                                last_l *= 0.992;
                                last_r *= 0.992;
                                (last_l, last_r)
                            };
                            if out_channels == 1 {
                                frame[0] = (l + r) * 0.5;
                            } else {
                                frame[0] = l;
                                frame[1] = r;
                                for extra in &mut frame[2..] {
                                    *extra = 0.0;
                                }
                            }
                        }
                    } else {
                        for frame in data.chunks_exact_mut(out_channels) {
                            if !primed && q.len() >= 4 {
                                cur_l = q.pop_front().unwrap_or(0.0);
                                cur_r = q.pop_front().unwrap_or(0.0);
                                next_l = q.pop_front().unwrap_or(0.0);
                                next_r = q.pop_front().unwrap_or(0.0);
                                primed = true;
                            }
                            let t = frac as f32;
                            let l = cur_l + (next_l - cur_l) * t;
                            let r = cur_r + (next_r - cur_r) * t;
                            last_l = l;
                            last_r = r;
                            if out_channels == 1 {
                                frame[0] = (l + r) * 0.5;
                            } else {
                                frame[0] = l;
                                frame[1] = r;
                                for extra in &mut frame[2..] {
                                    *extra = 0.0;
                                }
                            }
                            frac += ratio;
                            while frac >= 1.0 {
                                frac -= 1.0;
                                cur_l = next_l;
                                cur_r = next_r;
                                if q.len() >= 2 {
                                    next_l = q.pop_front().unwrap();
                                    next_r = q.pop_front().unwrap();
                                } else {
                                    had_underrun = true;
                                    next_l *= 0.992;
                                    next_r *= 0.992;
                                }
                            }
                        }
                    }
                    if had_underrun && ever_started {
                        underruns.fetch_add(1, Ordering::Relaxed);
                        buffering = true;
                        primed = false;
                    }
                },
                |err| eprintln!("[cellAudio] host output error: {err}"),
                None,
            )
            .map_err(|e| AudioError::HostAudio(e.to_string()))?;
        stream
            .play()
            .map_err(|e| AudioError::HostAudio(e.to_string()))?;
        self._stream = Some(stream);
        eprintln!(
            "[cellAudio] Host WASAPI output started ({out_rate} Hz, {out_channels} ch)"
        );
        Ok(())
    }

    pub fn port_open(
        &mut self,
        mem: &MemoryBus,
        channels: u32,
        blocks: u32,
        level: f32,
    ) -> Result<u32, AudioError> {
        if !self.initialized {
            return Err(AudioError::NotInitialized);
        }
        if (channels != 2 && channels != 8) || (blocks != 8 && blocks != 16 && blocks != 32) {
            return Err(AudioError::InvalidParam);
        }
        let slot = self
            .ports
            .iter()
            .position(|p| !p.open)
            .ok_or(AudioError::OutOfPorts)?;

        let port_size = (AUDIO_BLOCK_SAMPLES as u32) * channels * 4 * blocks;
        let port_addr = AUDIO_RAM_BASE + PAGE_SIZE + (slot as u32) * AUDIO_PORT_STRIDE;
        let read_index_addr = AUDIO_RAM_BASE + (slot as u32) * 8;
        mem.write_u64(read_index_addr, 0)?;

        // Zero-fill ring buffer on open so reused port slots never leak stale PCM samples
        const ZERO_CHUNK: [u8; 16384] = [0u8; 16384];
        let mut remaining = port_size as usize;
        let mut cursor = port_addr;
        while remaining > 0 {
            let step = remaining.min(ZERO_CHUNK.len());
            mem.write_bytes(cursor, &ZERO_CHUNK[..step])?;
            cursor += step as u32;
            remaining -= step;
        }

        self.ports[slot] = AudioPort {
            open: true,
            running: false,
            channels,
            blocks,
            level: if level.is_finite() { level } else { 1.0 },
            port_addr,
            port_size,
            read_index_addr,
            read_index: 0,
        };
        Ok(slot as u32)
    }

    pub fn port_start(&mut self, port: u32) -> Result<(), AudioError> {
        let p = self
            .ports
            .get_mut(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        p.running = true;
        Ok(())
    }

    pub fn port_stop(&mut self, port: u32) -> Result<(), AudioError> {
        let p = self
            .ports
            .get_mut(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        p.running = false;
        Ok(())
    }

    pub fn port_close(&mut self, port: u32) -> Result<(), AudioError> {
        let p = self
            .ports
            .get_mut(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        *p = AudioPort::default();
        Ok(())
    }

    pub fn get_port_config(&self, port: u32) -> Result<AudioPortConfig, AudioError> {
        let p = self
            .ports
            .get(port as usize)
            .filter(|p| p.open)
            .ok_or(AudioError::InvalidPort(port))?;
        Ok(AudioPortConfig {
            read_index_addr: p.read_index_addr,
            status: if p.running { 2 } else { 1 }, // CELL_AUDIO_STATUS_RUN / READY
            n_channel: u64::from(p.channels),
            n_block: u64::from(p.blocks),
            port_size: p.port_size,
            port_addr: p.port_addr,
        })
    }

    /// Mixes one 256-frame stereo block across all running PS3 audio ports, advances each port's
    /// guest `read_index`, and pushes samples to the host WASAPI queue if active.
    pub fn mix_block(&mut self, mem: &MemoryBus) -> Result<[f32; AUDIO_BLOCK_SAMPLES * 2], AudioError> {
        let mut mixed = [0.0f32; AUDIO_BLOCK_SAMPLES * 2];
        if !self.initialized {
            return Ok(mixed);
        }

        let mut block_buf = [0u8; AUDIO_BLOCK_SAMPLES * 8 * 4];
        const ZERO_BLOCK: [u8; AUDIO_BLOCK_SAMPLES * 8 * 4] = [0u8; AUDIO_BLOCK_SAMPLES * 8 * 4];
        for port in &mut self.ports {
            if !port.open || !port.running {
                continue;
            }
            let ch = port.channels as usize;
            let block_bytes = AUDIO_BLOCK_SAMPLES * ch * 4;
            let block_idx = (port.read_index % u64::from(port.blocks)) as u32;
            let addr = port.port_addr + block_idx * (block_bytes as u32);
            if mem.read_bytes(addr, &mut block_buf[..block_bytes]).is_err() {
                continue;
            }
            let level = port.level;
            if ch == 8 {
                for i in 0..AUDIO_BLOCK_SAMPLES {
                    let base = i * 32;
                    let sample = |c: usize| -> f32 {
                        let o = base + c * 4;
                        f32::from_be_bytes([
                            block_buf[o],
                            block_buf[o + 1],
                            block_buf[o + 2],
                            block_buf[o + 3],
                        ])
                    };
                    // 7.1 -> Stereo downmix: FL, FR, FC, LFE, RL, RR, SL, SR
                    let fl = sample(0);
                    let fr = sample(1);
                    let fc = sample(2);
                    let lfe = sample(3);
                    let rl = sample(4);
                    let rr = sample(5);
                    let sl = sample(6);
                    let sr = sample(7);
                    mixed[i * 2] += (fl + 0.707 * fc + 0.5 * (lfe + rl + sl)) * level;
                    mixed[i * 2 + 1] += (fr + 0.707 * fc + 0.5 * (lfe + rr + sr)) * level;
                }
            } else {
                for i in 0..AUDIO_BLOCK_SAMPLES {
                    let base = i * ch * 4;
                    let left = f32::from_be_bytes([
                        block_buf[base],
                        block_buf[base + 1],
                        block_buf[base + 2],
                        block_buf[base + 3],
                    ]);
                    let right = f32::from_be_bytes([
                        block_buf[base + 4],
                        block_buf[base + 5],
                        block_buf[base + 6],
                        block_buf[base + 7],
                    ]);
                    mixed[i * 2] += left * level;
                    mixed[i * 2 + 1] += right * level;
                }
            }
            // Clear consumed block in guest RAM (real PS3 cellAudio DMA consumes each block once)
            let _ = mem.write_bytes(addr, &ZERO_BLOCK[..block_bytes]);
            port.read_index = (port.read_index + 1) % u64::from(port.blocks);
            let _ = mem.write_u64(port.read_index_addr, port.read_index);
        }

        let mut peak = 0.0f32;
        for s in &mut mixed {
            *s = if s.is_finite() {
                // Soft-knee anti-clipping limiter: 100% linear below 0.85, smooth tanh saturation above
                let a_in = s.abs();
                let c = if a_in <= 0.85 {
                    *s
                } else {
                    s.signum() * (0.85 + 0.14 * ((a_in - 0.85) / 0.14).tanh())
                };
                let a = c.abs();
                if a > peak {
                    peak = a;
                }
                c
            } else {
                0.0
            };
        }
        self.blocks_mixed += 1;
        self.last_peak = peak;
        if peak > self.max_peak {
            self.max_peak = peak;
        }
        // Objective audio continuity & click telemetry
        if peak > 0.005 {
            self.seen_audio = true;
            self.active_blocks += 1;
            if self.cur_zero_run > 0 && self.cur_zero_run <= 20 {
                // Short silence gap (1..20 blocks = 5..106ms) surrounded by active audio = dropout!
                self.zero_dropouts += self.cur_zero_run;
                if self.cur_zero_run > self.max_zero_run_in_active {
                    self.max_zero_run_in_active = self.cur_zero_run;
                }
            }
            self.cur_zero_run = 0;
            let dl = (mixed[0] - self.prev_last_l).abs();
            let dr = (mixed[1] - self.prev_last_r).abs();
            if self.prev_peak > 0.01 && (dl > 0.20 || dr > 0.20) {
                self.boundary_clicks += 1;
            }
        } else if self.seen_audio {
            self.cur_zero_run += 1;
            if self.prev_peak > 0.05 && (self.prev_last_l.abs() > 0.15 || self.prev_last_r.abs() > 0.15) {
                self.boundary_clicks += 1;
            }
        }
        self.prev_peak = peak;
        self.prev_last_l = mixed[AUDIO_BLOCK_SAMPLES * 2 - 2];
        self.prev_last_r = mixed[AUDIO_BLOCK_SAMPLES * 2 - 1];

        if let Some(wav) = self.wav_samples.as_mut() {
            for &s in &mixed {
                wav.push((s.clamp(-1.0, 1.0) * 32767.0) as i16);
            }
        }

        if self.has_host_output() {
            let mut q = self.output_queue.lock().unwrap();
            // Cap queue at ~213ms (40 blocks = 20480 stereo samples) to prevent latency buildup
            if q.len() < AUDIO_BLOCK_SAMPLES * 2 * 40 {
                q.extend(mixed.iter().copied());
            }
        }
        Ok(mixed)
    }

    pub fn save_wav_if_requested(&self) {
        let (Ok(path), Some(samples)) = (std::env::var("CELLFORGE_DUMP_WAV"), self.wav_samples.as_ref()) else {
            return;
        };
        if samples.is_empty() {
            return;
        }
        let data_bytes = (samples.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
        buf.extend_from_slice(&AUDIO_SAMPLE_RATE.to_le_bytes());
        buf.extend_from_slice(&(AUDIO_SAMPLE_RATE * 4).to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&path, &buf) {
            eprintln!("[AUDIO-QA] Failed to write WAV {path}: {e}");
        } else {
            eprintln!(
                "[AUDIO-QA] Saved {:.2}s WAV -> {path}",
                (samples.len() as f64) / (AUDIO_SAMPLE_RATE as f64 * 2.0)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_mixer_reads_be_f32_and_mixes_two_ports() {
        let mem = MemoryBus::new().unwrap();
        let mut audio = AudioEngine::new();
        audio.init(&mem).unwrap();

        let p0 = audio.port_open(&mem, 2, 8, 0.5).unwrap();
        let p1 = audio.port_open(&mem, 2, 8, 0.25).unwrap();
        audio.port_start(p0).unwrap();
        audio.port_start(p1).unwrap();

        let cfg0 = audio.get_port_config(p0).unwrap();
        let cfg1 = audio.get_port_config(p1).unwrap();
        // Write sample 0: p0 = (0.8, -0.4), p1 = (0.4, 0.8) in Big-Endian f32
        mem.write_bytes(cfg0.port_addr, &0.8f32.to_be_bytes()).unwrap();
        mem.write_bytes(cfg0.port_addr + 4, &(-0.4f32).to_be_bytes()).unwrap();
        mem.write_bytes(cfg1.port_addr, &0.4f32.to_be_bytes()).unwrap();
        mem.write_bytes(cfg1.port_addr + 4, &0.8f32.to_be_bytes()).unwrap();

        let mixed = audio.mix_block(&mem).unwrap();
        // Left: 0.8*0.5 + 0.4*0.25 = 0.50; Right: -0.4*0.5 + 0.8*0.25 = 0.00
        assert!((mixed[0] - 0.5).abs() < 1e-5);
        assert!((mixed[1] - 0.0).abs() < 1e-5);
        assert_eq!(mem.read_u64(cfg0.read_index_addr).unwrap(), 1);
        assert_eq!(mem.read_u64(cfg1.read_index_addr).unwrap(), 1);
    }

    #[test]
    fn test_audio_port_open_close_bounds() {
        let mem = MemoryBus::new().unwrap();
        let mut audio = AudioEngine::new();
        assert!(matches!(
            audio.port_open(&mem, 2, 8, 1.0),
            Err(AudioError::NotInitialized)
        ));
        audio.init(&mem).unwrap();
        assert!(matches!(
            audio.port_open(&mem, 3, 8, 1.0),
            Err(AudioError::InvalidParam)
        ));
        let p = audio.port_open(&mem, 2, 8, 1.0).unwrap();
        audio.port_close(p).unwrap();
        assert!(matches!(
            audio.port_start(p),
            Err(AudioError::InvalidPort(_))
        ));
    }

    #[test]
    fn test_is_next_block_silent_and_soft_limiter() {
        let mem = MemoryBus::new().unwrap();
        let mut audio = AudioEngine::new();
        audio.init(&mem).unwrap();
        let p = audio.port_open(&mem, 2, 8, 1.0).unwrap();
        audio.port_start(p).unwrap();
        assert!(audio.is_next_block_silent(&mem));

        let cfg = audio.get_port_config(p).unwrap();
        // Write hot sample 2.0 to verify soft-knee limiter stays strictly < 1.0
        mem.write_bytes(cfg.port_addr, &2.0f32.to_be_bytes()).unwrap();
        mem.write_bytes(cfg.port_addr + 4, &(-0.5f32).to_be_bytes()).unwrap();
        assert!(!audio.is_next_block_silent(&mem));

        let mixed = audio.mix_block(&mem).unwrap();
        assert!(mixed[0] > 0.95 && mixed[0] < 1.0, "soft limiter output: {}", mixed[0]);
        assert!((mixed[1] - (-0.5)).abs() < 1e-5, "linear region output: {}", mixed[1]);
        // Consumed block is cleared and read_index advanced, so next block is silent again
        assert!(audio.is_next_block_silent(&mem));
    }
}
