//! PS3 `cellAudio` 8-port 48 kHz f32 ring-buffer mixer + optional Windows WASAPI (`cpal`) output.

use std::collections::VecDeque;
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
            output_queue: Arc::new(Mutex::new(VecDeque::with_capacity(AUDIO_BLOCK_SAMPLES * 16))),
            _stream: None,
        }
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
        for p in &mut self.ports {
            *p = AudioPort::default();
        }
        self.output_queue.lock().unwrap().clear();
    }

    /// Starts live Windows WASAPI stereo 48 kHz output via `cpal` (optional; skipped in headless tests).
    pub fn start_host_output(&mut self) -> Result<(), AudioError> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AudioError::HostAudio("no default output device".into()))?;
        let config = cpal::StreamConfig {
            channels: 2,
            sample_rate: cpal::SampleRate(AUDIO_SAMPLE_RATE),
            buffer_size: cpal::BufferSize::Default,
        };
        let queue = Arc::clone(&self.output_queue);
        let stream = device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    let mut q = queue.lock().unwrap();
                    for sample in data.iter_mut() {
                        *sample = q.pop_front().unwrap_or(0.0);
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

        let mut block_buf = vec![0u8; AUDIO_BLOCK_SAMPLES * 8 * 4];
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
            port.read_index = (port.read_index + 1) % u64::from(port.blocks);
            let _ = mem.write_u64(port.read_index_addr, port.read_index);
        }

        for s in &mut mixed {
            *s = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }

        if self._stream.is_some() {
            let mut q = self.output_queue.lock().unwrap();
            if q.len() < AUDIO_BLOCK_SAMPLES * 16 {
                q.extend(mixed.iter().copied());
            }
        }
        Ok(mixed)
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
}
