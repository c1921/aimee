use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct VoicePayload {
    pub ogg_path: PathBuf,
    pub duration_ms: u64,
    pub waveform: Vec<u16>,
}

/// Handles shared `data/media_tmp/` exchange and MSC3245/MSC1767 voice metadata preparation.
pub struct MediaBridge {
    media_tmp_dir: PathBuf,
}

impl MediaBridge {
    pub fn new(media_tmp_dir: PathBuf) -> Self {
        Self { media_tmp_dir }
    }

    pub fn media_tmp_dir(&self) -> &Path {
        &self.media_tmp_dir
    }

    pub fn prepare_voice_payload(
        &self,
        ogg_path: &str,
        duration_ms: u64,
        waveform: Vec<u16>,
    ) -> Result<VoicePayload> {
        let path = PathBuf::from(ogg_path);
        if path.as_os_str().is_empty() {
            bail!("ogg_path must not be empty");
        }
        Ok(VoicePayload {
            ogg_path: path,
            duration_ms,
            waveform,
        })
    }
}
