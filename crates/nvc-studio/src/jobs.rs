use serde::{Deserialize, Serialize};

use crate::i18n::{Lang, Msg, op_label, t};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum JobSlot {
    Single,
    Batch,
    Cover,
    Separate,
    Library,
    Train,
}

impl JobSlot {
    pub fn from_output_id(id: &str) -> Option<Self> {
        match id {
            "sLog" => Some(Self::Single),
            "bLog" => Some(Self::Batch),
            "cLog" => Some(Self::Cover),
            "pLog" => Some(Self::Separate),
            "libLog" => Some(Self::Library),
            "nvc2Log" => Some(Self::Train),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Single => "sLog",
            Self::Batch => "bLog",
            Self::Cover => "cLog",
            Self::Separate => "pLog",
            Self::Library => "libLog",
            Self::Train => "nvc2Log",
        }
    }

    pub fn tab_name(self) -> &'static str {
        match self {
            Self::Single | Self::Batch => "infer",
            Self::Cover => "cover",
            Self::Separate => "separate",
            Self::Library => "library",
            Self::Train => "train",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SavedOutputNote {
    pub after: Option<String>,
    pub text: String,
    pub error: bool,
    pub rows: Option<Vec<(String, String)>>,
}

#[derive(Clone, Debug, Default)]
pub struct ActiveTransport {
    pub operation: Option<String>,
    pub slot: Option<JobSlot>,
    pub job_id: Option<String>,
    pub started_at_ms: f64,
    pub percent: Option<f64>,
    pub elapsed_sec: u64,
    pub stopping: bool,
}

impl ActiveTransport {
    pub fn is_live(&self) -> bool {
        self.operation.is_some()
    }

    pub fn status_text(&self, lang: Lang) -> String {
        match self.operation.as_deref() {
            Some(op) => op_label(lang, op),
            None => t(lang, Msg::Idle).to_owned(),
        }
    }

    pub fn readout_text(&self) -> String {
        if !self.is_live() {
            return String::new();
        }
        if let Some(pct) = self.percent {
            format!("{}%", pct.round() as i64)
        } else {
            format_clock(self.elapsed_sec as f64)
        }
    }
}

pub fn format_clock(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds >= 0.0 {
        seconds
    } else {
        0.0
    };
    let min = (clamped / 60.0).floor() as u64;
    let sec = (clamped % 60.0).floor() as u64;
    format!("{min}:{sec:02}")
}

/// Extract a trailing or inline numeric percentage (`42.5%`) from a job status line.
pub fn extract_percent(message: &str) -> Option<f64> {
    let bytes = message.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'%' && idx > 0 {
            let mut start = idx;
            let mut seen_dot = false;
            while start > 0 {
                let prev = bytes[start - 1];
                if prev.is_ascii_digit() {
                    start -= 1;
                } else if prev == b'.'
                    && !seen_dot
                    && start - 1 > 0
                    && bytes[start - 2].is_ascii_digit()
                {
                    seen_dot = true;
                    start -= 1;
                } else {
                    break;
                }
            }
            if start < idx
                && let Ok(val) = message[start..idx].parse::<f64>()
                && val.is_finite()
            {
                return Some(val.clamp(0.0, 100.0));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_percent_parses_integer_and_decimal_percentages() {
        assert_eq!(extract_percent("Downloading model · 42%"), Some(42.0));
        assert_eq!(extract_percent("67.5% complete"), Some(67.5));
        assert_eq!(extract_percent("Step 100 / 2500"), None);
        assert_eq!(extract_percent("100%"), Some(100.0));
    }

    #[test]
    fn format_clock_handles_edge_values() {
        assert_eq!(format_clock(0.0), "0:00");
        assert_eq!(format_clock(65.9), "1:05");
        assert_eq!(format_clock(-5.0), "0:00");
        assert_eq!(format_clock(f64::NAN), "0:00");
    }
}
