use std::cell::RefCell;
use std::collections::VecDeque;

use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AudioBuffer, CanvasRenderingContext2d, HtmlAudioElement, HtmlCanvasElement,
    OfflineAudioContext, RequestCache, RequestInit, Response,
};

#[derive(Clone, Debug)]
pub struct AudioAnalysis {
    pub peaks: Vec<f32>,
    pub peak_dbfs: f64,
    pub duration_sec: f64,
}

const MAX_CACHE_ENTRIES: usize = 24;
const PEAK_COLUMNS: usize = 1200;

thread_local! {
    static CACHE: RefCell<VecDeque<(String, AudioAnalysis)>> = const { RefCell::new(VecDeque::new()) };
}

pub fn cached_analysis(src: &str) -> Option<AudioAnalysis> {
    CACHE.with(|cache| {
        cache
            .borrow()
            .iter()
            .find(|(key, _)| key == src)
            .map(|(_, data)| data.clone())
    })
}

fn store_cache(src: String, data: AudioAnalysis) {
    CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        if let Some(pos) = guard.iter().position(|(key, _)| key == &src) {
            guard.remove(pos);
        }
        guard.push_back((src, data));
        while guard.len() > MAX_CACHE_ENTRIES {
            guard.pop_front();
        }
    });
}

/// Pure DSP downsampler used in both WASM and unit tests.
pub fn compute_peaks_and_dbfs(
    left: &[f32],
    right: Option<&[f32]>,
    columns: usize,
) -> (Vec<f32>, f64) {
    if left.is_empty() || columns == 0 {
        return (vec![0.0; columns], -96.0);
    }
    let step = (left.len() / columns).max(1);
    let mut peaks = vec![0.0_f32; columns];
    let mut global_max = 0.0_f32;
    for (c, out) in peaks.iter_mut().enumerate() {
        let start = c * step;
        if start >= left.len() {
            break;
        }
        let end = ((c + 1) * step).min(left.len());
        let mut local_peak = 0.0_f32;
        let mut i = start;
        while i < end {
            let sample = match right {
                Some(r) if i < r.len() => 0.5 * (left[i] + r[i]),
                _ => left[i],
            };
            let mag = sample.abs();
            if mag > local_peak {
                local_peak = mag;
            }
            i += 4;
        }
        *out = local_peak;
        if local_peak > global_max {
            global_max = local_peak;
        }
    }
    let peak_dbfs = if global_max > 1e-5 {
        20.0 * (global_max as f64).log10()
    } else {
        -96.0
    };
    if global_max > 0.0 {
        for v in &mut peaks {
            *v /= global_max;
        }
    }
    (peaks, peak_dbfs)
}

pub fn format_dbfs(dbfs: f64) -> String {
    if !dbfs.is_finite() || dbfs <= -95.5 {
        "-∞ dBFS".to_owned()
    } else {
        format!("{dbfs:+.1} dBFS")
    }
}

pub fn format_timecode(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "0:00".to_owned();
    }
    let min = (seconds / 60.0).floor() as u64;
    let sec = (seconds % 60.0).floor() as u64;
    format!("{min}:{sec:02}")
}

pub async fn decode_audio_analysis(src: &str) -> Result<AudioAnalysis, String> {
    if let Some(hit) = cached_analysis(src) {
        return Ok(hit);
    }
    let window = web_sys::window().ok_or_else(|| "window unavailable".to_owned())?;
    let init = RequestInit::new();
    init.set_cache(RequestCache::Default);
    let resp_val = JsFuture::from(window.fetch_with_str_and_init(src, &init))
        .await
        .map_err(|_| "fetch failed".to_owned())?;
    let resp: Response = resp_val
        .dyn_into()
        .map_err(|_| "invalid response".to_owned())?;
    if !resp.ok() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let ab_promise = resp
        .array_buffer()
        .map_err(|_| "buffer failed".to_owned())?;
    let ab_val = JsFuture::from(ab_promise)
        .await
        .map_err(|_| "arrayBuffer failed".to_owned())?;
    let array_buffer: js_sys::ArrayBuffer = ab_val
        .dyn_into()
        .map_err(|_| "not an ArrayBuffer".to_owned())?;

    let ctx =
        OfflineAudioContext::new_with_number_of_channels_and_length_and_sample_rate(1, 1, 44100.0)
            .map_err(|_| "OfflineAudioContext unavailable".to_owned())?;
    let decode_promise = ctx
        .decode_audio_data(&array_buffer)
        .map_err(|_| "decode_audio_data failed".to_owned())?;
    let decoded_val = JsFuture::from(decode_promise)
        .await
        .map_err(|_| "audio decode error".to_owned())?;
    let buffer: AudioBuffer = decoded_val
        .dyn_into()
        .map_err(|_| "invalid AudioBuffer".to_owned())?;

    let duration_sec = buffer.duration();
    let left = buffer
        .get_channel_data(0)
        .map_err(|_| "channel 0 unavailable".to_owned())?;
    let right = if buffer.number_of_channels() > 1 {
        buffer.get_channel_data(1).ok()
    } else {
        None
    };
    let (peaks, peak_dbfs) = compute_peaks_and_dbfs(&left, right.as_deref(), PEAK_COLUMNS);
    let analysis = AudioAnalysis {
        peaks,
        peak_dbfs,
        duration_sec,
    };
    store_cache(src.to_owned(), analysis.clone());
    Ok(analysis)
}

pub fn draw_waveform(
    canvas: &HtmlCanvasElement,
    analysis: Option<&AudioAnalysis>,
    ratio: f64,
    accent: bool,
) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let rect = canvas.get_bounding_client_rect();
    let dpr = window.device_pixel_ratio().clamp(1.0, 2.0);
    let width = (rect.width() * dpr).round().max(1.0) as u32;
    let height = (rect.height() * dpr).round().max(1.0) as u32;
    if canvas.width() != width || canvas.height() != height {
        canvas.set_width(width);
        canvas.set_height(height);
    }
    let Ok(Some(ctx_val)) = canvas.get_context("2d") else {
        return;
    };
    let Ok(ctx) = ctx_val.dyn_into::<CanvasRenderingContext2d>() else {
        return;
    };
    let style = window.get_computed_style(canvas).ok().flatten();
    let prop = |name: &str, fallback: &str| -> String {
        style
            .as_ref()
            .and_then(|s| s.get_property_value(name).ok())
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| fallback.to_owned())
    };
    let played = if accent {
        prop("--accent", "#3b8cff")
    } else {
        prop("--ink-2", "#a1a1a6")
    };
    let unplayed = if accent {
        prop("--wave-accent", "#2c548f")
    } else {
        prop("--wave-idle", "#4a4a4f")
    };
    let axis = prop("--rule-strong", "rgba(237,237,237,0.14)");

    let w = width as f64;
    let h = height as f64;
    ctx.clear_rect(0.0, 0.0, w, h);

    // Subtle center baseline rule across the deck.
    ctx.set_fill_style_str(&axis);
    ctx.fill_rect(0.0, (h * 0.5).floor(), w, 1.0);

    let bar_w = 2.0 * dpr;
    let gap = 1.0 * dpr;
    let step_px = bar_w + gap;
    let bars = (w / step_px).floor() as usize;
    if bars == 0 {
        return;
    }
    let split = ratio.clamp(0.0, 1.0) * (bars as f64);
    let mid = h * 0.5;
    let max_bar = (h - 4.0 * dpr).max(dpr);

    for b in 0..bars {
        let mut level = 0.03_f64;
        if let Some(data) = analysis
            && !data.peaks.is_empty()
        {
            let from = (b * data.peaks.len()) / bars;
            let to = (((b + 1) * data.peaks.len()) / bars)
                .max(from + 1)
                .min(data.peaks.len());
            for &sample in &data.peaks[from..to] {
                if (sample as f64) > level {
                    level = sample as f64;
                }
            }
        }
        let bar_h = (level * max_bar).max(2.0 * dpr);
        ctx.set_fill_style_str(if (b as f64) < split {
            &played
        } else {
            &unplayed
        });
        ctx.fill_rect((b as f64) * step_px, mid - bar_h * 0.5, bar_w, bar_h);
    }

    // Playhead needle when active or scrubbed.
    if ratio > 0.0 && ratio < 1.0 {
        let px = (ratio * w).round();
        ctx.set_fill_style_str(&played);
        ctx.fill_rect(px, 0.0, dpr.max(1.0), h);
    }
}

pub fn pause_all_audio_except(keep: Option<&HtmlAudioElement>) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let Ok(nodes) = doc.query_selector_all("audio") else {
        return;
    };
    for i in 0..nodes.length() {
        if let Some(node) = nodes.item(i)
            && let Ok(audio) = node.dyn_into::<HtmlAudioElement>()
        {
            let is_same = keep.is_some_and(|k| {
                std::ptr::eq(k as *const _, &audio as *const _) || k.is_same_node(Some(&audio))
            });
            if !is_same {
                let _ = audio.pause();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_and_dbfs_math_is_accurate() {
        let silence = vec![0.0; 128];
        let (peaks, dbfs) = compute_peaks_and_dbfs(&silence, None, 16);
        assert_eq!(peaks.len(), 16);
        assert!(peaks.iter().all(|&p| p == 0.0));
        assert!(dbfs <= -95.5);

        let full = vec![0.5_f32; 128];
        let (peaks, dbfs) = compute_peaks_and_dbfs(&full, None, 8);
        assert!((peaks[0] - 1.0).abs() < 1e-6);
        assert!((dbfs - (-6.0206)).abs() < 0.05);
    }

    #[test]
    fn timecode_formats_minutes_and_seconds() {
        assert_eq!(format_timecode(0.0), "0:00");
        assert_eq!(format_timecode(125.7), "2:05");
        assert_eq!(format_timecode(f64::NAN), "0:00");
    }
}
