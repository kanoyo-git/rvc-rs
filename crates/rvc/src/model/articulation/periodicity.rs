//! Reduce excessive regularity using only the rendered voice's own excitation and band powers.
use rustfft::num_complex::Complex64;

use super::{Frame, Spectrum, db, percentile90, reconstruct, smooth};

const SEED: u64 = 271_828;
const EDGES: [u32; 8] = [180, 400, 750, 1200, 1900, 2800, 4000, 5400];

// A stateless SplitMix64 sign per absolute sample keeps overlapping windows on one carrier.
fn sign(sample: usize) -> f64 {
    let mut z = (sample as u64)
        .wrapping_add(SEED)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    if (z ^ (z >> 31)) >> 63 == 0 {
        -1.0
    } else {
        1.0
    }
}

fn gaussian(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as isize;
    let mut kernel: Vec<_> = (-radius..=radius)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let total = kernel.iter().sum::<f64>();
    kernel.iter_mut().for_each(|w| *w /= total);
    kernel
}

fn convolve(values: &[f64], k: usize, kernel: &[f64]) -> f64 {
    let half = kernel.len() / 2;
    if k >= half && k + half < values.len() {
        return values[k - half..=k + half]
            .iter()
            .zip(kernel)
            .map(|(v, w)| v * w)
            .sum();
    }
    kernel
        .iter()
        .enumerate()
        .map(|(i, w)| values[(k + i).saturating_sub(half).min(values.len() - 1)] * w)
        .sum()
}

pub(super) fn apply(
    output: &mut [f32],
    n: usize,
    layout: &Spectrum,
    rate: u32,
    source: &[Frame],
    source_dynamic: &[[f64; 6]],
    cap: f64,
) {
    let size = layout.fft.len();
    let bins = size / 2 + 1;
    let mut fft = vec![Complex64::default(); size];
    let mut buffer = fft.clone();
    let mut scratch = vec![
        Complex64::default();
        layout
            .fft
            .get_inplace_scratch_len()
            .max(layout.inverse.get_inplace_scratch_len())
    ];
    let mut power = vec![0.0; bins];
    let mut levels = Vec::with_capacity(source.len());
    let mut periods = Vec::with_capacity(source.len());
    for t in 0..source.len() {
        layout.analyze(&output[..n], t, &mut fft, &mut scratch);
        for (p, v) in power.iter_mut().zip(&fft) {
            *p = v.norm_sqr();
        }
        let energy: f64 = layout
            .bands
            .iter()
            .map(|band| power[band.clone()].iter().sum::<f64>())
            .sum();
        levels.push(db(energy));
        let p = layout.periodicity(&power, &mut buffer, &mut scratch);
        periods.push((p[0] * p[1]).sqrt());
    }
    let peak = percentile90(&mut levels.clone());
    let gates: Vec<_> = source
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let ps = (source_dynamic[i][0] * source_dynamic[i][1]).sqrt();
            let po = periods[i];
            let active = smooth((s.level + 35.0) / 12.0) * smooth((levels[i] - peak + 35.0) / 12.0);
            smooth((po - ps - 0.095) / 0.25)
                * active
                * (1.0 - smooth((s.high - 0.24) / 0.28))
                * (1.0 - smooth((ps - 0.82) / 0.14))
                * smooth((po - 0.55) / 0.28)
        })
        .collect();
    if !gates.iter().any(|&g| g > 0.0) {
        return;
    }
    let temporal = gaussian(1.1);
    let gates: Vec<_> = (0..gates.len())
        .map(|i| convolve(&gates, i, &temporal))
        .collect();
    let spectral = gaussian(5.5 * size as f64 / rate as f64 * 40_000.0 / 2048.0);
    let kernel_limit = (5400 * size).div_ceil(rate as usize).min(bins);
    let region: Vec<_> = (0..kernel_limit)
        .map(|k| {
            let hz = k as f64 * rate as f64 / size as f64;
            smooth((hz - 180.0) / 220.0) * (1.0 - smooth((hz - 3800.0) / 1600.0))
        })
        .collect();
    let edges = EDGES.map(|hz| (hz as usize * size).div_ceil(rate as usize).min(bins));
    // Compute once for the entire native-rate file, before reconstruction updates output.
    let mut previous = 0.0;
    let carrier: Vec<_> = output[..n]
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let x = f64::from(x);
            let excitation = (x - 0.96 * previous) * sign(i);
            previous = x;
            excitation as f32
        })
        .collect();
    let mut carrier_fft = vec![Complex64::default(); size];
    reconstruct(
        layout,
        output,
        n,
        source.len(),
        (&mut fft, &mut buffer, &mut scratch),
        None,
        |t| (gates[t] > 0.0).then_some(t),
        |core_fft, delta, scratch, &t| {
            layout.analyze(&carrier, t, &mut carrier_fft, scratch);
            delta.fill(Complex64::default());
            for (value, v) in power.iter_mut().zip(core_fft) {
                *value = v.norm_sqr();
            }
            for pair in edges.windows(2) {
                let range = pair[0]..pair[1];
                let before: f64 = power[range.clone()].iter().sum();
                let mut after = 0.0;
                for k in range.clone() {
                    let alpha = cap * gates[t] * region[k];
                    let shaped = convolve(&power, k, &spectral);
                    let noise = carrier_fft[k] / carrier_fft[k].norm().max(1e-12);
                    delta[k] = core_fft[k] * (1.0 - alpha).sqrt() + noise * (alpha * shaped).sqrt();
                    after += delta[k].norm_sqr();
                }
                let scale = ((before + 1e-16) / (after + 1e-16)).sqrt();
                for k in range {
                    delta[k] = if region[k] > 0.0 {
                        delta[k] * scale - core_fft[k]
                    } else {
                        Complex64::default()
                    };
                    if k != 0 && k != size / 2 {
                        delta[size - k] = delta[k].conj();
                    }
                }
            }
            layout.inverse.process_with_scratch(delta, scratch);
        },
    );
}
