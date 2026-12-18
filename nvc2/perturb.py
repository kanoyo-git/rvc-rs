"""Phase-preserving GPU formant warp + 6-band log-EQ + pitch shift + acoustic degradation."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def praat_psola_pitch_shift(wav_16k_np: np.ndarray, shift_st: float, sr: int = 16_000) -> np.ndarray:
    """Formant-preserving TD-PSOLA pitch shift at 16 kHz for content-encoder invariance."""
    if abs(shift_st) < 0.15 or wav_16k_np.size < 640:
        return wav_16k_np.astype(np.float32, copy=True)
    rms_in = float(np.sqrt(np.mean(wav_16k_np.astype(np.float64) ** 2) + 1e-12))
    if rms_in < 1e-4:
        return wav_16k_np.astype(np.float32, copy=True)

    import parselmouth

    ratio = float(2.0 ** (shift_st / 12.0))
    snd = parselmouth.Sound(wav_16k_np.astype(np.float64), sampling_frequency=sr)
    manip = parselmouth.praat.call(snd, "To Manipulation", 0.01, 60.0, 800.0)
    pt = parselmouth.praat.call(manip, "Extract pitch tier")
    parselmouth.praat.call(pt, "Multiply frequencies", snd.xmin, snd.xmax, ratio)
    parselmouth.praat.call([pt, manip], "Replace pitch tier")
    res = parselmouth.praat.call(manip, "Get resynthesis (overlap-add)")
    out = res.values[0].astype(np.float32)
    target_n = int(wav_16k_np.shape[0])
    if out.shape[0] < target_n:
        out = np.pad(out, (0, target_n - out.shape[0]))
    else:
        out = out[:target_n]
    if not np.isfinite(out).all():
        return wav_16k_np.astype(np.float32, copy=True)
    rms_out = float(np.sqrt(np.mean(out.astype(np.float64) ** 2) + 1e-12))
    scale = min(2.0, max(0.5, rms_in / rms_out))
    return (out * scale).astype(np.float32)


def praat_psola_pitch_shift_batch(
    wav_16k: torch.Tensor,
    shifts_st: torch.Tensor,
    valid_samples_16k: torch.Tensor | None = None,
    sr: int = 16_000,
) -> torch.Tensor:
    """Apply formant-preserving Praat PSOLA pitch shifts across active samples of a batch."""
    B, N = wav_16k.shape
    out = wav_16k.detach().clone()
    if not bool((shifts_st.float().abs() >= 0.15).any()):
        return out
    wav_cpu = wav_16k.detach().float().cpu().numpy()
    shifts_list = shifts_st.detach().float().cpu().tolist()
    valid_list = valid_samples_16k.detach().long().cpu().tolist() if valid_samples_16k is not None else [N] * B
    for b in range(B):
        st = float(shifts_list[b])
        vb = max(0, min(N, int(valid_list[b])))
        if abs(st) < 0.15 or vb < 640:
            if vb < N:
                out[b, vb:].zero_()
            continue
        shifted = praat_psola_pitch_shift(wav_cpu[b, :vb], st, sr=sr)
        out[b, :vb] = torch.from_numpy(shifted).to(device=out.device, dtype=out.dtype)
        if vb < N:
            out[b, vb:].zero_()
    return out


def _match_rms_and_mask(out: torch.Tensor, ref_x: torch.Tensor, valid_samples: torch.Tensor) -> torch.Tensor:
    N = ref_x.shape[1]
    s_mask = (torch.arange(N, device=ref_x.device).unsqueeze(0) < valid_samples.unsqueeze(1)).float()
    denom = valid_samples.clamp_min(1).float().unsqueeze(1)
    in_rms = torch.sqrt((ref_x * s_mask).square().sum(dim=1, keepdim=True) / denom + 1e-12)
    out_rms = torch.sqrt((out * s_mask).square().sum(dim=1, keepdim=True) / denom + 1e-12)
    return out * (in_rms / out_rms).clamp(0.5, 2.0) * s_mask


@torch.no_grad()
def gpu_pitch_shift(
    wav_16k: torch.Tensor,
    shifts_st: torch.Tensor,
    valid_samples_16k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast time-preserving batched GPU phase-vocoder pitch shift for 16 kHz waveforms."""
    B, N = wav_16k.shape
    device = wav_16k.device
    if valid_samples_16k is None:
        valid_samples_16k = torch.full((B,), N, device=device, dtype=torch.long)
    active = shifts_st.float().abs() >= 0.15
    if not bool(active.any()):
        return wav_16k.clone()

    x = wav_16k.float()
    n_fft, hop = 1024, 256
    win = torch.hann_window(n_fft, device=device)
    stft = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    _, F_bins, T_a = stft.shape

    beta = (2.0 ** (shifts_st.float() / 12.0)).clamp(0.5, 2.0)
    T_s = max(T_a, int(math.ceil(T_a * float(beta.max().item()))) + 2)
    mag, ang = stft.abs(), torch.angle(stft)
    d_phi_exp = (2.0 * math.pi * hop / n_fft) * torch.arange(F_bins, device=device, dtype=torch.float32).view(1, F_bins, 1)
    d_ang = torch.zeros_like(ang)
    d_ang[:, :, 1:] = ang[:, :, 1:] - ang[:, :, :-1] - d_phi_exp
    d_ang = d_ang - (2.0 * math.pi) * torch.round(d_ang / (2.0 * math.pi))
    true_adv = d_phi_exp + d_ang

    t_src = (torch.arange(T_s, device=device, dtype=torch.float32).view(1, T_s) / beta.view(B, 1)).clamp(0.0, float(T_a - 1) - 1e-4)
    i0 = t_src.long().clamp(max=max(0, T_a - 2))
    i1 = (i0 + 1).clamp(max=T_a - 1)
    frac = (t_src - i0.float()).view(B, 1, T_s)
    idx0 = i0.view(B, 1, T_s).expand(B, F_bins, T_s)
    idx1 = i1.view(B, 1, T_s).expand(B, F_bins, T_s)
    mag_s = (1.0 - frac) * mag.gather(2, idx0) + frac * mag.gather(2, idx1)

    bin_idx = torch.arange(F_bins, device=device, dtype=torch.float32).view(1, F_bins, 1)
    nyq_cut = (float(F_bins - 1) / beta.clamp(min=1.0)).view(B, 1, 1)
    mag_s = mag_s * (bin_idx <= nyq_cut).float()

    adv_s = true_adv.gather(2, idx0)
    phase_s = torch.zeros_like(adv_s)
    phase_s[:, :, 0] = ang[:, :, 0]
    phase_s[:, :, 1:] = ang[:, :, 0:1] + torch.cumsum(adv_s[:, :, 1:], dim=2)
    y_st = torch.istft(
        mag_s * torch.polar(torch.ones_like(mag_s), phase_s),
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        length=(T_s - 1) * hop + 1,
    )
    L_s = y_st.shape[1]
    n_idx = torch.arange(N, device=device, dtype=torch.float32).view(1, N) * beta.view(B, 1)
    norm_x = (n_idx / max(L_s - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([norm_x, torch.zeros_like(norm_x)], dim=-1).view(B, 1, N, 2)
    y_out = F.grid_sample(y_st.view(B, 1, 1, L_s), grid, mode="bicubic", padding_mode="zeros", align_corners=True).view(B, N)
    y_out = _match_rms_and_mask(y_out, x, valid_samples_16k)
    return torch.where(active.view(B, 1), y_out, wav_16k)


@torch.no_grad()
def gpu_acoustic_degrade(
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None = None,
    apply_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply randomized bandlimit / reverb / noise bleed / soft-clipping to encoder input only."""
    B, N = wav_16k.shape
    device = wav_16k.device
    if valid_samples_16k is None:
        valid_samples_16k = torch.full((B,), N, device=device, dtype=torch.long)
    if apply_mask is None:
        apply_mask = torch.ones(B, device=device, dtype=torch.bool)
    if not bool(apply_mask.any()):
        return wav_16k.clone()

    x = wav_16k.float()
    out = x.clone()
    kinds = torch.randint(0, 4, (B,), device=device)

    # 0: Bandlimit / narrowband stem simulation (2600..6200 Hz lowpass + 80..300 Hz highpass)
    m0 = apply_mask & (kinds == 0)
    if bool(m0.any()):
        idx0 = torch.nonzero(m0, as_tuple=False).flatten()
        x0 = x[idx0]
        K = x0.shape[0]
        freqs = torch.fft.rfftfreq(N, d=1.0 / 16_000.0, device=device).view(1, -1)
        lo_cut = torch.empty((K, 1), device=device).uniform_(80.0, 320.0)
        hi_cut = torch.empty((K, 1), device=device).uniform_(2600.0, 6200.0)
        hp = torch.clamp((freqs - lo_cut * 0.6) / (lo_cut * 0.8 + 1.0), 0.0, 1.0)
        lp = torch.clamp((hi_cut * 1.15 - freqs) / (hi_cut * 0.30 + 1.0), 0.0, 1.0)
        filt = torch.sin(0.5 * math.pi * hp) * torch.sin(0.5 * math.pi * lp)
        out[idx0] = torch.fft.irfft(torch.fft.rfft(x0) * filt, n=N)

    # 1: Synthetic room reverb (RT60 0.20..0.65s, wet 0.15..0.35)
    m1 = apply_mask & (kinds == 1)
    if bool(m1.any()):
        idx1 = torch.nonzero(m1, as_tuple=False).flatten()
        x1 = x[idx1]
        K = x1.shape[0]
        ir_len = min(N, 6400)
        pre = 96
        t_ir = torch.arange(max(1, ir_len - pre), device=device, dtype=torch.float32).view(1, -1) / 16_000.0
        rt60 = torch.empty((K, 1), device=device).uniform_(0.20, 0.65)
        wet = torch.empty((K, 1), device=device).uniform_(0.15, 0.35)
        tail = torch.randn((K, t_ir.shape[1]), device=device) * torch.exp(-6.908 * t_ir / rt60)
        tail = tail / torch.sqrt(tail.square().sum(dim=1, keepdim=True) + 1e-12) * wet
        ir = torch.zeros((K, N), device=device)
        ir[:, 0] = 1.0
        ir[:, pre : pre + tail.shape[1]] = tail
        out[idx1] = torch.fft.irfft(torch.fft.rfft(x1) * torch.fft.rfft(ir), n=N)

    # 2: Noise bleed (1/f^p pink-to-white noise, SNR 10..26 dB)
    m2 = apply_mask & (kinds == 2)
    if bool(m2.any()):
        idx2 = torch.nonzero(m2, as_tuple=False).flatten()
        x2 = x[idx2]
        K = x2.shape[0]
        s_m = (torch.arange(N, device=device).unsqueeze(0) < valid_samples_16k[idx2].unsqueeze(1)).float()
        den = valid_samples_16k[idx2].clamp_min(1).float().unsqueeze(1)
        rms_sig = torch.sqrt((x2 * s_m).square().sum(dim=1, keepdim=True) / den + 1e-10)
        freqs = torch.fft.rfftfreq(N, d=1.0 / 16_000.0, device=device).clamp_min(40.0).view(1, -1)
        slope = torch.empty((K, 1), device=device).uniform_(0.0, 0.55)
        white = torch.randn((K, N), device=device)
        colored = torch.fft.irfft(torch.fft.rfft(white) * freqs.pow(-slope), n=N)
        colored = colored / torch.sqrt(colored.square().mean(dim=1, keepdim=True) + 1e-12)
        snr_db = torch.empty((K, 1), device=device).uniform_(10.0, 26.0)
        noise_amp = rms_sig * (10.0 ** (-snr_db / 20.0))
        out[idx2] = x2 + colored * noise_amp

    # 3: Soft clipping / hot limiter distortion
    m3 = apply_mask & (kinds == 3)
    if bool(m3.any()):
        idx3 = torch.nonzero(m3, as_tuple=False).flatten()
        x3 = x[idx3]
        pk = x3.abs().amax(dim=1, keepdim=True).clamp_min(1e-5)
        drive = torch.empty((len(idx3), 1), device=device).uniform_(1.6, 3.2)
        out[idx3] = torch.tanh(drive * (x3 / pk)) / torch.tanh(drive) * pk

    out = _match_rms_and_mask(out, x, valid_samples_16k)
    return torch.where(apply_mask.view(B, 1), out, wav_16k)


@torch.no_grad()
def gpu_timbre_perturb(
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None = None,
    apply_mask: torch.Tensor | None = None,
    warp_range: tuple[float, float] = (0.78, 1.28),
    eq_db_range: float = 7.0,
    pitch_shift_range: tuple[float, float] = (0.0, 0.0),
    degrade_prob: float = 0.0,
) -> torch.Tensor:
    """Apply optional pitch shift, formant-envelope warp, smooth 6-knot log-EQ, and acoustic degradations."""
    B, N = wav_16k.shape
    device = wav_16k.device
    if valid_samples_16k is None:
        valid_samples_16k = torch.full((B,), N, device=device, dtype=torch.long)
    if apply_mask is None:
        apply_mask = torch.ones(B, device=device, dtype=torch.bool)

    x_base = wav_16k.float()
    p_apply = torch.zeros(B, device=device, dtype=torch.bool)
    shifts = torch.zeros((B,), device=device, dtype=torch.float32)
    if bool(apply_mask.any()):
        if abs(pitch_shift_range[1] - pitch_shift_range[0]) > 1e-3:
            p_apply = apply_mask & (torch.rand(B, device=device) < 0.55)
            shifts = torch.empty((B,), device=device).uniform_(pitch_shift_range[0], pitch_shift_range[1])
            shifts = torch.where(p_apply, shifts, torch.zeros_like(shifts))
            x_base = gpu_pitch_shift(x_base, shifts, valid_samples_16k)

        n_fft, hop = 512, 128
        win = torch.hann_window(n_fft, device=device)
        stft = torch.stft(x_base, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
        F_bins = stft.shape[1]
        log_mag = torch.log(stft.abs().clamp_min(1e-6))

        rad = 10
        kx = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
        gauss = torch.exp(-0.5 * (kx / 3.5).square())
        gauss = (gauss / gauss.sum()).view(1, 1, -1)
        bt = log_mag.permute(0, 2, 1).reshape(-1, 1, F_bins)
        env = F.conv1d(F.pad(bt, (rad, rad), mode="reflect"), gauss).view(B, -1, F_bins).permute(0, 2, 1)

        alpha = torch.empty((B, 1), device=device).uniform_(warp_range[0], warp_range[1])
        f_idx = (torch.arange(F_bins, device=device, dtype=torch.float32)[None, :] / alpha).clamp(0.0, float(F_bins - 1))
        i0 = f_idx.long().clamp(max=F_bins - 2)
        frac = (f_idx - i0.float())[:, :, None]
        i0_e = i0[:, :, None].expand(B, F_bins, stft.shape[2])
        gain_warp = (1.0 - frac) * env.gather(1, i0_e) + frac * env.gather(1, i0_e + 1) - env

        if eq_db_range > 0.0:
            anchors_hz = torch.tensor([80.0, 250.0, 750.0, 2000.0, 4500.0, 7800.0], device=device)
            anchors_log = torch.log2(anchors_hz)
            bin_log = torch.log2((torch.arange(F_bins, device=device, dtype=torch.float32) * (16_000.0 / n_fft)).clamp_min(40.0))
            knot_db = torch.empty((B, len(anchors_hz)), device=device).uniform_(-eq_db_range, eq_db_range)
            eq_db = torch.where((bin_log < anchors_log[0]).unsqueeze(0), knot_db[:, :1].expand(B, F_bins), torch.zeros((B, F_bins), device=device))
            for k in range(len(anchors_hz) - 1):
                l0, l1 = anchors_log[k], anchors_log[k + 1]
                in_seg = (bin_log >= l0) & (bin_log <= l1) if k < len(anchors_hz) - 2 else (bin_log >= l0)
                w = ((bin_log - l0) / (l1 - l0)).clamp(0.0, 1.0)
                seg_val = (1.0 - w).unsqueeze(0) * knot_db[:, k : k + 1] + w.unsqueeze(0) * knot_db[:, k + 1 : k + 2]
                eq_db = torch.where(in_seg.unsqueeze(0), seg_val, eq_db)
            gain_eq = (eq_db * (math.log(10.0) / 20.0)).unsqueeze(-1)
        else:
            gain_eq = 0.0

        total_gain = torch.exp((gain_warp + gain_eq).clamp(-1.8, 1.8))
        warped = torch.istft(stft * total_gain, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, length=N)
        warped = _match_rms_and_mask(warped, x_base, valid_samples_16k)
        s_mask = (torch.arange(N, device=device).unsqueeze(0) < valid_samples_16k.unsqueeze(1)).float()
        x_base = torch.where(apply_mask.view(B, 1), warped, x_base * s_mask)

    if degrade_prob > 0.0:
        d_mask = apply_mask & (~p_apply | (shifts.abs() < 4.0)) & (torch.rand(B, device=device) < degrade_prob)
        if bool(d_mask.any()):
            x_base = gpu_acoustic_degrade(x_base, valid_samples_16k, apply_mask=d_mask)

    s_mask = (torch.arange(N, device=device).unsqueeze(0) < valid_samples_16k.unsqueeze(1)).float()
    return torch.where(apply_mask.view(B, 1), x_base * s_mask, wav_16k)
