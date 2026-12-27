"""Configuration dataclasses for NVC v2 44.1 kHz training, finetuning, and inference."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class AudioConfig:
    sr: int = 44_100
    analysis_sr: int = 16_000
    n_fft: int = 2048
    win_size: int = 2048
    hop_size: int = 512
    n_mels: int = 128
    fmin: float = 40.0
    fmax: float = 16_000.0
    mel_mean: float = -6.0
    mel_std: float = 2.5
    mel_mean_128: tuple[float, ...] = ()
    mel_std_128: tuple[float, ...] = ()
    crop_frames: int = 301
    vocoder_type: str = "pc_nsf_hifigan"

    @classmethod
    def from_dict(cls, raw: dict) -> AudioConfig:
        d = dict(raw)
        if "vocoder_type" not in d and float(d.get("fmax", 16_000.0)) > 20_000.0:
            d["vocoder_type"] = "bigvgan"
        return cls(**d)

    @property
    def crop_samples(self) -> int:
        return self.crop_frames * self.hop_size

    @property
    def frame_rate(self) -> float:
        return self.sr / self.hop_size


@dataclass(frozen=True)
class ModelConfig:
    encoder_name: str = "contentvec"
    encoder_layer: int = 7
    do_normalize: bool = False
    use_active_in: bool = False
    content_norm: str = "frame_ln"
    active_in_rms_db: float = -45.0
    content_in_dim: int = 768
    bottleneck_dim: int = 256
    content_dim: int = 512
    use_bn_bottleneck: bool = True
    use_harm_comb: bool = True
    f0_harmonics: int = 8
    f0_embed_dim: int = 128
    rms_embed_dim: int = 64
    model_dim: int = 512
    num_heads: int = 8
    convnext_layers: int = 4
    convnext_kernel: int = 7
    convnext_mult: int = 2
    dit_layers: int = 8
    ffn_hidden: int = 1024
    adaln_bottleneck: int = 256
    n_mels: int = 128
    num_speakers: int = 56
    spk_dropout_prob: float = 0.10
    use_spk_norm: bool = False
    use_cond_film: bool = False
    use_decoupled_adaln: bool = False
    use_timbre_xattn: bool = False
    timbre_tokens: int = 16
    timbre_xattn_every: int = 1
    use_timbre_perceiver: bool = False
    use_baked_timbre_tokens: bool = False
    grad_checkpoint: bool = False

    @classmethod
    def from_dict(cls, raw: dict) -> ModelConfig:
        d = dict(raw)
        if "content_norm" not in d:
            d["content_norm"] = "active_in" if d.get("use_active_in", True) else "none"
        if "use_bn_bottleneck" not in d:
            d["use_bn_bottleneck"] = False
        return cls(**d)


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 2
    max_steps: int = 12_000
    warmup_steps: int = 300
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    val_every: int = 2000
    log_every: int = 100
    save_every: int = 4000
    perturb_prob: float = 0.75
    silence_prob: float = 0.12
    rms_dropout_prob: float = 0.20
    w_mse: float = 0.25
    hf_weight_lambda: float = 0.0
    w_inv: float = 0.35
    w_cov: float = 0.05
    w_var: float = 1.0
    grl_lambda_max: float = 0.40
    grl_start_step: int = 300
    grl_end_step: int = 1500
    inv_start_step: int = 300
    inv_end_step: int = 1500
    adv_lr: float = 1e-3
    num_workers: int = 4
    seed: int = 1337
    v3_spectral: bool = False
    spectral_mode: str = "v2"
    pitch_perturb_range: tuple[float, float] = (0.0, 0.0)
    pitch_perturb_prob: float = 0.0
    degrade_prob: float = 0.0
    bn_degrade_prob: float = 0.0
    f0_drop_prob: float = 0.0
    adv_lr_decay: bool = True
    sampler_mode: str = "speaker"
    bn_noise_std: float = 0.0
    gpu_pitch_perturb: float = 0.0
    gpu_pitch_prob: float = 0.55
    perturb_warp_min: float = 0.78
    perturb_warp_max: float = 1.28
    perturb_eq_db: float = 7.0
    two_view_inv: bool = False
    inv_pert_only: bool = False

    def scaled_schedules(self) -> TrainConfig:
        """Keep GRL/invariance ramps compact (600..3000 on 100k runs) so CFM never locks onto bottleneck speaker leakage."""
        scale = min(2.0, max(1.0, self.max_steps / 12_000.0))
        return replace(
            self,
            grl_start_step=round(self.grl_start_step * scale),
            grl_end_step=round(self.grl_end_step * scale),
            inv_start_step=round(self.inv_start_step * scale),
            inv_end_step=round(self.inv_end_step * scale),
        )


@dataclass(frozen=True)
class FinetuneConfig:
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 2500
    warmup_steps: int = 100
    lr: float = 1.5e-4
    min_lr: float = 1.5e-5
    spk_lr_mult: float = 5.0
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    log_every: int = 50
    save_every: int = 1250
    perturb_prob: float = 0.35
    perturb_warp_range: tuple[float, float] = (0.88, 1.14)
    perturb_eq_db: float = 4.0
    pitch_shift_range: tuple[float, float] = (0.0, 0.0)
    pitch_perturb_prob: float = 0.0
    degrade_prob: float = 0.0
    f0_drop_prob: float = 0.0
    v3_spectral: bool = False
    l2sp_weight: float = 0.0
    null_cfg_prob: float = 0.0
    grad_checkpoint: bool = False
    silence_prob: float = 0.12
    rms_dropout_prob: float = 0.20
    heldout_tail_sec: float = 180.0
    num_workers: int = 2
    seed: int = 2026
    tags: tuple[str, ...] = field(default_factory=tuple)
