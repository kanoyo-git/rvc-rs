//! NVC v2 (Discriminator-free Conditional Flow Matching + NSF-HiFiGAN / PC-NSF-HiFiGAN).

pub mod bottleneck;
pub mod cfm;
pub mod config;
pub mod content;
pub mod finetune;
pub mod losses;
pub mod mel;
pub mod perturb;
pub mod pipeline;
pub mod pitch;
pub mod vocoder;

#[cfg(test)]
mod tests;

pub use pipeline::{Nvc2Engine, Nvc2Options};
