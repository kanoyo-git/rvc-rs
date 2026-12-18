#[cfg(feature = "inference")]
pub mod assets;
pub mod audio;
pub mod catalog;
pub mod checkpoint;
#[cfg(feature = "inference")]
pub mod cover;
#[cfg(feature = "inference")]
mod download;
#[cfg(feature = "inference")]
pub mod model;
#[cfg(feature = "inference")]
pub mod separation;
#[cfg(feature = "inference")]
pub mod web;
