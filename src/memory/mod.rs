//! Core memory engine — storage, search, relations, and maintenance.
//!
//! This module contains the write path ([`store`]), read path ([`search`]),
//! entity graph ([`relations`]), deletion ([`forget`]), statistics ([`stats`]),
//! and lifecycle management ([`maintenance`]). Type definitions live in [`types`].

pub mod about;
pub mod catalog;
pub mod consolidate;
pub mod context;
pub mod decay;
pub mod entities;
pub mod filters;
pub mod forget;
pub mod fused;
pub mod lexical;
pub mod list;
pub mod maintenance;
pub mod map;
pub mod metadata;
pub mod push;
pub mod relations;
pub mod review;
pub mod search;
pub mod seed;
pub mod split;
pub mod stats;
pub mod store;
pub mod terms;
pub mod types;
pub mod visibility;

/// `superseded_by` value of a soft-forgotten memory.
pub const FORGOTTEN_MARKER: &str = "forgotten";

/// Convert an f32 embedding slice to raw bytes for sqlite-vec.
pub fn embedding_to_bytes(embedding: &[f32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            embedding.as_ptr() as *const u8,
            std::mem::size_of_val(embedding),
        )
    }
}

/// Decode a stored sqlite-vec embedding (little-endian f32s).
pub fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Convert a cosine similarity threshold to L2 distance threshold.
///
/// sqlite-vec defaults to L2 distance. For L2-normalized vectors:
///   L2_dist = sqrt(2 * (1 - cosine_similarity))
pub fn cosine_threshold_to_l2(cosine_threshold: f64) -> f64 {
    (2.0 * (1.0 - cosine_threshold)).sqrt()
}
