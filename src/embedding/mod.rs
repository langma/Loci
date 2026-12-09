//! Text-to-vector embedding pipeline.
//!
//! Provides the [`EmbeddingProvider`] trait and a local implementation using
//! all-MiniLM-L6-v2 (384 dimensions, L2-normalized). The provider is created
//! via [`create_provider`] from configuration.

pub mod local;

use anyhow::Result;

/// Number of dimensions in the embedding vectors (all-MiniLM-L6-v2).
pub const EMBEDDING_DIM: usize = 384;

/// Trait for embedding text into vectors.
///
/// Implementations produce L2-normalized vectors of exactly [`EMBEDDING_DIM`] dimensions.
/// All methods are synchronous — callers in async contexts should use
/// `tokio::task::spawn_blocking`.
#[allow(dead_code)]
pub trait EmbeddingProvider: Send + Sync {
    /// Embed a single text string into a vector.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Embed a batch of text strings. Implementations may override for batched inference.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }

    /// Return the number of dimensions this provider produces.
    fn dimensions(&self) -> usize {
        EMBEDDING_DIM
    }

    /// Split `text` into consecutive windows of at most `max_tokens` model tokens
    /// (never more than the model reads), aligned to the end so the last window holds
    /// the trailing words, cut at word boundaries where possible. A word longer than
    /// the window is cut inside it, and a word-piece fragment can tokenize longer on its
    /// own: from 4 tokens up the pieces are shrunk to fit, but a 1-3 token budget can't
    /// always be met. `None` if the provider has no tokenizer (callers fall back to a
    /// word count).
    fn windows(&self, _text: &str, _max_tokens: usize) -> Option<Vec<String>> {
        None
    }
}

/// Create an embedding provider from config.
///
/// Currently only `"local"` is supported (ONNX Runtime + all-MiniLM-L6-v2).
/// Returns an error if model files are not found — run `loci model download` first.
pub fn create_provider(
    config: &crate::config::EmbeddingConfig,
) -> Result<Box<dyn EmbeddingProvider>> {
    match config.provider.as_str() {
        "local" => {
            let provider = local::LocalEmbeddingProvider::new(config)?;
            Ok(Box::new(provider))
        }
        other => anyhow::bail!("unknown embedding provider: {other}. Supported: local"),
    }
}

/// An embedding provider created on first use instead of at startup, so the server and
/// lexical commands work without the model files. Creation is retried on each use
/// until it succeeds (for example after `loci model download`); failures are reported
/// as "model unavailable" errors for that operation only.
pub struct LazyProvider {
    config: crate::config::EmbeddingConfig,
    inner: std::sync::Mutex<Option<std::sync::Arc<dyn EmbeddingProvider>>>,
    create: fn(&crate::config::EmbeddingConfig) -> Result<Box<dyn EmbeddingProvider>>,
}

impl LazyProvider {
    /// Wrap a config; nothing is loaded yet.
    pub fn new(config: crate::config::EmbeddingConfig) -> Self {
        Self::with_factory(config, create_provider)
    }

    /// As [`LazyProvider::new`], with a custom factory (for tests).
    pub fn with_factory(
        config: crate::config::EmbeddingConfig,
        create: fn(&crate::config::EmbeddingConfig) -> Result<Box<dyn EmbeddingProvider>>,
    ) -> Self {
        Self {
            config,
            inner: std::sync::Mutex::new(None),
            create,
        }
    }

    fn get(&self) -> Result<std::sync::Arc<dyn EmbeddingProvider>> {
        // A panic while loading (for example in the ONNX runtime) must not lock every
        // later call out: the slot is still `None`, so recover and retry.
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = guard.as_ref() {
            return Ok(std::sync::Arc::clone(p));
        }
        let p: std::sync::Arc<dyn EmbeddingProvider> = std::sync::Arc::from(
            (self.create)(&self.config).map_err(|e| {
                anyhow::anyhow!(
                    "embedding model unavailable ({e:#}); run `loci model download`, or use mode \"lexical\" for search"
                )
            })?,
        );
        *guard = Some(std::sync::Arc::clone(&p));
        Ok(p)
    }
}

impl EmbeddingProvider for LazyProvider {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.get()?.embed(text)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.get()?.embed_batch(texts)
    }

    fn windows(&self, text: &str, max_tokens: usize) -> Option<Vec<String>> {
        self.get().ok()?.windows(text, max_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    struct Fixed;
    impl EmbeddingProvider for Fixed {
        fn embed(&self, _: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0; EMBEDDING_DIM])
        }
    }

    /// Fails, then panics, then succeeds.
    fn flaky(_: &crate::config::EmbeddingConfig) -> Result<Box<dyn EmbeddingProvider>> {
        match CALLS.fetch_add(1, Ordering::SeqCst) {
            0 => anyhow::bail!("model.onnx not found"),
            1 => panic!("runtime failed to load"),
            _ => Ok(Box::new(Fixed)),
        }
    }

    #[test]
    fn lazy_provider_retries_after_failure_and_after_a_panic() {
        let p = LazyProvider::with_factory(crate::config::EmbeddingConfig::default(), flaky);
        let err = p.embed("x").unwrap_err().to_string();
        assert!(
            err.contains("model unavailable") && err.contains("model.onnx"),
            "{err}"
        );
        let p = std::sync::Arc::new(p);
        let q = std::sync::Arc::clone(&p);
        assert!(
            std::thread::spawn(move || q.embed("x")).join().is_err(),
            "panicked"
        );
        assert_eq!(p.embed("x").unwrap().len(), EMBEDDING_DIM);
        assert_eq!(CALLS.load(Ordering::SeqCst), 3);
        // Cached from now on.
        p.embed("y").unwrap();
        assert_eq!(CALLS.load(Ordering::SeqCst), 3);
    }
}
