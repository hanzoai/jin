//! Native Jin feature and latent-dynamics runtime.
//!
//! This crate operates on precomputed features. It does not contain a raw
//! text/image encoder, authenticate users, select production routes, send
//! network requests, or execute actions. Host policy remains authoritative.
//!
//! The host obtains `authenticated: &Scope`, artifact pins and candidate policy
//! independently of request JSON, after authentication and authorization. Passing
//! request labels back as the authenticated scope defeats that boundary. Private
//! artifact scope is pinned inside the artifact; relabeling a request cannot
//! grant a different project access to its learned parameters. Latent state
//! metadata is not a signature or proof that a particular encoder actually ran.

pub mod adapters;
mod contract;
mod model;

pub use contract::*;
pub use model::{sha256, Jin};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
