// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use super::{
    CallError, ConnectionError, Error, OtherError, ParseJsonError, StreamError, TimeoutError,
    shared::Part,
};

/// The error of reading the bytes of a body.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
#[non_exhaustive]
pub enum BodyError {
    /// A read or end-to-end timeout elapsed.
    Timeout(#[from] TimeoutError),
    /// The connection was lost before the body was complete, or the stream that the body is made
    /// from failed.
    Connection(#[from] ConnectionError),
    /// The body is made from a stream that failed with [`CallError::other`], or with an error that
    /// has no variant here. Use [`downcast_ref`](Self::downcast_ref) to get the inner error.
    Other(OtherError),
}

impl BodyError {
    pub(super) fn part(&self) -> Part<'_> {
        match self {
            Self::Timeout(e) => Part::Timeout(e),
            Self::Connection(e) => Part::Connection(e),
            Self::Other(e) => e.part(),
        }
    }

    fn widen(self) -> CallError {
        match self {
            Self::Timeout(e) => CallError::Timeout(e),
            Self::Connection(e) => CallError::Connection(e),
            Self::Other(e) => e.unwrap_call(),
        }
    }
}

impl From<BodyError> for StreamError {
    fn from(error: BodyError) -> Self {
        error.widen().in_stream()
    }
}

impl From<BodyError> for CallError {
    fn from(error: BodyError) -> Self {
        error.widen()
    }
}

impl From<BodyError> for Error {
    fn from(error: BodyError) -> Self {
        error.widen().into()
    }
}

impl CallError {
    /// A body that is made from a stream of events can fail with what the events failed with.
    pub(crate) fn in_body(self) -> BodyError {
        match self {
            Self::Timeout(e) => BodyError::Timeout(e),
            Self::Connection(e) => BodyError::Connection(e),
            Self::Other(e) => BodyError::Other(e),
            error => BodyError::Other(OtherError::of_call(error)),
        }
    }
}

/// The error of [`Body::json`](crate::transport::Body::json).
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
#[non_exhaustive]
pub enum BodyJsonError {
    /// The body could not be read.
    Body(#[from] BodyError),
    /// The body is not JSON, or does not fit the type.
    ParseJson(#[from] ParseJsonError),
}

impl BodyJsonError {
    pub(super) fn part(&self) -> Part<'_> {
        match self {
            Self::Body(e) => e.part(),
            Self::ParseJson(e) => Part::ParseJson(e),
        }
    }
}

/// Converts like a [`BodyError`], or into [`CallError::Other`] if the body does not parse.
impl From<BodyJsonError> for CallError {
    fn from(error: BodyJsonError) -> Self {
        match error {
            BodyJsonError::Body(e) => e.into(),
            BodyJsonError::ParseJson(e) => Self::other(e),
        }
    }
}

/// Converts like a [`BodyError`], or into [`Error::ParseJson`].
impl From<BodyJsonError> for Error {
    fn from(error: BodyJsonError) -> Self {
        match error {
            BodyJsonError::Body(e) => e.into(),
            BodyJsonError::ParseJson(e) => e.into(),
        }
    }
}
