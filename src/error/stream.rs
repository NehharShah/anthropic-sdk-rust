// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use super::{
    CallError, ConnectionError, DecodeError, ErrorEvent, OtherError, TimeoutError, shared::Part,
};

/// The error of reading a response after its headers have arrived: the events of a stream, the
/// lines of a file, or a JSON body.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
#[non_exhaustive]
pub enum StreamError {
    /// The API sent an error inside the response, such as an error event in a stream.
    Event(#[from] ErrorEvent),
    /// A read or end-to-end timeout elapsed.
    Timeout(#[from] TimeoutError),
    /// The connection was lost before the response was complete.
    Connection(#[from] ConnectionError),
    /// The response could not be deserialized, or is [too large](DecodeError::is_too_large).
    Decode(#[from] DecodeError),
    /// A [middleware](crate::middleware) that wraps the response failed with
    /// [`CallError::other`], or with an error that has no variant here, such as the
    /// [`ApiError`](super::ApiError) of a request that it sent. Use
    /// [`downcast_ref`](Self::downcast_ref) to get the inner error.
    Other(OtherError),
}

impl StreamError {
    pub(super) fn part(&self) -> Part<'_> {
        match self {
            Self::Event(e) => Part::Event(e),
            Self::Timeout(e) => Part::Timeout(e),
            Self::Connection(e) => Part::Connection(e),
            Self::Decode(e) => Part::Decode(e),
            Self::Other(e) => e.part(),
        }
    }

    /// An error event becomes `Other`, and `in_stream` gives it back.
    pub(crate) fn into_call(self) -> CallError {
        match self {
            Self::Event(e) => CallError::event(e),
            Self::Timeout(e) => CallError::Timeout(e),
            Self::Connection(e) => CallError::Connection(e),
            Self::Decode(e) => CallError::Decode(e),
            Self::Other(e) => e.unwrap_call(),
        }
    }
}

impl CallError {
    /// Only a middleware sends a request while a response is read, so its errors are `Other`.
    pub(crate) fn in_stream(self) -> StreamError {
        match self {
            Self::Timeout(e) => StreamError::Timeout(e),
            Self::Connection(e) => StreamError::Connection(e),
            Self::Decode(e) => StreamError::Decode(e),
            Self::Other(e) => (e.into_event()).map_or_else(StreamError::Other, StreamError::Event),
            Self::Api(e) if e.status().is_success() => StreamError::Event(e.into_event()),
            error @ (Self::Api(_) | Self::Request(_)) => {
                StreamError::Other(OtherError::of_call(error))
            }
        }
    }
}
