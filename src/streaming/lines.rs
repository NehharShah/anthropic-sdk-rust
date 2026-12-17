// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Splits a body into JSON Lines.

use std::{
    fmt,
    pin::Pin,
    task::{Context, Poll, ready},
};

use bytes::{Buf, Bytes, BytesMut};
use futures_util::{Stream, stream::FusedStream};
use serde::de::{DeserializeOwned, IgnoredAny};

use super::{BodyChunks, ByteStream};
use crate::{
    Unvalidated,
    call::{Decode, decode_custom, decode_reply, decode_unvalidated},
    error::{CallError, DecodeError, StreamError},
    telemetry::CallSpan,
    transport::Body,
    unvalidated::Head,
    wire::Wire,
};

/// A stream of the lines of a JSON Lines body, each deserialized as a `T`. Dropping it cancels the
/// request.
///
/// ```no_run
/// # async fn run(mut lines: anthropic::streaming::JsonlStream<serde_json::Value>) -> anthropic::Result<()> {
/// while let Some(line) = lines.try_next().await? {
///     println!("{line}");
/// }
/// # Ok(())
/// # }
/// ```
///
/// If a line cannot be deserialized, the stream yields a [`StreamError::Decode`] and continues. A
/// line longer than the [size limit](crate::ClientBuilder::max_event_bytes) also yields a
/// `StreamError::Decode`, but ends the stream. Any other error ends the stream too.
#[must_use = "dropping it cancels the request"]
pub struct JsonlStream<T> {
    pub(super) bytes: ByteStream,
    lines: Lines,
    span: CallSpan,
    decode: Decode<T>,
}

impl<T: DeserializeOwned> JsonlStream<T> {
    /// Creates a stream from a JSON Lines body, such as the contents of a file.
    ///
    /// Since the stream has no HTTP response, its `status()` always returns 200 and its
    /// `headers()` returns an empty map.
    pub fn from_jsonl(lines: impl Into<Body>) -> Self {
        Self::new(ByteStream::from_body(lines), decode_custom)
    }

    pub(crate) fn from_response(response: http::Response<BodyChunks>) -> Self {
        Self::new(ByteStream::from_response(response), decode_custom)
    }
}

impl<T> JsonlStream<T> {
    /// Returns the next item, or `None` at the end.
    ///
    /// This method is cancel safe: if its future is dropped, no item is lost.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as [`ByteStream::try_next`]. Also returns [`StreamError::Connection`] if
    /// the body ends in the middle of a value, and [`StreamError::Decode`] for a line that cannot be
    /// deserialized or is longer than the [size limit](crate::ClientBuilder::max_event_bytes).
    pub async fn try_next(&mut self) -> Result<Option<T>, StreamError> {
        futures_util::TryStreamExt::try_next(self).await
    }

    /// Collects the remaining items into a `Vec` or another collection.
    ///
    /// # Errors
    ///
    /// Returns the first error that [`try_next`](Self::try_next) returns.
    pub async fn try_collect<C: Default + Extend<T>>(self) -> Result<C, StreamError> {
        futures_util::TryStreamExt::try_collect(self).await
    }

    /// Returns the status of the response. It can be compared with a number: `status() == 200`.
    #[must_use]
    pub fn status(&self) -> http::StatusCode {
        self.bytes.status()
    }

    /// Returns the headers of the response.
    #[must_use]
    pub fn headers(&self) -> &http::HeaderMap {
        self.bytes.headers()
    }

    /// Returns the first value of a header, if it is present and valid UTF-8. The name is a
    /// `&str` or a constant from [`header`](crate::header).
    #[must_use]
    pub fn header(&self, name: impl http::header::AsHeaderName) -> Option<&str> {
        crate::dispatch::header_str(self.headers(), name)
    }

    /// Returns the id that the API assigned to the request. Include it when you report a
    /// problem with the request.
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        crate::dispatch::request_id(self.headers())
    }

    /// Returns the `anthropic-workspace-id` header of the response.
    #[doc(alias = "workspace_id")]
    #[must_use]
    pub fn request_workspace_id(&self) -> Option<&str> {
        self.header("anthropic-workspace-id")
    }

    pub(crate) fn of_wire(response: http::Response<BodyChunks>) -> Self
    where
        T: Wire,
    {
        Self::new(ByteStream::from_response(response), decode_reply)
    }

    pub(crate) fn unvalidated(self) -> JsonlStream<Unvalidated<T>> {
        JsonlStream {
            bytes: self.bytes.with_shared_head(),
            lines: self.lines,
            span: self.span,
            decode: decode_unvalidated,
        }
    }

    fn new(mut bytes: ByteStream, decode: Decode<T>) -> Self {
        Self {
            span: std::mem::take(&mut bytes.span),
            bytes,
            lines: Lines::default(),
            decode,
        }
    }
}

impl<T> Stream for JsonlStream<T> {
    type Item = Result<T, StreamError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Self {
            bytes,
            lines,
            span,
            decode,
        } = self.get_mut();
        let line = ready!(lines.poll_next(bytes, cx));
        let polled = Poll::Ready(line.map(|line| decode_line(&line?, *decode, bytes)));
        span.read_body(&polled);
        polled.map_err(CallError::in_stream)
    }
}

impl<T> FusedStream for JsonlStream<T> {
    fn is_terminated(&self) -> bool {
        self.lines.has_ended
    }
}

impl<T> fmt::Debug for JsonlStream<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonlStream")
            .field("status", &self.status())
            .field("request_id", &self.request_id())
            .finish_non_exhaustive()
    }
}

pub(super) fn decode_line<T>(
    line: &[u8],
    decode: Decode<T>,
    bytes: &ByteStream,
) -> Result<T, CallError> {
    decode(&crate::dispatch::lossy_str(line), &bytes.head)
        .map_err(|error| error.with_subject("a JSON line").into())
}

pub(super) fn too_large(bytes: &ByteStream) -> CallError {
    DecodeError::too_large(Head::of(&bytes.head)).into()
}

/// Removes a leading byte order mark. Returns false if more bytes may follow (`at_end` is false)
/// and the buffer is too short to tell whether it starts with one.
pub(super) fn skip_bom(buffer: &mut BytesMut, at_end: bool) -> bool {
    const BOM: &[u8] = b"\xef\xbb\xbf";
    if !at_end && buffer.len() < BOM.len() && BOM.starts_with(buffer) {
        return false;
    }
    if buffer.starts_with(BOM) {
        buffer.advance(BOM.len());
    }
    true
}

/// Splits off the first `at` bytes. If `at` is 1 MiB or more and the remainder is shorter than
/// `at`, the remainder is copied to a new buffer, so that dropping the returned bytes frees the
/// large allocation.
pub(super) fn split_to(buffer: &mut BytesMut, at: usize) -> BytesMut {
    const LARGE: usize = 1 << 20;
    let taken = buffer.split_to(at);
    if at >= LARGE && buffer.len() < at {
        *buffer = BytesMut::from(&buffer[..]);
    }
    taken
}

/// Splits bytes into lines at LF, CRLF or CR, skipping blank lines.
#[derive(Default)]
pub(super) struct Lines {
    buffer: BytesMut,
    /// How far the buffer has been searched for a line break.
    scanned: usize,
    bom_checked: bool,
    /// Whether the body ended inside a JSON value.
    is_cut: bool,
    /// Whether the stream has returned `None` or an error, and so has ended.
    pub(super) has_ended: bool,
}

impl Lines {
    pub(super) fn poll_next(
        &mut self,
        bytes: &mut ByteStream,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Bytes, CallError>>> {
        loop {
            if let Some(error) = bytes.end_to_end_error(cx) {
                *self = Self {
                    has_ended: true,
                    ..Self::default()
                };
                return Poll::Ready(Some(Err(error)));
            }
            let line = self.next(bytes.is_terminated());
            let length = line.as_ref().map_or(self.buffer.len(), Bytes::len);
            let is_too_large = length > bytes.max_event_bytes;
            if !is_too_large && !self.is_cut && (line.is_some() || bytes.is_terminated()) {
                self.has_ended = line.is_none();
                return Poll::Ready(line.map(Ok));
            }
            let chunk = if is_too_large {
                Some(Err(too_large(bytes)))
            } else if self.is_cut {
                let reason = "the body ended in the middle of a line";
                Some(Err(bytes.body_error(|host| {
                    CallError::from_body(host, reason.into())
                })))
            } else {
                ready!(bytes.poll_chunk(cx))
            };
            match chunk {
                Some(Ok(chunk)) => self.buffer.extend_from_slice(&chunk),
                // Drop the truncated line, which could parse as the wrong value (`12` for `123`).
                Some(Err(error)) => {
                    *self = Self {
                        has_ended: true,
                        ..Self::default()
                    };
                    bytes.close();
                    return Poll::Ready(Some(Err(error)));
                }
                None => {}
            }
        }
    }

    fn next(&mut self, at_end: bool) -> Option<Bytes> {
        self.bom_checked = self.bom_checked || skip_bom(&mut self.buffer, at_end);
        while self.bom_checked && !self.buffer.is_empty() {
            let end = self.buffer[self.scanned..]
                .iter()
                .position(|byte| matches!(byte, b'\n' | b'\r'));
            let line = match end {
                Some(end) => {
                    let mut line = split_to(&mut self.buffer, self.scanned + end + 1);
                    line.truncate(line.len() - 1);
                    line
                }
                None if at_end => {
                    let json = serde_json::from_slice::<IgnoredAny>(&self.buffer);
                    self.is_cut = json.is_err_and(|error| error.is_eof())
                        && !self.buffer.trim_ascii().is_empty();
                    self.buffer.split()
                }
                None => {
                    self.scanned = self.buffer.len();
                    return None;
                }
            };
            self.scanned = 0;
            if !line.trim_ascii().is_empty() {
                return Some(line.freeze());
            }
        }
        None
    }
}
