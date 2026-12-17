// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Splits a body into server-sent events, without deserializing them.

use std::{
    borrow::Cow,
    fmt,
    pin::Pin,
    task::{Context, Poll, ready},
};

use bytes::{Bytes, BytesMut};
use futures_util::{Stream, stream::FusedStream};

use super::{
    ByteStream,
    lines::{skip_bom, split_to, too_large},
};
use crate::{
    call::is_api_error,
    error::{CallError, DecodeError, ErrorEvent, StreamError},
    transport::Body,
    unvalidated::Head,
};

/// A server-sent event or comment whose data has not been deserialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerSentEvent {
    event: String,
    data: String,
    bytes: Bytes,
}

impl ServerSentEvent {
    /// Creates an event from its name and data.
    ///
    /// Line breaks are removed from the name. If the name is empty, the `event` line is omitted.
    #[must_use]
    pub fn new(event: &str, data: &str) -> Self {
        let event = event.replace(['\n', '\r'], "");
        let data = data.replace("\r\n", "\n").replace('\r', "\n");
        let mut text = String::with_capacity(event.len() + data.len() + 16);
        if !event.is_empty() {
            text.extend(["event: ", &event, "\n"]);
        }
        for line in data.split('\n') {
            text.extend(["data: ", line, "\n"]);
        }
        text.push('\n');
        Self {
            event,
            data,
            bytes: text.into(),
        }
    }

    /// Returns the event name, or an empty string if the event has no name.
    #[must_use]
    pub fn event(&self) -> &str {
        &self.event
    }

    /// Returns the `data` lines joined by line breaks, or an empty string if there are none.
    #[must_use]
    pub fn data(&self) -> &str {
        &self.data
    }

    /// Returns the event in wire format, including the blank line that ends it.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn parse(bytes: Bytes) -> Self {
        let text = crate::dispatch::lossy_str(&bytes);
        let Fields { event, data } = Fields::parse(&text).unwrap_or_default();
        let (event, data) = (event.to_owned(), data.into_owned());
        Self { event, data, bytes }
    }
}

impl From<ServerSentEvent> for Bytes {
    fn from(event: ServerSentEvent) -> Self {
        event.bytes
    }
}

/// A stream of raw server-sent events. It also yields comments and the events that
/// [`EventStream`](super::EventStream) skips.
///
/// To forward the events of a response unchanged, for example to a browser, get the stream from
/// [`ApiResponse::into_events`](crate::ApiResponse::into_events).
///
/// To rewrite a response in a [middleware](crate::middleware), create the stream with
/// [`from_body`](Self::from_body), and turn the events back into a body with
/// [`Body::from_stream`]. This middleware removes the events named `notice`:
///
/// ```
/// use anthropic::{middleware, streaming::ServerSentEvents, transport::Body};
/// use futures_util::TryStreamExt;
///
/// let without_notices = middleware::from_fn(|request, next| async move {
///     let response = next.run(request).await?;
///     if !middleware::is_event_stream(&response) {
///         return Ok(response);
///     }
///     Ok(response.map(|body| {
///         let events = ServerSentEvents::from_body(body);
///         Body::from_stream(events.try_filter(|event| std::future::ready(event.event() != "notice")))
///     }))
/// });
/// ```
#[doc(alias = "raw_events")]
#[must_use = "streams do nothing unless polled"]
pub struct ServerSentEvents {
    bytes: ByteStream,
    frames: Frames,
}

impl ServerSentEvents {
    /// Creates a stream from a body.
    ///
    /// Since the stream has no HTTP response, its `status()` always returns 200 and its
    /// `headers()` returns an empty map.
    pub fn from_body(body: impl Into<Body>) -> Self {
        Self {
            bytes: ByteStream::wrapping(body.into()),
            frames: Frames::default(),
        }
    }

    /// Sets the maximum size of an event in bytes. `None` disables the limit.
    ///
    /// For a stream from [`ApiResponse::into_events`](crate::ApiResponse::into_events), the default
    /// is the [client's limit](crate::ClientBuilder::max_event_bytes). For a stream created with
    /// [`from_body`](Self::from_body), it is 64 MiB.
    pub fn max_event_bytes(mut self, bytes: impl Into<Option<usize>>) -> Self {
        self.bytes.max_event_bytes = bytes.into().unwrap_or(usize::MAX);
        self
    }

    pub(crate) fn from_stream(bytes: ByteStream) -> Self {
        let frames = Frames::unconfirmed();
        Self { bytes, frames }
    }

    /// Returns the next event, or `None` at the end.
    ///
    /// This method is cancel safe: if its future is dropped, no event is lost.
    ///
    /// # Errors
    ///
    /// Fails if:
    ///
    /// - reading the body fails,
    /// - the body ends in the middle of an event,
    /// - the response is an API error, or has another content type, such as HTML, and is not an
    ///   event stream, or
    /// - an event is larger than [`max_event_bytes`](Self::max_event_bytes).
    ///
    /// The stream ends after the first error.
    pub async fn try_next(&mut self) -> Result<Option<ServerSentEvent>, StreamError> {
        futures_util::TryStreamExt::try_next(self).await
    }

    /// Collects the remaining events into a `Vec` or another collection.
    ///
    /// # Errors
    ///
    /// Returns the first error that [`try_next`](Self::try_next) returns.
    pub async fn try_collect<C: Default + Extend<ServerSentEvent>>(self) -> Result<C, StreamError> {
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
}

impl Stream for ServerSentEvents {
    type Item = Result<ServerSentEvent, StreamError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Self { bytes, frames } = self.get_mut();
        let mut item = ready!(frames.poll_next(bytes, cx).map_ok(ServerSentEvent::parse));
        match &item {
            Some(Ok(event)) if event.event.is_empty() && event.data.is_empty() => {}
            Some(Ok(_)) => frames.confirm(),
            Some(Err(error)) if !error.is_truncated_event() => frames.confirm(),
            _ => item = frames.not_event_stream(bytes).map(Err).or(item),
        }
        Poll::Ready(item).map_err(CallError::in_stream)
    }
}

impl FusedStream for ServerSentEvents {
    fn is_terminated(&self) -> bool {
        self.frames.has_ended
    }
}

impl fmt::Debug for ServerSentEvents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerSentEvents")
            .field("status", &self.status())
            .field("request_id", &self.request_id())
            .finish_non_exhaustive()
    }
}

/// Splits bytes into frames, each ending with a blank line. Lines end at LF, CRLF or CR.
#[derive(Default)]
pub(super) struct Frames {
    pub(super) buffer: BytesMut,
    bom_checked: bool,
    /// The start of the incomplete line.
    line_start: usize,
    /// How far the incomplete line has been searched for a line break.
    scanned: usize,
    /// Whether the stream has returned `None` or an error, and so has ended.
    pub(super) has_ended: bool,
    /// The bytes received, until they look like an event stream. If the body ends before that,
    /// they may be an API error or a proxy's login page.
    unconfirmed: Option<Vec<u8>>,
}

impl Frames {
    /// For a body that may turn out not to be an event stream (see `not_event_stream`).
    pub(super) fn unconfirmed() -> Self {
        Self {
            unconfirmed: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// Treats the body as an event stream from now on.
    pub(super) fn confirm(&mut self) {
        self.unconfirmed = None;
    }

    pub(super) fn is_confirmed(&self) -> bool {
        self.unconfirmed.is_none()
    }

    /// The error for a body that has ended without an event and is not an event stream.
    pub(super) fn not_event_stream(&mut self, bytes: &ByteStream) -> Option<CallError> {
        let body = String::from_utf8_lossy(&self.unconfirmed.take()?).into_owned();
        let json = body.trim_start_matches('\u{feff}');
        if is_api_error(json) {
            let error = ErrorEvent::new(&bytes.sent(), bytes.headers().clone(), json.to_owned());
            return Some(CallError::event(error));
        }
        let media_type = bytes.content_type()?.split(';').next()?.trim();
        (!media_type.eq_ignore_ascii_case("text/event-stream"))
            .then(|| DecodeError::not_event_stream(body, Head::of(&bytes.head)).into())
    }

    pub(super) fn poll_next(
        &mut self,
        bytes: &mut ByteStream,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Bytes, CallError>>> {
        let last = loop {
            if let Some(error) = bytes.end_to_end_error(cx) {
                break Some(error);
            }
            match self.next(bytes.is_terminated()) {
                Some(frame) if size(&frame) > bytes.max_event_bytes => {
                    break Some(too_large(bytes));
                }
                Some(frame) => return Poll::Ready(Some(Ok(frame))),
                None => {}
            }
            if bytes.is_terminated() {
                let error = || bytes.body_error(CallError::truncated_event);
                break self.is_truncated().then(error);
            }
            if size(&self.buffer) > bytes.max_event_bytes {
                break Some(too_large(bytes));
            }
            match ready!(bytes.poll_chunk(cx)) {
                Some(Ok(chunk)) => {
                    if let Some(body) = &mut self.unconfirmed
                        && body.len() < bytes.max_event_bytes
                    {
                        body.extend_from_slice(&chunk);
                    }
                    self.unconfirmed.take_if(|body| starts_with_field(body));
                    self.push(&chunk);
                }
                Some(Err(error)) => break Some(error),
                None => {}
            }
        };
        self.close(bytes);
        Poll::Ready(last.map(Err))
    }

    pub(super) fn close(&mut self, bytes: &mut ByteStream) {
        *self = Self {
            has_ended: true,
            unconfirmed: self.unconfirmed.take(),
            ..Self::default()
        };
        bytes.close();
    }

    pub(super) fn push(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
    }

    /// Returns the next frame. A CR at the end of the buffer may start a CRLF, so it is held back
    /// until more bytes arrive or the body ends.
    pub(super) fn next(&mut self, at_end: bool) -> Option<Bytes> {
        self.bom_checked = self.bom_checked || skip_bom(&mut self.buffer, at_end);
        if !self.bom_checked {
            return None;
        }
        loop {
            let unscanned = &self.buffer[self.scanned..];
            let Some(end) = unscanned
                .iter()
                .position(|byte| matches!(byte, b'\n' | b'\r'))
            else {
                self.scanned = self.buffer.len();
                return None;
            };
            let line_break = match unscanned[end..] {
                [b'\r', b'\n', ..] => 2,
                [b'\r'] if !at_end => {
                    self.scanned += end;
                    return None;
                }
                _ => 1,
            };
            let line_end = self.scanned + end;
            let next_line = line_end + line_break;
            if line_end == self.line_start {
                self.line_start = 0;
                self.scanned = 0;
                return Some(split_to(&mut self.buffer, next_line).freeze());
            }
            self.line_start = next_line;
            self.scanned = next_line;
        }
    }

    /// Whether the buffer contains part of an event. Complete comment and `id` lines do not count.
    pub(super) fn is_truncated(&self) -> bool {
        self.line_start < self.buffer.len()
            || Fields::parse(&String::from_utf8_lossy(&self.buffer)).is_some()
    }
}

/// Whether `body` begins as an event stream does.
fn starts_with_field(body: &[u8]) -> bool {
    // Only the start is read, so that a long run of blank lines is not read again for each chunk.
    let start = &body[..body.len().min(1024)];
    let start = start.strip_prefix(b"\xef\xbb\xbf").unwrap_or(start);
    let fields = ["event:", "data:", "id:", "retry:", ":"];
    fields
        .iter()
        .any(|field| start.trim_ascii_start().starts_with(field.as_bytes()))
}

/// Returns the size of a frame, or of the part received so far, without trailing line breaks.
pub(super) fn size(frame: &[u8]) -> usize {
    let last = frame
        .iter()
        .rposition(|byte| !matches!(byte, b'\n' | b'\r'));
    last.map_or(0, |last| last + 1)
}

#[derive(Default)]
pub(super) struct Fields<'a> {
    pub(super) event: &'a str,
    pub(super) data: Cow<'a, str>,
}

impl<'a> Fields<'a> {
    /// Parses a frame. Unlike browsers, this treats a frame with a name and no data as an event,
    /// so that an error event is never lost.
    pub(super) fn parse(frame: &'a str) -> Option<Self> {
        let mut event = None;
        let mut data = None::<Cow<'a, str>>;
        for line in frame.split(['\n', '\r']) {
            let (name, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match (name, &mut data) {
                ("event", _) => event = Some(value),
                ("data", None) => data = Some(value.into()),
                ("data", Some(data)) => data.to_mut().extend(["\n", value]),
                _ => {}
            }
        }
        (event.is_some() || data.is_some()).then(|| Self {
            event: event.unwrap_or_default(),
            data: data.unwrap_or_default(),
        })
    }
}
