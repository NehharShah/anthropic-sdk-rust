// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! The chunks of a response body. The other streams read from these.

use std::{
    fmt,
    pin::Pin,
    task::{Context, Poll, ready},
    time::Duration,
};

use bytes::Bytes;
use futures_util::{Stream, StreamExt, stream::FusedStream};
use sync_wrapper::SyncFuture;

use super::MaxEventSize;
use crate::{
    error::{BodyError, CallError, DecodeError, Sent},
    telemetry::CallSpan,
    time::Instant,
    transport::{Body, BoxError, BoxFuture, EndToEndDeadline, SharedAsyncSleep, grace, wakes_late},
};

/// A stream of the chunks of a response body. Dropping it cancels the request.
///
/// ```no_run
/// # async fn run(mut download: anthropic::streaming::ByteStream) -> anthropic::Result<()> {
/// while let Some(chunk) = download.try_next().await? {
///     println!("{} bytes", chunk.len());
/// }
/// # Ok(())
/// # }
/// ```
///
/// To collect the rest of the body, use [`bytes`](Self::bytes) or [`text`](Self::text).
///
/// The stream ends after the first error.
#[must_use = "dropping it cancels the request"]
pub struct ByteStream {
    pub(crate) head: http::response::Parts,
    chunks: BodyChunks,
    pub(super) max_event_bytes: usize,
    /// The call's span. It is moved into an `EventStream` or `JsonlStream` that wraps this stream.
    pub(super) span: CallSpan,
}

impl ByteStream {
    /// Creates a stream from a body.
    ///
    /// Since the stream has no HTTP response, its `status()` always returns 200 and its
    /// `headers()` returns an empty map.
    pub fn from_body(body: impl Into<Body>) -> Self {
        Self::from_response(http::Response::new(BodyChunks::unlimited(body.into())))
    }

    /// Returns the next chunk, or `None` at the end.
    ///
    /// This method is cancel safe: if its future is dropped, no chunk is lost.
    ///
    /// # Errors
    ///
    /// Returns [`BodyError::Connection`] if the connection is lost, and [`BodyError::Timeout`] if no data
    /// arrives within the [read timeout](crate::Call::read_timeout) or the
    /// [end-to-end timeout](crate::Call::end_to_end_timeout) elapses. If the body was created
    /// with [`Body::from_stream`] and that stream yields a [`BodyError`], that error is returned.
    pub async fn try_next(&mut self) -> Result<Option<Bytes>, BodyError> {
        futures_util::TryStreamExt::try_next(self).await
    }

    /// Collects the remaining bytes.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as [`try_next`](Self::try_next).
    pub async fn bytes(mut self) -> Result<Bytes, BodyError> {
        self.rest(usize::MAX).await.map_err(CallError::in_body)
    }

    /// Collects the remaining bytes as a string. Invalid UTF-8 is replaced with `U+FFFD`.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as [`try_next`](Self::try_next).
    pub async fn text(self) -> Result<String, BodyError> {
        self.bytes().await.map(crate::dispatch::lossy_string)
    }

    /// Writes the remaining bytes to the file at `path`, which is created or truncated.
    ///
    /// After a failure, the file contains what was written so far. If the response states no
    /// length and is not chunked, a body that ends early may look complete.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be written or the stream fails. In the first case, the error
    /// message includes the path. In the second case, the `io::Error` wraps the stream's [`BodyError`].
    #[cfg(all(feature = "rt-tokio", not(target_family = "wasm")))]
    #[doc(alias = "write_to_file")]
    pub async fn save_to(mut self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        use tokio::io::AsyncWriteExt;
        let path = path.as_ref();
        let at_path = crate::multipart::at_path(path);
        let mut file = tokio::fs::File::create(path).await.map_err(&at_path)?;
        while let Some(chunk) = self.try_next().await? {
            file.write_all(&chunk).await.map_err(&at_path)?;
            // Tokio writes in the background. If the stream fails next, the file has this chunk.
            file.flush().await.map_err(&at_path)?;
        }
        Ok(())
    }

    /// Converts the stream into a reader that implements Tokio's `AsyncBufRead`.
    ///
    /// If the stream fails, the reader returns an `io::Error` that wraps the [`BodyError`].
    #[cfg(feature = "rt-tokio")]
    #[must_use]
    pub fn into_async_read(self) -> impl tokio::io::AsyncBufRead + Send + Sync + Unpin {
        AsyncReader {
            stream: self,
            chunk: Bytes::new(),
            failed: false,
        }
    }

    /// Returns the value of the `content-type` header, if any.
    #[must_use]
    pub fn content_type(&self) -> Option<&str> {
        self.header(http::header::CONTENT_TYPE)
    }

    /// Returns the value of the `content-length` header, or `None` if it is missing or invalid.
    #[must_use]
    pub fn content_length(&self) -> Option<u64> {
        self.header(http::header::CONTENT_LENGTH)?
            .trim_ascii()
            .parse()
            .ok()
    }

    /// Returns the status of the response. It can be compared with a number: `status() == 200`.
    #[must_use]
    pub fn status(&self) -> http::StatusCode {
        self.head.status
    }

    /// Returns the headers of the response.
    #[must_use]
    pub fn headers(&self) -> &http::HeaderMap {
        &self.head.headers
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

impl ByteStream {
    pub(crate) fn from_response(response: http::Response<BodyChunks>) -> Self {
        let (mut head, chunks) = response.into_parts();
        Self {
            max_event_bytes: MaxEventSize::of(&head.extensions),
            span: head.extensions.remove().unwrap_or_default(),
            head,
            chunks,
        }
    }

    /// Creates a stream from a body that wraps another response's body. Wrapping does not
    /// change what [`BodyError::is_retryable`] returns for errors from that response.
    pub(crate) fn wrapping(body: Body) -> Self {
        let mut bytes = Self::from_body(body);
        bytes.head.extensions.insert(Sent {
            may_retry: true,
            ..Sent::default()
        });
        bytes
    }

    /// Stores one copy of the status and headers, which every
    /// [`Unvalidated`](crate::Unvalidated) item of the stream shares.
    pub(super) fn with_shared_head(mut self) -> Self {
        let head = crate::unvalidated::Head::of(&self.head);
        self.head.extensions.insert(head);
        self
    }

    pub(crate) async fn rest(&mut self, limit: usize) -> Result<Bytes, CallError> {
        let Some(first) = self.next_within(limit, 0).await? else {
            return Ok(Bytes::new());
        };
        let Some(second) = self.next_within(limit, first.len()).await? else {
            return Ok(first);
        };
        let mut buffer = Vec::with_capacity(capacity_for(
            self.content_length(),
            first.len() + second.len(),
        ));
        buffer.extend_from_slice(&first);
        buffer.extend_from_slice(&second);
        while let Some(chunk) = self.next_within(limit, buffer.len()).await? {
            buffer.extend_from_slice(&chunk);
        }
        Ok(buffer.into())
    }

    async fn next_within(&mut self, limit: usize, read: usize) -> Result<Option<Bytes>, CallError> {
        match self.try_next().await? {
            Some(chunk) if chunk.len() > limit - read => {
                let head = crate::unvalidated::Head::of(&self.head);
                Err(DecodeError::response_too_large(limit, head).into())
            }
            next => Ok(next),
        }
    }

    /// Drops the body, which cancels the request.
    pub(super) fn close(&mut self) {
        self.chunks = BodyChunks {
            body: None,
            timeout: None,
            end_to_end: None,
        };
    }

    /// Checks the deadline before a wrapper yields data it already buffered.
    pub(super) fn end_to_end_error(&mut self, cx: &mut Context<'_>) -> Option<CallError> {
        let Poll::Ready(limit) = self.chunks.end_to_end.as_mut()?.poll_expired(cx) else {
            return None;
        };
        let error = self.body_error(|host| CallError::end_to_end_timeout(host, limit));
        self.close();
        self.span.fail(&error);
        Some(error)
    }

    pub(super) fn sent(&self) -> Sent {
        self.head.extensions.get().cloned().unwrap_or_default()
    }

    pub(super) fn body_error(&self, for_host: impl FnOnce(&str) -> CallError) -> CallError {
        let sent = self.sent();
        for_host(sent.host())
            .with_request_id(self.request_id().map(str::to_owned))
            .retryable_if(sent.may_retry)
    }
}

impl Stream for ByteStream {
    type Item = Result<Bytes, BodyError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.poll_chunk(cx).map_err(CallError::in_body)
    }
}

impl ByteStream {
    pub(super) fn poll_chunk(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Bytes, CallError>>> {
        let chunk = ready!(self.chunks.poll_next_unpin(cx));
        let has_request = || self.head.extensions.get::<Sent>().is_some();
        let into_error = |error: ChunkError| match error {
            // An error from a wrapped stream already says whether it is retryable.
            ChunkError::Io(error) if CallError::is_enum(&*error) && !has_request() => {
                CallError::from_body("", error)
            }
            error => self.body_error(|host| error.into_error(host)),
        };
        let polled = Poll::Ready(chunk.map(|chunk| chunk.map_err(into_error)));
        self.span.read_body(&polled);
        polled
    }
}

impl FusedStream for ByteStream {
    fn is_terminated(&self) -> bool {
        self.chunks.body.is_none()
    }
}

impl From<ByteStream> for Body {
    fn from(stream: ByteStream) -> Self {
        Self::from_stream(stream)
    }
}

impl fmt::Debug for ByteStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ByteStream")
            .field("status", &self.status())
            .field("request_id", &self.request_id())
            .field("content_type", &self.content_type())
            .finish_non_exhaustive()
    }
}

/// Returns the capacity to reserve for a body: the larger of the `received` length and the
/// `declared` length, which is trusted only up to 4 MiB.
pub(super) fn capacity_for(declared: Option<u64>, received: usize) -> usize {
    const TRUSTED: usize = 4 * 1024 * 1024;
    declared
        .map_or(0, |length| {
            usize::try_from(length).unwrap_or(TRUSTED).min(TRUSTED)
        })
        .max(received)
}

/// A response body with timeouts. It ends after an error.
pub(crate) struct BodyChunks {
    body: Option<Body>,
    timeout: Option<ReadTimeout>,
    end_to_end: Option<Box<EndToEndDeadline>>,
}

pub(crate) enum ChunkError {
    Io(BoxError),
    ReadTimeout(Duration),
    EndToEndTimeout(Duration),
}

impl ChunkError {
    pub(crate) fn into_error(self, host: &str) -> CallError {
        match self {
            Self::Io(error) => CallError::from_body(host, error),
            Self::ReadTimeout(limit) => CallError::read_timeout(host, limit),
            Self::EndToEndTimeout(limit) => CallError::end_to_end_timeout(host, limit),
        }
    }
}

impl BodyChunks {
    pub(crate) fn unlimited(body: Body) -> Self {
        Self {
            body: Some(body),
            timeout: None,
            end_to_end: None,
        }
    }

    pub(crate) fn new(body: Body, sleep: SharedAsyncSleep, read_timeout: Duration) -> Self {
        let timeout = ReadTimeout {
            sleep,
            limit: read_timeout,
            timer: None,
            waiting_since: None,
            timer_is_current: false,
        };
        Self {
            body: Some(body),
            timeout: Some(timeout),
            end_to_end: None,
        }
    }

    pub(crate) fn set_end_to_end_deadline(&mut self, mut deadline: Option<Box<EndToEndDeadline>>) {
        if let Some(deadline) = &mut deadline {
            deadline.response_arrived();
        }
        self.end_to_end = deadline;
    }

    /// Reads the first MiB, which is all that is kept of an error response. Returns `None` if
    /// reading fails.
    pub(crate) async fn error_body(mut self) -> Option<Bytes> {
        const LIMIT: usize = 1 << 20;

        let mut bytes = Vec::new();
        while bytes.len() < LIMIT
            && let Some(chunk) = self.next().await
        {
            let chunk = chunk.ok()?;
            bytes.extend_from_slice(&chunk[..chunk.len().min(LIMIT - bytes.len())]);
        }
        Some(bytes.into())
    }
}

impl Stream for BodyChunks {
    type Item = Result<Bytes, ChunkError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Self {
            body,
            timeout,
            end_to_end,
        } = &mut *self;
        let last = loop {
            let Some(open) = body else {
                return Poll::Ready(None);
            };
            if let Some(deadline) = end_to_end
                && let Poll::Ready(limit) = deadline.poll_expired(cx)
            {
                break Some(Err(ChunkError::EndToEndTimeout(limit)));
            }
            let frame = http_body::Body::poll_frame(Pin::new(open), cx);
            if let Some(deadline) = end_to_end {
                let expired = if frame.is_pending() {
                    deadline.poll_wait(cx)
                } else {
                    deadline.poll_expired(cx)
                };
                if let Poll::Ready(limit) = expired {
                    break Some(Err(ChunkError::EndToEndTimeout(limit)));
                }
            }
            match frame {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Some(timeout) = timeout {
                        timeout.reset();
                    }
                    // Trailers are ignored.
                    if let Ok(chunk) = frame.into_data() {
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                }
                Poll::Ready(Some(Err(error))) => break Some(Err(ChunkError::Io(error))),
                Poll::Ready(None) => break None,
                Poll::Pending => match timeout {
                    Some(timeout) => {
                        let limit = ready!(timeout.poll(cx));
                        break Some(Err(ChunkError::ReadTimeout(limit)));
                    }
                    None => return Poll::Pending,
                },
            }
        };
        *body = None;
        *timeout = None;
        *end_to_end = None;
        Poll::Ready(last)
    }
}

/// Times out a read if no data arrives within `limit`. Starting a timer for each chunk would cost
/// more than reading the chunk, so one timer runs across chunks. If it fires although data arrived
/// since it started, a new one runs for `limit` minus the time the current read has waited.
struct ReadTimeout {
    sleep: SharedAsyncSleep,
    limit: Duration,
    timer: Option<SyncFuture<BoxFuture<'static, ()>>>,
    waiting_since: Option<Instant>,
    timer_is_current: bool,
}

impl ReadTimeout {
    fn reset(&mut self) {
        self.waiting_since = None;
        self.timer_is_current = false;
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Duration> {
        let since = self.waiting_since;
        self.waiting_since.get_or_insert_with(Instant::now);
        loop {
            let timer = self.timer.get_or_insert_with(|| {
                self.timer_is_current = true;
                let waited = since.map_or(Duration::ZERO, |since| since.elapsed());
                let left = self.limit.saturating_sub(waited);
                let (sleep, limit) = (self.sleep.clone(), self.limit);
                SyncFuture::new(Box::pin(async move {
                    if wakes_late(sleep.clone(), left).await {
                        grace(sleep, limit).await;
                    }
                }))
            });
            ready!(Pin::new(timer).poll(cx));
            self.timer = None;
            if self.timer_is_current {
                return Poll::Ready(self.limit);
            }
        }
    }
}

#[cfg(feature = "rt-tokio")]
struct AsyncReader {
    stream: ByteStream,
    chunk: Bytes,
    failed: bool,
}

#[cfg(feature = "rt-tokio")]
impl tokio::io::AsyncRead for AsyncReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        use tokio::io::AsyncBufRead;
        let chunk = ready!(self.as_mut().poll_fill_buf(cx))?;
        let read = chunk.len().min(buffer.remaining());
        buffer.put_slice(&chunk[..read]);
        self.consume(read);
        Poll::Ready(Ok(()))
    }
}

#[cfg(feature = "rt-tokio")]
impl tokio::io::AsyncBufRead for AsyncReader {
    fn poll_fill_buf(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<&[u8]>> {
        let this = self.get_mut();
        if let Some(error) = this.stream.end_to_end_error(cx) {
            this.chunk = Bytes::new();
            this.failed = true;
            return Poll::Ready(Err(error.in_body().into()));
        }
        while this.chunk.is_empty() {
            match ready!(this.stream.poll_next_unpin(cx)) {
                Some(chunk) => this.chunk = chunk.inspect_err(|_| this.failed = true)?,
                None if this.failed => {
                    return Poll::Ready(Err(std::io::ErrorKind::UnexpectedEof.into()));
                }
                None => break,
            }
        }
        Poll::Ready(Ok(&this.chunk))
    }

    fn consume(mut self: Pin<&mut Self>, amount: usize) {
        let amount = amount.min(self.chunk.len());
        bytes::Buf::advance(&mut self.chunk, amount);
    }
}
