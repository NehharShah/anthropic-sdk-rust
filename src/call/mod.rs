// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Requests: every endpoint method returns a [`Call`], which is sent when you await it.
//!
//! ```no_run
//! # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
//! let reply = client.messages().create(params).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Set the endpoint's parameters on the params struct that the method accepts. Set options such as
//! timeouts and headers on the call, before the `.await`. To reuse options for many calls, store
//! them in a [`RequestOptions`].
//!
//! To read the status and headers of the response, end the call with
//! [`with_response()`](Call::with_response) or [`raw()`](Call::raw), after the options.
//!
//! # Tasks and combinators
//!
//! A call is `Send + 'static`: it borrows nothing, so it can be stored, returned or moved to
//! another task. Nothing is sent until the call is awaited. If the call is dropped before it
//! completes, for example because another branch of a `select!` finishes first, the request is
//! cancelled.
//!
//! A call implements [`IntoFuture`], so you can pass it directly to tokio's `join!`, `select!` and
//! `timeout`. Functions such as `tokio::spawn`, `join_all` and `buffered` require a [`Future`]
//! instead. For these, convert the call with [`send()`](Call::send):
//!
//! ```no_run
//! # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams, many: Vec<anthropic::types::messages::MessageCreateParams>) -> Result<(), Box<dyn std::error::Error>> {
//! use futures_util::{StreamExt, TryStreamExt, stream};
//!
//! let task = tokio::spawn(client.messages().create(params).send());
//! let reply = task.await??;
//!
//! let four_at_a_time: Vec<_> = stream::iter(many)
//!     .map(|params| client.messages().create(params).send())
//!     .buffered(4)
//!     .try_collect()
//!     .await?;
//! # Ok(())
//! # }
//! ```
//!
//! # Custom requests
//!
//! To call a path for which the SDK has no method, send a custom request with [`Client::get`],
//! [`Client::post`] or a similar method. These methods also return a [`Call`]. You name the
//! response type, as in `client.get::<serde_json::Value>(path)`, and that type decides how the
//! response is decoded. [`FromResponse`] lists the supported types.

use std::{fmt, time::Duration};

use serde_json::Value;
use sync_wrapper::SyncFuture;

use crate::{
    Unvalidated,
    client::Client,
    dispatch::{RequestBody, RequestParts, StreamKind},
    error::{CallError, RequestError},
    middleware::Middleware,
    multipart::Upload,
    streaming::{EventStream, JsonlStream, MaxEventSize},
    transport::Body,
    types,
};

mod from_response;
mod future;
mod internal;
mod options;
mod reader;
mod reply;
mod response;
#[cfg(all(test, feature = "test-util"))]
mod tests;

pub use from_response::FromResponse;
pub(crate) use from_response::sealed;
pub use future::CallFuture;
pub(crate) use options::Limit;
pub use options::RequestOptions;
pub(crate) use reader::Reader;
pub(crate) use reply::{
    Decode, LenientResponse, RawReply, ReplyBody, ResponseIds, decode_custom, decode_reply,
    decode_unvalidated, is_api_error, is_lenient,
};
pub use response::ApiResponse;

/// A request that is sent when it is awaited. Set options on it before the `.await`.
///
/// ```no_run
/// # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
/// use std::time::Duration;
///
/// let reply = client.messages().create(params)
///     .timeout(Duration::from_secs(20))
///     .await?;
/// # Ok(())
/// # }
/// ```
///
/// Options set on the call override the client's options.
///
/// Awaiting a call returns `Result<T, `[`CallError`]`>`. If the request is invalid, for example because
/// of an empty path parameter or a malformed header, the error is returned when you await the call.
///
/// The [module documentation](self) shows how to spawn or combine calls.
#[must_use = "a call sends nothing until it is awaited: add `.await`, or `.send()` for a future"]
pub struct Call<T> {
    client: Client,
    request: RequestParts,
    reader: Reader<T>,
}

impl<T> Call<T> {
    /// Sets the timeout of each attempt, overriding the client's
    /// [`timeout`](crate::ClientBuilder::timeout). `None` disables it.
    ///
    /// If the call returns a stream (an [`EventStream`], a [`JsonlStream`] or the
    /// [`ByteStream`](crate::streaming::ByteStream) of a download) or uses [`raw`](Self::raw), the
    /// timeout does not cover the body of a successful response. The
    /// [read timeout](Self::read_timeout) applies to that body instead. If neither the call nor the
    /// client sets a read timeout, the read timeout equals this timeout.
    ///
    /// The timeout keeps running while nothing polls the call, for example in `buffered` while
    /// your code handles an earlier result. If the response headers have arrived by then, the call
    /// gets up to two more seconds to read the body. To keep a call running, spawn it as a task.
    pub fn timeout(self, timeout: impl Into<Option<Duration>>) -> Self {
        self.map_options(|options| options.timeout(timeout))
    }

    /// Sets the timeout of the whole call, including retries and the delays between them,
    /// overriding the client's [`total_timeout`](crate::ClientBuilder::total_timeout). `None`
    /// disables it.
    ///
    /// - If the timeout elapses during an attempt, the call fails with [`CallError::Timeout`]. If it
    ///   elapses while the body of an error response is being read, the call fails with
    ///   [`CallError::Api`] instead.
    /// - If the timeout would elapse during the delay before a retry, the call does not wait. It
    ///   fails immediately with the last attempt's error.
    /// - If the call returns a stream or uses [`raw`](Self::raw), the timeout stops applying once
    ///   the headers of a successful response arrive.
    /// - Unlike the other timeouts, it gives no extra time to a call that was not polled.
    pub fn total_timeout(self, timeout: impl Into<Option<Duration>>) -> Self {
        self.map_options(|options| options.total_timeout(timeout))
    }

    /// Sets a time limit that includes all attempts, retry delays and reading the response body,
    /// even if the call returns a stream or uses [`raw`](Self::raw).
    /// Overrides [`ClientBuilder::end_to_end_timeout`](crate::ClientBuilder::end_to_end_timeout).
    /// `None` or [`Duration::MAX`] disables the limit.
    ///
    /// Unlike [`total_timeout`](Self::total_timeout), this limit remains in effect after the
    /// response headers arrive. It is not reset by new data, and time spent without polling the
    /// response counts towards the limit. A stream that is not polled cannot report the timeout
    /// or drop its body until it is polled again. Synchronous work inside a poll cannot be
    /// interrupted by the timeout.
    ///
    /// The other timeouts still apply. If this limit expires while reading a successful response
    /// body, the stream ends with a timeout error containing the request ID, if present. The
    /// request is not retried. For an accumulated message, use
    /// [`message_so_far`](crate::streaming::MessageStream::message_so_far) to recover its content.
    /// A finite limit no longer than [`Client::DEFAULT_TIMEOUT`](crate::Client::DEFAULT_TIMEOUT)
    /// also allows a long message request without streaming, like `total_timeout`.
    pub fn end_to_end_timeout(self, timeout: impl Into<Option<Duration>>) -> Self {
        self.map_options(|options| options.end_to_end_timeout(timeout))
    }

    /// Sets the longest time to wait for the next chunk of a streamed response body, overriding
    /// the client's [`read_timeout`](crate::ClientBuilder::read_timeout). `None` disables it.
    ///
    /// It applies to calls that return a stream or use [`raw`](Self::raw). If nothing polls the
    /// stream when the time is up, it gets up to two more seconds to read data that has arrived.
    pub fn read_timeout(self, timeout: impl Into<Option<Duration>>) -> Self {
        self.map_options(|options| options.read_timeout(timeout))
    }

    /// Sets the maximum number of retries, overriding the client's
    /// [`max_retries`](crate::ClientBuilder::max_retries).
    pub fn max_retries(self, max_retries: u32) -> Self {
        self.map_options(|options| options.max_retries(max_retries))
    }

    /// Sets the maximum number of redirects, overriding the client's
    /// [`max_redirects`](crate::ClientBuilder::max_redirects).
    ///
    /// With 0, a redirect is not followed, and the call fails with a [`CallError::Api`] that contains
    /// the redirect's status and `location` header.
    #[doc(alias = "follow_redirects")]
    pub fn max_redirects(self, max_redirects: u32) -> Self {
        self.map_options(|options| options.max_redirects(max_redirects))
    }

    /// Sets whether the response is deserialized leniently.
    ///
    /// With `true`, a response field that is missing or has the wrong type gets an empty value
    /// (such as zero, `""`, `false`, `None`, an empty list, or the catch-all variant of an enum)
    /// instead of failing the call. This does not apply to custom requests such as [`Client::get`].
    #[allow(dead_code, reason = "not every API has a caller")]
    pub(crate) fn lenient_responses(self, lenient: bool) -> Self {
        self.map_options(|options| options.lenient_responses(lenient))
    }

    /// Sets a header. The name and value can be strings or [`http`] types.
    ///
    /// It replaces any header of the same name that was set by the SDK, the client, a field of the
    /// params or an earlier call to `header`. The `content-type` of a multipart body cannot be
    /// replaced, and `content-length` is ignored unless the body is a stream.
    ///
    /// For `anthropic-beta`, whose value is a comma-separated list, the new entries are added to the
    /// existing ones instead, without duplicates. To clear the list, use
    /// [`remove_header`](Self::remove_header).
    ///
    /// A credential header (`authorization`, `api-key` or `x-api-key`) authenticates this call,
    /// even on a client without a credential. If the client has a key that it sends in the same
    /// header, your value replaces that key. If the client sends its key in a different header, the
    /// request contains both headers.
    ///
    /// A client that fetches access tokens with [`credentials`](crate::ClientBuilder::credentials)
    /// adds no token to a call that sets
    /// `authorization`, `api-key` or `x-api-key`.
    pub fn header<K, V>(self, name: K, value: V) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
        http::HeaderValue: TryFrom<V, Error: Into<http::Error>>,
    {
        self.map_options(|options| options.header(name, value))
    }

    /// Sets several headers, as if by calling [`header`](Self::header) once for each name. If
    /// `headers` contains several values for a name, the later ones are added as with
    /// [`append_header`](Self::append_header).
    pub fn headers(self, headers: http::HeaderMap) -> Self {
        self.map_options(|options| options.headers(headers))
    }

    /// Adds a header without replacing headers of the same name.
    ///
    /// If the header is already set, it is sent once for each value. The exceptions are `cookie`
    /// and `user-agent`, whose values are joined into one header.
    /// For `anthropic-beta`, the entries are merged as in [`header`](Self::header).
    pub fn append_header<K, V>(self, name: K, value: V) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
        http::HeaderValue: TryFrom<V, Error: Into<http::Error>>,
    {
        self.map_options(|options| options.append_header(name, value))
    }

    /// Removes a header, whether it comes from the SDK, the client or the params.
    ///
    /// The `content-type` of a multipart body cannot be removed, because it contains the boundary
    /// that separates the parts.
    ///
    /// If you remove the header that carries the client's credential, the request is sent without
    /// authentication.
    pub fn remove_header<K>(self, name: K) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
    {
        self.map_options(|options| options.remove_header(name))
    }

    /// Adds a query parameter, replacing any of the same name from the client, the params or the
    /// query string of the path.
    ///
    /// It does not replace parameters added by earlier calls to `query`, so you can send several
    /// values for one name by calling `query` once for each value. The name and value are
    /// percent-encoded.
    ///
    /// The value is sent as its `Display` text. A `serde_json::Value` that holds a string keeps
    /// its quotes, so pass the `&str` that its `as_str()` returns instead.
    pub fn query(self, name: impl Into<String>, value: impl ToString) -> Self {
        self.map_options(|options| options.query(name, value))
    }

    /// Removes a query parameter, whether it comes from the client, the params or the query string
    /// of the path.
    pub fn remove_query(self, name: &str) -> Self {
        self.map_options(|options| options.remove_query(name))
    }

    /// Adds a [middleware](crate::middleware) for this call only.
    ///
    /// It runs inside the client's [`middleware`](crate::ClientBuilder::middleware): it sees the
    /// request after the client's middleware, and the response before the client's middleware.
    pub fn middleware(self, middleware: impl Middleware) -> Self {
        self.map_options(|options| options.middleware(middleware))
    }

    /// Adds a value to the request's [`extensions`](http::Request::extensions), where middleware
    /// and the HTTP client can read it. The value is not sent. A second value of the same type
    /// replaces the first.
    pub fn extension<V: Clone + Send + Sync + 'static>(self, value: V) -> Self {
        self.map_options(|options| options.extension(value))
    }

    /// Sets an id of your choice that groups related calls, such as the turns of one chat.
    ///
    /// The id appears in logs and as the `gen_ai.conversation.id` attribute of the call's
    /// OpenTelemetry span. It is not sent to the API.
    pub fn conversation_id(self, id: impl Into<String>) -> Self {
        self.map_options(|options| options.conversation_id(id))
    }

    /// Applies a [`RequestOptions`], passed by value or by reference. Its options override those
    /// that were set earlier, except that its middleware and the headers from `append_header` are
    /// added to the earlier ones.
    /// Entries of `anthropic-beta` are merged as in [`header`](Self::header).
    ///
    /// ```no_run
    /// # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
    /// use anthropic::RequestOptions;
    ///
    /// let patient = RequestOptions::new().max_retries(10).header("x-team", "batch");
    /// let reply = client.messages().create(params).options(&patient).await?;
    /// # Ok(())
    /// # }
    /// ```
    #[doc(alias = "with_options")]
    pub fn options(self, options: impl Into<RequestOptions>) -> Self {
        self.map_options(|earlier| earlier.then(options.into()))
    }

    /// Sets a JSON body, for custom requests such as [`Client::post`].
    ///
    /// On a call from an endpoint method, it replaces the body built from the params. A streaming
    /// method still adds the field that requests a stream, such as `"stream": true`. To add a field
    /// to the body instead of replacing the body, use the `extra_field` method of the params.
    #[doc(alias = "json")]
    pub fn json_body<B: serde::Serialize + ?Sized>(self, body: &B) -> Self {
        let body = serde_json::to_vec(body).map_err(RequestError::invalid_body);
        self.with_body(body.map(RequestBody::json))
    }

    /// Sets a raw body and its content type. The body can be a string, bytes or a
    /// [stream](crate::transport::Body::from_stream).
    ///
    /// A call whose body is a stream is never retried. On a call from an endpoint method, this body
    /// replaces the one built from the params, as with [`json_body`](Self::json_body).
    pub fn body(self, content_type: impl AsRef<str>, body: impl Into<Body>) -> Self {
        let content_type = http::HeaderValue::from_str(content_type.as_ref())
            .map_err(|_| RequestError::invalid_header_value("content-type"));
        self.with_body(
            content_type.map(|content_type| match body.into().try_into_bytes() {
                Ok(bytes) => RequestBody::Bytes {
                    bytes,
                    content_type,
                },
                Err(body) => RequestBody::stream(body, content_type),
            }),
        )
    }

    /// Sets a `multipart/form-data` body: the text parts in `fields`, followed by the `files`.
    ///
    /// `fields` must serialize to a map or struct. Pass `&()` if there are no fields. Each item of
    /// `files` is a part name and the file to send under that name. On a call from an endpoint
    /// method, this body replaces the one built from the params.
    ///
    /// ```no_run
    /// # async fn run(client: anthropic::Client, upload: anthropic::Upload) -> anthropic::Result<()> {
    /// use serde_json::{Value, json};
    ///
    /// let widget: Value = client
    ///     .post("/v1/widgets")
    ///     .multipart_body(&json!({ "name": "a" }), [("picture", upload)])
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn multipart_body<'a, B: serde::Serialize + ?Sized>(
        self,
        fields: &B,
        files: impl IntoIterator<Item = (&'a str, Upload)>,
    ) -> Self {
        let fields = serde_json::to_value(fields)
            .and_then(|fields| match fields {
                Value::Object(_) | Value::Null => Ok(fields),
                _ => Err(serde::ser::Error::custom(
                    "the form fields must serialize to a map or struct",
                )),
            })
            .map_err(RequestError::invalid_body);
        self.with_body(fields.map(|fields| {
            let mut form = crate::multipart::Form::new();
            form.fields(&fields);
            for (name, file) in files {
                form.file(name, file);
            }
            RequestBody::Multipart(form)
        }))
    }

    /// Sends the request and returns the response as soon as its headers arrive, without reading the
    /// body.
    ///
    /// ```no_run
    /// # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
    /// let response = client.messages().create(params).raw().await?;
    /// println!("{} {:?}", response.status(), response.header("date"));
    /// let reply = response.parse().await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// To get the parsed result together with the headers, use
    /// [`with_response`](Self::with_response).
    ///
    /// # Errors
    ///
    /// Fails in the same cases as the call, except that errors in the body come from the
    /// [`ApiResponse`].
    #[doc(alias("as_response", "with_raw_response"))]
    pub async fn raw(mut self) -> Result<ApiResponse<T>, CallError> {
        let buffers = self.request.streaming.is_none();
        self.request.streaming.get_or_insert(StreamKind::Response);
        let (reply, reader) = self.exchange().await?;
        Ok(ApiResponse::new(reply, buffers, reader))
    }

    /// Sends the request and returns the parsed result in an [`http::Response`], with the status and
    /// headers.
    ///
    /// ```no_run
    /// # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
    /// let response = client.messages().create(params).with_response().await?;
    /// println!("{:?}", response.headers().get("date"));
    /// let reply = response.into_body();
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// If the result is not a stream, the whole body is read as part of the call, so the request
    /// can be retried if reading the body fails. With [`raw`](Self::raw), the body is read after
    /// the call returns, so such a failure is not retried.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as the call.
    pub async fn with_response(self) -> Result<http::Response<T>, CallError> {
        let (reply, reader) = self.exchange().await?;
        let mut response = http::Response::new(());
        *response.status_mut() = reply.head.status;
        *response.version_mut() = reply.head.version;
        response.headers_mut().clone_from(&reply.head.headers);
        response.extensions_mut().clone_from(&reply.head.extensions);
        response.extensions_mut().remove::<LenientResponse>();
        response.extensions_mut().remove::<MaxEventSize>();
        let value = reader.finish(reply)?;
        Ok(response.map(|()| value))
    }

    /// Converts the call into a [`Future`], for `tokio::spawn`, `join_all` and other APIs that
    /// require one. Nothing is sent until the future is awaited or polled.
    #[doc(alias = "into_future")]
    pub fn send(self) -> CallFuture<T> {
        CallFuture {
            exchange: SyncFuture::new(Box::pin(self.client.exchange(self.request))),
            reader: Some(self.reader),
        }
    }

    /// Does nothing. Remove it once no hand-written code calls it.
    #[allow(dead_code, reason = "only hand-written code calls it")]
    pub(crate) fn untyped_error(self) -> Self {
        self
    }

    fn map_options(mut self, change: impl FnOnce(RequestOptions) -> RequestOptions) -> Self {
        self.request.options = change(std::mem::take(&mut self.request.options));
        self
    }

    fn with_body(mut self, body: Result<RequestBody, RequestError>) -> Self {
        match body {
            Ok(body) => {
                let is_json = body.is_json();
                self.request.body = Some(body);
                self.request.batch_size = None;
                if is_json && let Some(field) = self.request.stream_field {
                    self.request = self.request.enable_stream_field(field);
                }
            }
            Err(error) => {
                self.request.error.get_or_insert(error.into());
            }
        }
        self
    }
}

impl<T: types::Reply> Call<T> {
    /// Returns the response as an [`Unvalidated`], which validates each field only when you access
    /// it, not when the response arrives.
    pub fn unvalidated(self) -> Call<Unvalidated<T>> {
        self.with_reader(RawReply::unvalidated)
    }
}

impl<T: types::Reply> Call<Option<T>> {
    /// Returns the response as an [`Unvalidated`], or `None` if the body is empty or `null`.
    pub fn unvalidated(self) -> Call<Option<Unvalidated<T>>> {
        self.with_reader(RawReply::optional_unvalidated)
    }
}

impl<T: types::Reply> Call<EventStream<T>> {
    /// Makes the stream yield each event as an [`Unvalidated`].
    pub fn unvalidated(self) -> Call<EventStream<Unvalidated<T>>> {
        self.with_reader(|reply| Ok(EventStream::<T>::of_wire(reply.into_chunks()).unvalidated()))
    }
}

impl<T: types::Reply> Call<JsonlStream<T>> {
    /// Makes the stream yield each line as an [`Unvalidated`].
    pub fn unvalidated(self) -> Call<JsonlStream<Unvalidated<T>>> {
        self.with_reader(|reply| Ok(JsonlStream::<T>::of_wire(reply.into_chunks()).unvalidated()))
    }
}

impl<T> IntoFuture for Call<T> {
    type Output = Result<T, CallError>;
    type IntoFuture = CallFuture<T>;

    fn into_future(self) -> CallFuture<T> {
        self.send()
    }
}

/// The values of headers and query parameters are redacted.
impl<T> fmt::Debug for Call<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Call");
        if let Some(error) = &self.request.error {
            debug.field("error", error);
        } else {
            let path = crate::dispatch::redacted_target(&self.request.path);
            debug.field("method", &self.request.method);
            debug.field("path", &path);
        }
        debug
            .field("options", &self.request.options)
            .finish_non_exhaustive()
    }
}

/// Percent-encodes `value` as one path segment of a custom request such as [`Client::get`], so that
/// a `/`, `?` or `#` in `value` cannot address another endpoint.
///
/// ```
/// # fn main() -> anthropic::Result<()> {
/// let path = format!("/v1/widgets/{}", anthropic::call::encode_path_segment("a/b")?);
/// assert_eq!(path, "/v1/widgets/a%2Fb");
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`RequestError::InvalidPathParam`]
/// if `value` is empty, `.` or `..`. Values such as `..;x` and `;x` are also rejected, because some
/// servers truncate a segment at the first `;`.
pub fn encode_path_segment(value: &str) -> Result<String, RequestError> {
    crate::dispatch::path_segment("value", value)
}

/// These must not compile: a call passed where a `Future` is required, a custom request without a
/// response type, a body read twice, and a call that is never awaited.
///
/// ```compile_fail,E0277
/// fn run(call: anthropic::Call<()>) { tokio::spawn(call); }
/// ```
/// ```compile_fail,E0277
/// async fn run(client: anthropic::Client) -> anthropic::Result<()> { client.delete("/x").await?; Ok(()) }
/// ```
/// ```compile_fail,E0382
/// async fn run(response: anthropic::ApiResponse<()>) { response.text().await; response.text().await; }
/// ```
/// ```compile_fail
/// #![deny(unused_must_use)]
/// fn run(call: anthropic::Call<()>) { call.max_retries(0); }
/// ```
#[cfg(doctest)]
struct MustNotCompile;
