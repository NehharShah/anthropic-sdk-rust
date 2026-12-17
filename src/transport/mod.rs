// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! The HTTP client and the timer that a [`Client`](crate::Client) uses.
//!
//! The SDK sends every API request, including retries, through an [`HttpClient`], also called the
//! transport. For timeouts and retry delays, the SDK uses a timer: any type that implements
//! [`AsyncSleep`]. The SDK itself builds URLs and headers, adds credentials, retries, enforces
//! timeouts, follows redirects and parses responses, so all of this works the same with any
//! transport.
//!
//! The Cargo features provide these implementations:
//!
//! | Feature | HTTP client | Timer |
//! |---|---|---|
//! | `reqwest` (enabled by the default features) | [`ReqwestClient`] | [`TokioSleep`] |
//! | `rt-tokio` (enabled by `reqwest`, among others) | none; set one with [`ClientBuilder::http_client`] | [`TokioSleep`] |
//! | `reqwest` on the WebAssembly target `wasm32-unknown-unknown` | `FetchClient`, which uses the JavaScript `fetch` API | `JsSleep` |
//! | `test-util` | [`mock::MockHttpClient`] | [`mock::InstantSleep`] |
//!
//! # Custom transports
//!
//! To use another HTTP library, implement [`HttpClient`], or wrap a closure with [`client_fn`].
//! The transport below wraps another transport and logs every request, including retries and
//! redirects:
//!
//! ```
//! use anthropic::transport::{AttemptOptions, Body, HttpClient, TransportError, http};
//!
//! struct Logged<C>(C);
//!
//! impl<C: HttpClient> HttpClient for Logged<C> {
//!     async fn send(
//!         &self,
//!         request: http::Request<Body>,
//!         options: AttemptOptions,
//!     ) -> Result<http::Response<Body>, TransportError> {
//!         eprintln!("{} {} after {} retries", request.method(), request.uri().path(), options.retries_taken);
//!         self.0.send(request, options).await
//!     }
//! }
//! ```
//!
//! Pass the transport to [`ClientBuilder::http_client`]. To replace the timer, pass one to
//! [`ClientBuilder::async_sleep`]. With no features enabled, the crate depends on neither
//! reqwest nor tokio, and you must set both a transport and a timer.
//!
//! # What a transport must do
//!
//! 1. Send one request for each call to `send`, without retrying or following redirects.
//! 2. Send the headers unchanged. Values that may contain a secret are marked
//!    [sensitive](http::HeaderValue::is_sensitive) and must not be logged.
//! 3. Return once the response headers have arrived, and stream the body.
//! 4. Abort the request when either the future returned by `send` or the response body is dropped.
//!    Timeouts and cancellation rely on this. If your HTTP library cannot abort a request on drop,
//!    apply the timeouts from [`AttemptOptions`] in that library, so that the request still stops.
//! 5. Verify the server's certificate.
//! 6. Return a response with an error status, such as 500, as `Ok`. Use a [`TransportError`] only
//!    if no response arrives, or if reading the response body fails.
//! 7. If the transport decompresses a response body, remove the `content-encoding` and
//!    `content-length` headers from the response.
//!
//! # Redirects
//!
//! The SDK follows up to [`ClientBuilder::max_redirects`] redirects. When a redirect changes the
//! scheme, host or port of the URL, the SDK removes these headers from the redirected request, and
//! from any further redirects in the same chain:
//!
//! - `host`, `cookie` and `cookie2`,
//! - the trace headers `traceparent`, `tracestate` and `baggage`,
//! - with the `opentelemetry-0_33` feature, any other headers that the global OpenTelemetry
//!   propagator sets,
//! - the credential headers:
//!   `authorization`, `api-key`, `x-api-key`, `x-amz-security-token`, `proxy-authorization`.
//!
//! Other headers are sent to the new location, even if they contain a secret. So is the request
//! body, unless the redirect turns the request into a GET. A 303 does that, and so does a 301 or
//! 302 in response to a POST. If the body must be sent again but is a stream that can be sent only
//! once, the redirect is not followed and the call fails with [`CallError::Api`](crate::CallError::Api).
//!
//! A redirect from `https` to `http` fails the call. A redirect to a URL longer than 16 KiB is
//! not followed, and the call fails with [`CallError::Api`](crate::CallError::Api).
//!
//! [`ClientBuilder::http_client`]: crate::ClientBuilder::http_client
//! [`ClientBuilder::async_sleep`]: crate::ClientBuilder::async_sleep
//! [`ClientBuilder::max_redirects`]: crate::ClientBuilder::max_redirects

use std::pin::Pin;

#[doc(no_inline)]
pub use bytes::Bytes;
pub use http;
pub use http_body;
#[cfg(all(feature = "reqwest-0_13", not(target_family = "wasm")))]
#[doc(no_inline)]
pub use reqwest;

mod body;
mod deadline;
pub(crate) mod defaults;
mod error;
#[cfg(all(feature = "reqwest", target_family = "wasm", target_os = "unknown"))]
mod fetch;
mod http_client;
#[cfg(feature = "test-util")]
pub mod mock;
#[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
pub(crate) mod reqwest_client;
mod sleep;
#[cfg(test)]
mod tests;
#[cfg(all(feature = "rt-tokio", not(target_family = "wasm")))]
mod tokio_sleep;

pub use body::Body;
pub(crate) use deadline::{
    Deadline, DeadlinePassed, EndToEndDeadline, body_within, grace, wakes_late, with_deadline,
};
pub use error::{TransportError, TransportErrorKind};
#[cfg(all(feature = "reqwest", target_family = "wasm", target_os = "unknown"))]
pub use fetch::{FetchClient, JsSleep};
pub use http_client::{AttemptOptions, ClientFn, HttpClient, SharedHttpClient, client_fn};
#[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
pub use reqwest_client::ReqwestClient;
pub use sleep::{AsyncSleep, SharedAsyncSleep, SleepFn, sleep_fn};
#[cfg(all(feature = "rt-tokio", not(target_family = "wasm")))]
pub use tokio_sleep::TokioSleep;

/// A boxed error of any type that can be shared between threads.
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
