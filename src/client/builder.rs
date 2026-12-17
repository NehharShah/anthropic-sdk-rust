// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

#[cfg(doc)]
use super::Client;
use super::{Builder, Platform};
#[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
use crate::transport::defaults::Proxy;
use crate::{
    call::RequestOptions,
    dispatch::{header_name, header_strings},
    middleware::{Middleware, SharedMiddleware},
    transport::{AsyncSleep, HttpClient, SharedAsyncSleep, SharedHttpClient},
};

impl<P: Platform> Builder<P> {
    /// Sets a header that is sent with every request.
    ///
    /// It replaces a header of the same name that the SDK sends or that is already a default
    /// header. A header set in the params of an API method or with
    /// [`Call::header`](crate::Call::header) overrides it.
    ///
    /// The exception is `anthropic-beta`, whose value is a comma-separated list: the
    /// entries from all sources (the SDK, the default headers, the params and `Call::header`) are
    /// merged, without duplicates.
    /// [`remove_default_header`](Self::remove_default_header) removes the entries that were set as
    /// defaults.
    ///
    /// A credential header (`authorization`, `api-key` or `x-api-key`) authenticates the client's requests. If you
    /// set one with this method, and also set a key or token that would be sent in the same header,
    /// the value set with this method is sent. A credential header is not sent when a redirect or a
    /// custom request (see [`Client::get`]) goes to another origin (scheme, host and port).
    ///
    /// If the name or value is invalid, [`build`](Self::build) fails with
    /// [`InvalidHeaderName`](crate::error::ConfigError::InvalidHeaderName) or
    /// [`InvalidHeaderValue`](crate::error::ConfigError::InvalidHeaderValue).
    pub fn default_header<K, V>(mut self, name: K, value: V) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
        http::HeaderValue: TryFrom<V, Error: Into<http::Error>>,
    {
        match header_strings(name, value) {
            Ok((name, value)) => {
                self.mark_header_explicit(&name);
                self.config.set_header(name, Some(value));
            }
            Err(invalid) => self.invalid_header = Some(invalid),
        }
        self
    }

    /// Sets several default headers, as if by calling [`default_header`](Self::default_header) for
    /// each name, except that if `headers` has several values for one name, all of them are sent.
    pub fn default_headers(mut self, headers: http::HeaderMap) -> Self {
        let options = RequestOptions::new().headers(headers);
        for (name, value) in options.headers {
            self.mark_header_explicit(&name);
            self.config.set_header(name, value);
        }
        self.config.options.appended.extend(options.appended);
        self.invalid_header = options.invalid_header.or(self.invalid_header);
        self
    }

    /// Removes a header from every request: one that the SDK sends by default, or one set earlier
    /// with [`default_header`](Self::default_header).
    ///
    /// A header set in the params of an API method or with [`Call::header`](crate::Call::header) is
    /// still sent.
    /// For a header that holds a list (`anthropic-beta`), the SDK still sends the entries that the
    /// API method, an SDK helper or the type of credential requires.
    ///
    /// If you remove the header that carries the client's credential, requests are sent
    /// unauthenticated.
    pub fn remove_default_header<K>(mut self, name: K) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
    {
        match header_name(name) {
            Ok(name) => {
                self.mark_header_explicit(&name);
                self.config.set_header(name, None);
            }
            Err(invalid) => self.invalid_header = Some(invalid),
        }
        self
    }

    /// Adds a query parameter to every request. A name can be repeated.
    ///
    /// A query parameter set in the params of an API method or with
    /// [`Call::query`](crate::Call::query) replaces all default parameters of the same name.
    pub fn default_query(mut self, name: impl Into<String>, value: impl ToString) -> Self {
        let name = name.into();
        self.inherited_query
            .retain(|(existing, _)| *existing != name);
        self.config.extra_query.push((name, value.to_string()));
        self
    }

    /// Removes every [default query parameter](Self::default_query) with this name, including any
    /// copied by [`Client::to_builder`].
    pub fn remove_default_query(mut self, name: &str) -> Self {
        self.inherited_query
            .retain(|(existing, _)| existing != name);
        self.config
            .extra_query
            .retain(|(existing, _)| existing != name);
        self
    }

    /// Removes every [default query parameter](Self::default_query) set so far, including any
    /// copied by [`Client::to_builder`].
    pub fn clear_default_query(mut self) -> Self {
        self.inherited_query.clear();
        self.config.extra_query.clear();
        self
    }

    /// Removes every [default header](Self::default_header) set so far, including those read from
    /// `ANTHROPIC_CUSTOM_HEADERS`. It also undoes
    /// [`remove_default_header`](Self::remove_default_header), so the SDK's own headers are all
    /// sent again.
    pub fn clear_default_headers(mut self) -> Self {
        self.config.extra_headers.clear();
        self.config.options.appended.clear();
        self.invalid_header = None;
        self
    }

    /// Sets the read timeout: the longest time that a [stream or a download](crate::streaming)
    /// waits for more data.
    ///
    /// After that time, reading fails with the `Timeout` variant of the error. `None` disables the
    /// limit. The default is the [`timeout`](Self::timeout) set on the call or the client. If there
    /// is none, it is 5 minutes for event streams and JSON Lines, and 10 minutes otherwise.
    /// The read timeout does not limit the total duration of a stream.
    pub fn read_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.config.options = self.config.options.read_timeout(timeout);
        self
    }

    /// Sets the base URL, for example the URL of a gateway.
    ///
    /// The URL's path is prepended to the path of every request. Its query parameters are added to
    /// every request, except a custom request to an absolute URL with another origin (see
    /// [`Client::get`]). They are not encoded again, so write a space as `%20` and a plus as `%2B`.
    /// Error messages and logs show the path, so do not put a secret in it.
    ///
    /// The URL must be an `http` or `https` URL without `user:password@`. With `http`, requests and
    /// their credentials are sent unencrypted. To set a credential, use
    /// [`api_key`](Self::api_key), [`auth_token`](Self::auth_token) or [`default_header`](Self::default_header).
    /// The builder of a cloud [platform](crate::platforms) has its own methods for credentials.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self.base_url_from_env = false;
        self.tokens.base_url_set();
        self
    }

    /// Sets the timeout of each attempt to send a request.
    ///
    /// It limits the time until the whole response has arrived. For a
    /// [stream or a download](crate::streaming), it limits the time until the response headers have
    /// arrived. The default is [`Client::DEFAULT_TIMEOUT`] (10 minutes), and `None`
    /// disables it.
    ///
    /// An attempt that times out is retried. If it cannot be retried, for example because no
    /// retries are left, the call fails with [`CallError::Timeout`](crate::CallError::Timeout).
    ///
    /// To limit the whole call with all its attempts, use [`total_timeout`](Self::total_timeout).
    pub fn timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.config.options = self.config.options.timeout(timeout);
        self
    }

    /// Sets a timeout of the whole call, including retries, retry delays, and reading the
    /// response body even for a streamed or raw response. The default is `None`, which means no
    /// limit. See [`Call::end_to_end_timeout`](crate::Call::end_to_end_timeout).
    pub fn end_to_end_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.config.options = self.config.options.end_to_end_timeout(timeout);
        self
    }

    /// Sets the timeout of a whole call, including retries and the delays between them. The default
    /// is `None`, which means no limit. See [`Call::total_timeout`](crate::Call::total_timeout).
    pub fn total_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.config.options = self.config.options.total_timeout(timeout);
        self
    }

    /// Sets the timeout for establishing a connection.
    ///
    /// The default is [`Client::DEFAULT_CONNECT_TIMEOUT`] (5 seconds), and `None` disables it. A
    /// custom [`HttpClient`] receives the value with each request, but a reqwest client passed to
    /// [`http_client`](Self::http_client) keeps the connect timeout that it was built with.
    pub fn connect_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.config.connect_timeout = Some(timeout.into().unwrap_or(Duration::MAX));
        self.drop_default_transport();
        self
    }

    /// Sends every request through the proxy at `url`, such as
    /// `http://user:password@proxy.example.com:8080`.
    ///
    /// The scheme can be `http`, `https`, `socks4`, `socks4a`, `socks5` or `socks5h`. SOCKS proxies
    /// work only in a build with TLS support, so they need one of the Cargo features `rustls`,
    /// `rustls-no-provider` or `native-tls`. [`build`](Self::build) fails if `url` is invalid or a
    /// custom HTTP client is set.
    ///
    /// By default, the client uses the environment variables `HTTPS_PROXY`, `HTTP_PROXY`,
    /// `ALL_PROXY` and `NO_PROXY`, or else the system's proxy on macOS and Windows. For other proxy
    /// settings, see [`ReqwestClient::configure`](crate::transport::ReqwestClient::configure).
    #[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
    pub fn proxy(mut self, url: impl Into<String>) -> Self {
        self.drop_default_transport();
        self.proxy = Some(Proxy::Url(url.into()));
        self
    }

    /// Disables proxies, including those set in the environment and the system settings.
    #[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
    pub fn no_proxy(mut self) -> Self {
        self.drop_default_transport();
        self.proxy = Some(Proxy::Disabled);
        self
    }

    /// Allows the client to run in a browser (as WebAssembly), where anyone who opens the page can
    /// read its credential.
    ///
    /// The default is `false`. With `false`, [`build`](Self::build) fails in a browser, unless you
    /// called `without_auth` and set no credential afterwards. A credential in a header that you
    /// set yourself is not checked.
    pub fn dangerously_allow_browser(mut self, allow: bool) -> Self {
        self.config.allow_browser = allow;
        self
    }

    /// Sets the HTTP client: a configured [`ReqwestClient`](crate::transport::ReqwestClient), a
    /// `reqwest::Client` (with the `reqwest-0_13` Cargo feature), the result of
    /// [`Client::http_client`], or a custom [`HttpClient`].
    ///
    /// The HTTP client must not follow redirects itself. If it does, it can forward the credential
    /// to another host.
    ///
    /// ```
    /// # use anthropic::{Client, transport::{client_fn, http, sleep_fn, TransportError}};
    /// # mod my_runtime { pub async fn sleep(_: std::time::Duration) {} }
    /// let client = Client::builder()
    ///     .api_key("my-credential")
    ///     .http_client(client_fn(|request, _options| async move {
    ///         // pass `request` to your HTTP stack here
    ///         Err::<http::Response<String>, _>(TransportError::other("not wired up yet"))
    ///     }))
    ///     .async_sleep(sleep_fn(my_runtime::sleep))
    ///     .build()?;
    /// # drop(client);
    /// # Ok::<(), anthropic::Error>(())
    /// ```
    pub fn http_client(mut self, http_client: impl HttpClient) -> Self {
        self.config.http_is_default = false;
        self.inherited_proxy = None;
        self.http_client = Some(SharedHttpClient::new(http_client));
        self
    }

    /// Sets the timer for timeouts and retry delays. The default is
    /// [`TokioSleep`](crate::transport::TokioSleep).
    pub fn async_sleep(mut self, sleep: impl AsyncSleep) -> Self {
        self.sleep = Some(SharedAsyncSleep::new(sleep));
        self
    }

    /// Sets the maximum number of retries. The default is [`Client::DEFAULT_MAX_RETRIES`]
    /// (2).
    ///
    /// A call is retried if its error [is retryable](crate::Error::is_retryable). After a timeout or
    /// a lost connection, the API may have processed the request, so a retry can run it twice. Set
    /// 0 where that would be a problem. A stream is not retried once it has started.
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.config.options = self.config.options.max_retries(max_retries);
        self
    }

    /// Sets the delay before the first retry. The delay doubles for each further retry. The default
    /// is [`Client::DEFAULT_INITIAL_RETRY_DELAY`]. A `retry-after` response header takes
    /// precedence.
    pub fn initial_retry_delay(mut self, delay: Duration) -> Self {
        self.config.initial_retry_delay = Some(delay);
        self
    }

    /// Sets the maximum delay before a retry. The default is [`Client::DEFAULT_MAX_RETRY_DELAY`].
    /// It does not limit a delay that the server requests with `retry-after`. To limit that,
    /// set [`total_timeout`](Self::total_timeout).
    pub fn max_retry_delay(mut self, delay: Duration) -> Self {
        self.config.max_retry_delay = Some(delay);
        self
    }

    /// Sets the maximum number of redirects to follow.
    ///
    /// The default is [`Client::DEFAULT_MAX_REDIRECTS`] (10). A redirect beyond the maximum fails
    /// the call with
    /// [`RequestError::TooManyRedirects`](crate::error::RequestError::TooManyRedirects).
    /// With 0, redirects are not followed: the call returns a [`CallError::Api`](crate::CallError::Api)
    /// with the redirect's status and `location` header.
    pub fn max_redirects(mut self, max_redirects: u32) -> Self {
        self.config.options = self.config.options.max_redirects(max_redirects);
        self
    }

    /// Sets the OpenTelemetry settings, replacing those from the environment. Spans are enabled by
    /// default.
    ///
    /// The argument can also be a `bool`: `true` means the default settings, and `false` means the
    /// default settings with spans disabled.
    #[cfg(feature = "opentelemetry-0_33")]
    pub fn open_telemetry(mut self, options: impl Into<crate::telemetry::OpenTelemetry>) -> Self {
        self.open_telemetry = options.into();
        self
    }

    /// Sets an id of your choice that groups related calls in logs and spans. It is not sent to the
    /// API. See [`Call::conversation_id`](crate::Call::conversation_id).
    pub fn conversation_id(mut self, id: impl Into<String>) -> Self {
        self.config.options = self.config.options.conversation_id(id);
        self
    }

    /// Sets the maximum size in bytes of a streamed event, or of a line of a JSON Lines response.
    /// The default is [`Client::DEFAULT_MAX_EVENT_BYTES`] (64 MiB), and `None` disables the limit.
    pub fn max_event_bytes(mut self, bytes: impl Into<Option<usize>>) -> Self {
        self.config.max_event_bytes = Some(bytes.into().unwrap_or(usize::MAX));
        self
    }

    /// Sets the maximum size in bytes of a response that is read into memory. A larger response
    /// fails the call with [`CallError::Decode`](crate::CallError::Decode), whose
    /// [`is_too_large`](crate::error::DecodeError::is_too_large) returns `true`. By default there is
    /// no limit.
    ///
    /// The limit counts the bytes that are read. The value that they decode to can take more memory:
    /// several hundred times as much if the response consists of tiny items.
    ///
    /// It applies to each page of a list, and to `parse` and `json` of a
    /// [raw](crate::call::Call::raw) response, which fail with
    /// [`StreamError::Decode`](crate::StreamError::Decode). It does not apply to streamed responses,
    /// to downloads, or to what a program collects from them or from a raw response with `bytes` or
    /// `text`. A middleware can read more than the limit: only the response that it returns is
    /// checked. For token requests, a limit below 1 MiB is raised to 1 MiB.
    #[doc(alias = "max_response_size")]
    pub fn max_response_bytes(mut self, bytes: impl Into<Option<usize>>) -> Self {
        self.config.max_response_bytes = bytes.into();
        self
    }

    /// Adds a middleware, which runs around every attempt. The first middleware added is the
    /// outermost. The [`middleware`](crate::middleware) module shows how to write one.
    pub fn middleware(mut self, middleware: impl Middleware) -> Self {
        let layers = self.config.middleware.iter().cloned();
        self.config.middleware = layers.chain([SharedMiddleware::new(middleware)]).collect();
        self
    }

    /// Removes the middleware added so far, including any copied by [`Client::to_builder`].
    pub fn clear_middleware(mut self) -> Self {
        self.config.middleware = Arc::default();
        self
    }

    pub(crate) fn omit_auth(mut self) -> Self {
        self.keys.drop_credentials();
        self.drop_credentials();
        self.config.auth_omitted = true;
        self
    }

    fn drop_default_transport(&mut self) {
        if std::mem::take(&mut self.config.http_is_default) {
            self.http_client = None;
        }
    }

    /// Records that a header was set in code, not copied by `to_builder` or read from the
    /// environment.
    fn mark_header_explicit(&mut self, name: &str) {
        for headers in [&mut self.copied_headers, &mut self.headers_from_env] {
            headers.retain(|(other, _)| !other.eq_ignore_ascii_case(name));
        }
    }
}

impl super::ClientBuilder {
    /// Sends requests without a credential, for a gateway that adds its own.
    ///
    /// This drops the credentials set so far, whether they were set on the builder, read from the
    /// environment or copied by [`Client::to_builder`]. If you set a credential afterwards, it is
    /// sent. Default headers are still sent, including any credential in them.
    pub fn without_auth(self) -> Self {
        self.omit_auth()
    }
}
