// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{fmt, time::Duration};

use crate::{
    dispatch::{header_name, header_strings, names_redacted, overrides_redacted},
    error::InvalidHeader,
    middleware::{Middleware, SharedMiddleware},
};

/// Options that you can build once and apply to many calls with
/// [`Call::options`](super::Call::options).
///
/// ```no_run
/// # async fn run(client: anthropic::Client, params: anthropic::types::messages::MessageCreateParams) -> anthropic::Result<()> {
/// use std::time::Duration;
///
/// use anthropic::RequestOptions;
///
/// let quick = RequestOptions::new().timeout(Duration::from_secs(5)).max_retries(0);
/// let reply = client.messages().create(params).options(&quick).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Default)]
#[must_use]
pub struct RequestOptions {
    /// `None` removes the header from the request.
    pub(crate) headers: Vec<(String, Option<String>)>,
    pub(crate) appended: Vec<(String, String)>,
    pub(crate) invalid_header: Option<InvalidHeader>,
    /// Header names, each with the comma-separated entries that the SDK adds to that header.
    pub(crate) added: Vec<(&'static str, String)>,
    /// `None` removes the parameter from the query.
    pub(crate) query: Vec<(String, Option<String>)>,
    pub(crate) timeout: Option<Duration>,
    pub(crate) total_timeout: Option<Duration>,
    pub(crate) end_to_end_timeout: Option<Duration>,
    pub(crate) read_timeout: Option<Duration>,
    pub(crate) max_retries: Option<u32>,
    pub(crate) max_redirects: Option<u32>,
    pub(crate) lenient_responses: Option<bool>,
    pub(crate) middleware: Vec<SharedMiddleware>,
    pub(crate) extensions: http::Extensions,
    pub(crate) conversation_id: Option<String>,
}

impl RequestOptions {
    /// Creates an empty set of options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the timeout of each attempt. See [`Call::timeout`](super::Call::timeout).
    pub fn timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = Some(timeout.into().unwrap_or(Duration::MAX));
        self
    }

    /// Sets the timeout of the whole call. See [`Call::total_timeout`](super::Call::total_timeout).
    pub fn total_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.total_timeout = Some(timeout.into().unwrap_or(Duration::MAX));
        self
    }

    /// Sets the timeout of the whole call and its response body. See
    /// [`Call::end_to_end_timeout`](super::Call::end_to_end_timeout).
    pub fn end_to_end_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.end_to_end_timeout = Some(timeout.into().unwrap_or(Duration::MAX));
        self
    }

    /// Sets the longest time to wait for the next chunk of a streamed response body. See
    /// [`Call::read_timeout`](super::Call::read_timeout).
    pub fn read_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.read_timeout = Some(timeout.into().unwrap_or(Duration::MAX));
        self
    }

    /// Sets the maximum number of retries. See [`Call::max_retries`](super::Call::max_retries).
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = Some(max_retries);
        self
    }

    /// Sets the maximum number of redirects. See
    /// [`Call::max_redirects`](super::Call::max_redirects).
    pub fn max_redirects(mut self, max_redirects: u32) -> Self {
        self.max_redirects = Some(max_redirects);
        self
    }

    /// Sets whether responses are deserialized leniently. See
    /// [`Call::lenient_responses`](super::Call::lenient_responses).
    pub(crate) fn lenient_responses(mut self, lenient: bool) -> Self {
        self.lenient_responses = Some(lenient);
        self
    }

    /// Sets a header. See [`Call::header`](super::Call::header).
    pub fn header<K, V>(mut self, name: K, value: V) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
        http::HeaderValue: TryFrom<V, Error: Into<http::Error>>,
    {
        match header_strings(name, value) {
            Ok((name, value)) => self.set_header(name, Some(value)),
            Err(invalid) => self.invalid_header = Some(invalid),
        }
        self
    }

    /// Sets several headers. See [`Call::headers`](super::Call::headers).
    pub fn headers(mut self, headers: http::HeaderMap) -> Self {
        for name in headers.keys() {
            for (at, value) in headers.get_all(name).iter().enumerate() {
                self = if at == 0 {
                    self.header(name, value.clone())
                } else {
                    self.append_header(name, value.clone())
                };
            }
        }
        self
    }

    /// Adds a header without replacing headers of the same name. See
    /// [`Call::append_header`](super::Call::append_header).
    pub fn append_header<K, V>(mut self, name: K, value: V) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
        http::HeaderValue: TryFrom<V, Error: Into<http::Error>>,
    {
        match header_strings(name, value) {
            Ok(header) => self.appended.push(header),
            Err(invalid) => self.invalid_header = Some(invalid),
        }
        self
    }

    /// Removes a header. See [`Call::remove_header`](super::Call::remove_header).
    pub fn remove_header<K>(mut self, name: K) -> Self
    where
        http::HeaderName: TryFrom<K, Error: Into<http::Error>>,
    {
        match header_name(name) {
            Ok(name) => self.set_header(name, None),
            Err(invalid) => self.invalid_header = Some(invalid),
        }
        self
    }

    /// Adds a query parameter. See [`Call::query`](super::Call::query).
    pub fn query(mut self, name: impl Into<String>, value: impl ToString) -> Self {
        self.query.push((name.into(), Some(value.to_string())));
        self
    }

    /// Removes a query parameter. See [`Call::remove_query`](super::Call::remove_query).
    pub fn remove_query(mut self, name: &str) -> Self {
        self.query.push((name.to_owned(), None));
        self
    }

    /// Adds a middleware. See [`Call::middleware`](super::Call::middleware).
    pub fn middleware(mut self, middleware: impl Middleware) -> Self {
        self.middleware.push(SharedMiddleware::new(middleware));
        self
    }

    /// Adds a value to the request's extensions. See [`Call::extension`](super::Call::extension).
    pub fn extension<V: Clone + Send + Sync + 'static>(mut self, value: V) -> Self {
        self.extensions.insert(value);
        self
    }

    /// Sets an id that groups related calls in logs and OpenTelemetry spans. See
    /// [`Call::conversation_id`](super::Call::conversation_id).
    pub fn conversation_id(mut self, id: impl Into<String>) -> Self {
        self.conversation_id = Some(id.into());
        self
    }

    /// Adds comma-separated `entries` to a header whose value is a list, unless the caller removed
    /// the header.
    pub(crate) fn add_to_header(mut self, name: &'static str, entries: impl Into<String>) -> Self {
        self.added.push((name, entries.into()));
        self
    }

    /// Merges `newer` into these options, with `newer` taking precedence.
    pub(crate) fn then(mut self, newer: Self) -> Self {
        // Destructured, so that adding a field is a compile error until the field is merged here.
        let Self {
            headers,
            appended,
            invalid_header,
            added,
            query,
            timeout,
            total_timeout,
            end_to_end_timeout,
            read_timeout,
            max_retries,
            max_redirects,
            lenient_responses,
            middleware,
            extensions,
            conversation_id,
        } = newer;
        self.query
            .retain(|(name, _)| !query.iter().any(|(given, _)| given == name));
        self.query.extend(query);
        for (name, value) in headers {
            self.set_header(name, value);
        }
        self.appended.extend(appended);
        self.added.extend(added);
        self.middleware.extend(middleware);
        self.extensions.extend(extensions);
        self.invalid_header = invalid_header.or(self.invalid_header);
        self.timeout = timeout.or(self.timeout);
        self.total_timeout = total_timeout.or(self.total_timeout);
        self.end_to_end_timeout = end_to_end_timeout.or(self.end_to_end_timeout);
        self.read_timeout = read_timeout.or(self.read_timeout);
        self.max_retries = max_retries.or(self.max_retries);
        self.max_redirects = max_redirects.or(self.max_redirects);
        self.lenient_responses = lenient_responses.or(self.lenient_responses);
        self.conversation_id = conversation_id.or(self.conversation_id);
        self
    }

    fn set_header(&mut self, name: String, value: Option<String>) {
        if value.is_none() || !crate::dispatch::is_additive_header(&name) {
            self.appended
                .retain(|(earlier, _)| !earlier.eq_ignore_ascii_case(&name));
        }
        self.headers.push((name, value));
    }
}

impl From<&Self> for RequestOptions {
    fn from(options: &Self) -> Self {
        options.clone()
    }
}

/// The values of headers and query parameters are redacted.
impl fmt::Debug for RequestOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestOptions")
            .field("headers", &overrides_redacted(&self.headers))
            .field("appended_headers", &names_redacted(&self.appended))
            .field("query", &overrides_redacted(&self.query))
            .field("timeout", &self.timeout.map(Limit))
            .field("total_timeout", &self.total_timeout.map(Limit))
            .field("end_to_end_timeout", &self.end_to_end_timeout.map(Limit))
            .field("read_timeout", &self.read_timeout.map(Limit))
            .field("max_retries", &self.max_retries)
            .field("max_redirects", &self.max_redirects)
            .field("middleware", &self.middleware.len())
            .field("conversation_id", &self.conversation_id)
            .finish_non_exhaustive()
    }
}

/// Formats a timeout for `Debug`, printing `Duration::MAX` as `unlimited`.
pub(crate) struct Limit(pub(crate) Duration);

impl fmt::Debug for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == Duration::MAX {
            f.write_str("unlimited")
        } else {
            self.0.fmt(f)
        }
    }
}
