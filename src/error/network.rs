// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{error::Error as StdError, fmt, time::Duration};

use super::{
    CallError, RequestError, excerpt::write_request_id, root_cause, shared::Part, source_after,
};
use crate::transport::{BoxError, TransportError, TransportErrorKind};

/// An error for a request that timed out ([`CallError::Timeout`]).
///
/// It displays as `request to api.example.com timed out after 600s`.
pub struct TimeoutError(Box<Inner<Limit>>);

impl TimeoutError {
    pub(super) fn context(&self) -> &Context {
        &self.0.context
    }

    /// Returns whether the timeout elapsed while connecting.
    ///
    /// In that case the last attempt did not reach the API. The API may still have received the
    /// request if an earlier attempt reached it, or if the client was following a redirect that the
    /// API sent.
    #[must_use]
    pub fn is_connect(&self) -> bool {
        matches!(self.0.reason, Limit::Connect(_))
    }

    /// Returns the host of the request, with the port if it is not the default. Returns `None` if
    /// the host is unknown.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        self.0.context.host.as_deref()
    }

    /// Returns the request id, if the response headers arrived before the timeout.
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        self.0.context.request_id.as_deref()
    }
}

impl fmt::Display for TimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let subject = if self.is_connect() {
            "connection"
        } else {
            "request"
        };
        write!(f, "{subject}{} timed out", self.0.context.to_host())?;
        match self.0.reason {
            Limit::Transport | Limit::Connect(None) => {}
            Limit::Connect(Some(limit)) => write!(
                f,
                " after {limit:?} (raise connect_timeout on the client to wait longer)"
            )?,
            Limit::Attempt(limit) => write!(f, " after {limit:?}")?,
            Limit::Total(limit) => write!(f, " after {limit:?} in total")?,
            Limit::EndToEnd(limit) => write!(f, " after {limit:?} (end_to_end_timeout)")?,
            Limit::Read(limit) => write!(
                f,
                ": no data received for {limit:?} (raise read_timeout on the client or the call to wait longer)"
            )?,
        }
        write_request_id(f, self.request_id())
    }
}

impl fmt::Debug for TimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        debug("TimeoutError", self, f)
    }
}

impl StdError for TimeoutError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        source_after(&self.to_string(), self.0.context.cause()?)
    }
}

/// An error for a connection that failed before the response was complete ([`CallError::Connection`]).
///
/// On Linux, it displays as `connection to api.example.com failed: Connection refused (os error 111)`.
/// The part after `failed:` is the root cause. If the response had begun,
/// `(while reading the response)` follows.
pub struct ConnectionError(Box<Inner<Failure>>);

impl ConnectionError {
    pub(super) fn context(&self) -> &Context {
        &self.0.context
    }

    /// Returns whether no connection could be established.
    ///
    /// In that case the last attempt did not reach the API. The API may still have received the
    /// request if an earlier attempt reached it, or if the client was following a redirect that the
    /// API sent.
    #[must_use]
    pub fn is_connect(&self) -> bool {
        matches!(self.0.reason, Failure::Connect)
    }

    /// Returns whether the response body ended early, or the connection was lost while reading it.
    #[must_use]
    pub fn is_incomplete_body(&self) -> bool {
        matches!(self.0.reason, Failure::IncompleteBody)
    }

    /// Returns the host of the request, with the port if it is not the default. Returns `None` if
    /// the host is unknown.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        self.0.context.host.as_deref()
    }

    /// Returns the request id, if the response headers arrived before the failure.
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        self.0.context.request_id.as_deref()
    }
}

impl fmt::Display for ConnectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let context = &self.0.context;
        // Without a host, the body might not come from a connection, but from a file or a stream
        // that the caller supplied.
        if !self.is_incomplete_body() || context.host.is_some() {
            write!(f, "connection{} failed: ", context.to_host())?;
        }
        match context.cause() {
            Some(cause) => {
                let cause = root_cause(cause).to_string();
                f.write_str(&crate::dispatch::escape_controls(cause))?;
                if context.in_response {
                    f.write_str(" (while reading the response)")?;
                }
            }
            None => f.write_str("the stream ended in the middle of an event")?,
        }
        write_request_id(f, self.request_id())
    }
}

impl fmt::Debug for ConnectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        debug("ConnectionError", self, f)
    }
}

impl StdError for ConnectionError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        source_after(&self.to_string(), self.0.context.cause()?)
    }
}

struct Inner<R> {
    context: Context,
    reason: R,
}

enum Limit {
    Transport,
    /// The client's `connect_timeout`, or `None` for a limit of the transport's own.
    Connect(Option<Duration>),
    Attempt(Duration),
    Total(Duration),
    EndToEnd(Duration),
    Read(Duration),
}

enum Failure {
    Connect,
    IncompleteBody,
    Other,
}

pub(super) struct Context {
    host: Option<String>,
    cause: Option<BoxError>,
    request_id: Option<String>,
    /// Whether the body that failed is known to be the response's.
    in_response: bool,
    pub(super) retryable: bool,
    /// Whether the API may have processed an earlier request of the same attempt.
    pub(super) sent_earlier: bool,
}

impl Context {
    fn new(host: &str, cause: Option<BoxError>) -> Self {
        Self {
            host: known(host),
            cause,
            request_id: None,
            in_response: false,
            retryable: true,
            sent_earlier: false,
        }
    }

    pub(super) fn cause(&self) -> Option<&(dyn StdError + 'static)> {
        self.cause.as_deref().map(|cause| cause as _)
    }

    fn to_host(&self) -> String {
        let host = self.host.as_ref();
        host.map_or_else(String::new, |host| format!(" to {host}"))
    }
}

/// Returns `None` for an empty host, which callers in this crate pass if they know none.
fn known(host: &str) -> Option<String> {
    (!host.is_empty()).then(|| host.to_owned())
}

impl CallError {
    pub(crate) fn from_transport(host: &str, error: TransportError) -> Self {
        let kind = error.kind();
        let connect_timeout = error.connect_timeout;
        let source = match Self::downcast_enum(error.into_inner()) {
            Ok(error) => return error,
            Err(source) => Some(source),
        };
        match kind {
            TransportErrorKind::Timeout => Self::timeout(host, Limit::Transport, source),
            TransportErrorKind::ConnectTimeout => {
                Self::timeout(host, Limit::Connect(connect_timeout), source)
            }
            TransportErrorKind::Connect => Self::connection(host, Failure::Connect, source),
            _ => Self::connection(host, Failure::Other, source),
        }
    }

    /// Creates the error for a failure while reading a response body. A timeout
    /// of the HTTP client is reported as a timeout, not as a connection error.
    pub(crate) fn from_body(host: &str, error: BoxError) -> Self {
        let error = match Self::downcast_enum(error) {
            // The error is already an `Error` if the SDK or a middleware wrapped the body.
            Ok(error) => return error.or_host(host),
            Err(error) => error,
        };
        let source = match error.downcast::<TransportError>() {
            Ok(error) if error.kind() == TransportErrorKind::Timeout => {
                return Self::from_transport(host, *error);
            }
            Ok(error) => error.into_inner(),
            Err(error) => error,
        };
        let mut context = Context::new(host, Some(source));
        // Without a host, the body might be that of a request or a file.
        context.in_response = context.host.is_some();
        let reason = Failure::IncompleteBody;
        ConnectionError(Box::new(Inner { context, reason })).into()
    }

    pub(crate) fn attempt_timeout(host: &str, limit: Duration) -> Self {
        Self::timeout(host, Limit::Attempt(limit), None)
    }

    pub(crate) fn total_timeout(host: &str, limit: Duration) -> Self {
        Self::timeout(host, Limit::Total(limit), None)
    }

    pub(crate) fn end_to_end_timeout(host: &str, limit: Duration) -> Self {
        Self::timeout(host, Limit::EndToEnd(limit), None)
    }

    pub(crate) fn read_timeout(host: &str, limit: Duration) -> Self {
        Self::timeout(host, Limit::Read(limit), None)
    }

    /// Creates the error for an event stream that ended in the middle of an event.
    pub(crate) fn truncated_event(host: &str) -> Self {
        Self::connection(host, Failure::IncompleteBody, None)
    }

    pub(crate) fn is_truncated_event(&self) -> bool {
        matches!(self, Self::Connection(e) if e.is_incomplete_body())
            && self.part().cause().is_none()
    }

    pub(crate) fn or_host(mut self, host: &str) -> Self {
        if let Some(context) = self.network_mut()
            && context.host.is_none()
        {
            context.host = known(host);
        }
        self
    }

    pub(crate) fn with_request_id(mut self, id: Option<String>) -> Self {
        let known = match &mut self {
            Self::Timeout(error) => &mut error.0.context.request_id,
            Self::Connection(error) => &mut error.0.context.request_id,
            Self::Decode(error) => error.request_id_mut(),
            _ => return self,
        };
        if known.is_none() {
            *known = id;
        }
        self
    }

    pub(crate) fn after_earlier_send(mut self) -> Self {
        if let Some(context) = self.network_mut() {
            context.sent_earlier = true;
        }
        self
    }

    pub(super) fn network_mut(&mut self) -> Option<&mut Context> {
        match self {
            Self::Timeout(error) => Some(&mut error.0.context),
            Self::Connection(error) => Some(&mut error.0.context),
            _ => None,
        }
    }

    fn timeout(host: &str, reason: Limit, source: Option<BoxError>) -> Self {
        let context = Context::new(host, source);
        TimeoutError(Box::new(Inner { context, reason })).into()
    }

    fn connection(host: &str, reason: Failure, source: Option<BoxError>) -> Self {
        let context = Context::new(host, source);
        ConnectionError(Box::new(Inner { context, reason })).into()
    }
}

/// Returns whether the API may have received the request, or `None` if `error` does not tell.
pub(super) fn may_be_received(error: &(dyn StdError + 'static)) -> Option<bool> {
    if let Some(error) = Part::of(error) {
        match error {
            Part::Request(error) => Some(matches!(
                error,
                RequestError::InsecureRedirect { .. }
                    | RequestError::TooManyRedirects { .. }
                    | RequestError::UploadLengthMismatch { .. }
                    | RequestError::UploadRead { .. }
            )),
            Part::Credentials(_) => Some(false),
            _ => error.network().map(|_| !error.is_unsent()),
        }
    } else if let Some(error) = error.downcast_ref::<TransportError>() {
        use TransportErrorKind::{Connect, ConnectTimeout};
        Some(!matches!(error.kind(), Connect | ConnectTimeout))
    } else {
        // The `source` of an `io::Error` skips the error that it wraps.
        may_be_received(error.downcast_ref::<std::io::Error>()?.get_ref()?)
    }
}

fn debug(name: &str, error: &dyn StdError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut debug = f.debug_struct(name);
    debug.field("message", &error.to_string());
    if let Some(source) = error.source() {
        debug.field("source", &source);
    }
    debug.finish_non_exhaustive()
}
