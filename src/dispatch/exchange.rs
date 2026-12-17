// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! The attempts of one call: the retry loop and the total timeout.

use std::{pin::pin, sync::Arc, time::Duration};

use super::{
    attempt::{Attempt, AttemptError, HasReadTimeout, attempt, body_error_context, read},
    body::{PreparedBody, RequestBody},
    headers::lossy_string,
    outgoing::{Outgoing, Target},
    request::{RequestParts, StreamKind},
    retries::{retry_directive, server_delay, should_retry},
    tokens,
    urls::host_of,
};
use crate::{
    call::{RawReply, ReplyBody, RequestOptions},
    client::Client,
    error::{ApiError, CallError, RequestError, Sent},
    middleware::SharedMiddleware,
    streaming::{BodyChunks, MaxEventSize},
    telemetry::{
        CallSpan, Observer,
        log::{CallLog, Retry},
    },
    time::Instant,
    transport::{
        AsyncSleep, AttemptOptions, Body, Deadline, DeadlinePassed, EndToEndDeadline, with_deadline,
    },
};

/// Returns `false` for `Duration::MAX`, which means no limit.
pub(super) fn is_finite(time: &Duration) -> bool {
    *time != Duration::MAX
}

/// The successful response that ends the attempts of a call.
struct Success {
    head: http::response::Parts,
    body: ReplyBody,
    target: Arc<Target>,
    retries_taken: u32,
}

/// A response whose body is being read. If the total timeout elapses meanwhile, the call's error
/// is built from this response.
pub(super) enum PartialResponse {
    Success(http::HeaderMap),
    ErrorStatus(CallError),
}

/// The settings and state shared by the attempts of a call.
pub(super) struct CallContext<'a> {
    middleware: Arc<[SharedMiddleware]>,
    timeout: Duration,
    read_timeout: Duration,
    max_retries: u32,
    /// When the earlier whole-call deadline elapses.
    expires_at: Option<Instant>,
    pub(super) max_response_bytes: usize,
    pub(super) is_streamed: bool,
    pub(super) is_replayable: bool,
    pub(super) non_idempotent: bool,
    partial_response: &'a mut Option<PartialResponse>,
    pub(super) observer: &'a Observer,
}

impl CallContext<'_> {
    fn allows_retry(&self, retries_taken: u32, wait: Duration) -> bool {
        let remaining = |end: Instant| end.saturating_duration_since(Instant::now());
        self.is_replayable
            && retries_taken < self.max_retries
            && self.expires_at.is_none_or(|end| remaining(end) > wait)
    }

    fn retry(&self, retries_taken: u32, wait: Duration) -> Retry {
        Retry {
            wait,
            taken: retries_taken,
            allowed: self.max_retries,
        }
    }

    /// Records the response whose body is being read, if there is a whole-call deadline.
    pub(super) fn set_partial_response(
        &mut self,
        response: impl FnOnce() -> Option<PartialResponse>,
    ) {
        if self.expires_at.is_some() {
            *self.partial_response = response();
        }
    }

    /// Records an error response whose body is being read.
    fn set_partial_error(&mut self, target: &Arc<Target>, head: &http::response::Parts) {
        if self.expires_at.is_some() {
            let error = self.api_error(Arc::clone(target), head.clone(), String::new());
            *self.partial_response = Some(PartialResponse::ErrorStatus(error));
        }
    }

    fn api_error(
        &self,
        target: Arc<Target>,
        mut head: http::response::Parts,
        body: String,
    ) -> CallError {
        let may_retry = self.may_retry(&head) && self.is_replayable;
        let sent: Sent = head.extensions.remove().unwrap_or_default();
        let error = ApiError::from_response(target, &sent, head.status, head.headers, body);
        CallError::Api(error).with_retryable(may_retry)
    }

    fn may_retry(&self, head: &http::response::Parts) -> bool {
        let safe_to_retry = !self.non_idempotent
            || (head.status == http::StatusCode::TOO_MANY_REQUESTS && !may_be_applied(head));
        should_retry(head.status, &head.headers) && safe_to_retry
    }

    /// Returns the read timeout for the body of an error response. Only streaming calls have one.
    pub(super) fn error_body_timeout(&self) -> Option<Duration> {
        self.is_streamed.then_some(self.read_timeout)
    }
}

impl Client {
    /// Sends the request, with retries, and returns the successful response.
    pub(crate) async fn exchange(self, mut parts: RequestParts) -> Result<RawReply, CallError> {
        if let Some(error) = parts.error.take() {
            return Err(error);
        }
        let mut end_to_end = parts
            .options
            .end_to_end_timeout
            .filter(is_finite)
            .map(|limit| Box::new(EndToEndDeadline::new(&self.inner.sleep, limit)));
        let observer = self.observe(&parts)?;
        let Success {
            mut head,
            mut body,
            target,
            retries_taken,
        } = {
            let attempts =
                pin!(self.run_with_timeouts(&mut parts, &observer, end_to_end.as_deref_mut()));
            let mut result = observer.span.in_scope(attempts).await;
            // A middleware may have built the error.
            if let Err(error) = &mut result
                && observer.log.is_token_request()
            {
                error.hide_text();
            }
            result.inspect_err(|error| {
                observer.log.failed(error);
                observer.span.fail(error);
            })?
        };
        observer.span.returned();
        if let ReplyBody::Streaming(chunks) = &mut body {
            chunks.set_end_to_end_deadline(end_to_end);
        }
        if parts.options.lenient_responses == Some(true) {
            head.extensions.insert(crate::call::LenientResponse);
        }
        let max_response_bytes = self.inner.config.max_response_bytes.unwrap_or(usize::MAX);
        if let Some(limit) = self.inner.config.max_event_bytes {
            head.extensions.insert(MaxEventSize(limit));
        }
        let listing = parts
            .scheme
            .map(|scheme| Box::new(crate::pagination::Listing::new(self, parts, scheme)));
        Ok(RawReply {
            target,
            retries_taken,
            head,
            body,
            span: observer.span,
            max_response_bytes,
            listing,
        })
    }

    async fn run_with_timeouts(
        &self,
        parts: &mut RequestParts,
        observer: &Observer,
        end_to_end: Option<&mut EndToEndDeadline>,
    ) -> Result<Success, CallError> {
        let total_timeout = parts.options.total_timeout.filter(is_finite);
        let end_to_end_at = end_to_end
            .as_ref()
            .and_then(|deadline| deadline.expires_at());
        let body = parts.take_body().map(PreparedBody::new).transpose()?;
        let may_retry =
            !parts.non_idempotent && body.as_ref().is_none_or(PreparedBody::is_replayable);
        let mut partial = None;
        let result = {
            let attempts =
                pin!(self.run_attempts(parts, body, end_to_end_at, &mut partial, observer));
            let total_error = |limit| CallError::total_timeout(&self.host(), limit);
            let end_error = |limit| CallError::end_to_end_timeout(&self.host(), limit);
            match (end_to_end, total_timeout) {
                (Some(deadline), Some(total)) if total < deadline.limit() => {
                    let end = deadline.limit();
                    deadline
                        .race(with_deadline(attempts, &self.inner.sleep, total))
                        .await
                        .map_err(|_| end_error(end))
                        .and_then(|result| result.map_err(|_| total_error(total)))
                }
                (Some(deadline), _) => {
                    let end = deadline.limit();
                    deadline.race(attempts).await.map_err(|_| end_error(end))
                }
                (None, Some(total)) => with_deadline(attempts, &self.inner.sleep, total)
                    .await
                    .map_err(|_| total_error(total)),
                (None, None) => return attempts.await,
            }
        };
        result.unwrap_or_else(|timeout| {
            let timeout = timeout.retryable_if(may_retry);
            Err(match partial {
                Some(PartialResponse::Success(headers)) => body_error_context(&headers)(timeout),
                Some(PartialResponse::ErrorStatus(error)) => error,
                None => timeout,
            })
        })
    }

    async fn run_attempts(
        &self,
        parts: &mut RequestParts,
        mut body: Option<PreparedBody>,
        end_to_end_at: Option<Instant>,
        partial_response: &mut Option<PartialResponse>,
        observer: &Observer,
    ) -> Result<Success, CallError> {
        let timeout = parts.options.timeout.unwrap_or(Self::DEFAULT_TIMEOUT);
        let options = &parts.options;
        if let Some(bytes) = body.as_ref().and_then(PreparedBody::bytes) {
            observer.log.request_body(bytes);
        }
        let mut call = CallContext {
            middleware: self.middleware_for(parts),
            timeout,
            read_timeout: read_timeout(parts),
            max_retries: options.max_retries.unwrap_or(Self::DEFAULT_MAX_RETRIES),
            expires_at: options
                .total_timeout
                .filter(is_finite)
                .and_then(|limit| Instant::now().checked_add(limit))
                .into_iter()
                .chain(end_to_end_at)
                .min(),
            max_response_bytes: self.inner.config.max_response_bytes.unwrap_or(usize::MAX),
            is_streamed: parts.streaming.is_some(),
            is_replayable: body.as_ref().is_none_or(PreparedBody::is_replayable),
            non_idempotent: parts.non_idempotent,
            partial_response,
            observer,
        };
        let mut retries_taken: u32 = 0;
        // A request that gets a 401 is resent once with a new token.
        let mut saw_unauthorized = false;

        loop {
            let mut outgoing = self.build_request(parts, body.as_mut(), timeout, retries_taken)?;
            if outgoing.is_cross_origin {
                observer.log.leaving_origin(&outgoing.url);
            }
            observer
                .span
                .attempting(&mut outgoing.headers, &outgoing.removed);
            // The deadline also covers redirects and buffering the body.
            let mut deadline = Deadline::new(&self.inner.sleep, timeout);
            let authorized = self.authorize(&mut outgoing, &mut deadline).await;
            let lease = authorized
                .map_err(|error| CallError::from(error).retryable_if(call.is_replayable))?;
            let outcome = self
                .send_attempt(outgoing, parts, retries_taken, &mut call, &mut deadline)
                .await;
            if let Ok((_, attempt)) = &outcome {
                let head = attempt.head();
                observer.span.answered(head.status, &head.headers);
            }
            match outcome {
                Ok((target, Attempt::Stream(head, body))) => {
                    let (head, body) = self.streamed_reply(head, body, &call);
                    return Ok(Success {
                        head,
                        body,
                        target,
                        retries_taken,
                    });
                }
                Ok((target, Attempt::Complete(mut head, bytes))) => {
                    mark_may_retry(&mut head, &call);
                    observer.log.response_body(&bytes);
                    return Ok(Success {
                        head,
                        body: ReplyBody::Buffered(bytes),
                        target,
                        retries_taken,
                    });
                }
                Ok((target, Attempt::ErrorStatus(head, body))) => {
                    if !saw_unauthorized && let Some(lease) = &lease {
                        saw_unauthorized = head.status == http::StatusCode::UNAUTHORIZED;
                        let resends = self.refuse_token(&head, lease, &call);
                        if resends {
                            let retry = call.retry(retries_taken, Duration::ZERO);
                            observer.log.retrying_response(&head, retry);
                            continue;
                        }
                    }
                    let response = (target, head, body);
                    self.wait_after_status(response, retries_taken, &mut call, &mut deadline)
                        .await?;
                }
                Err(AttemptError::Request(error)) => return Err(error.into()),
                Err(AttemptError::Final(error)) => {
                    let safe_to_retry = !call.non_idempotent
                        || error.status() == Some(http::StatusCode::TOO_MANY_REQUESTS);
                    return Err(error.retryable_if(safe_to_retry && call.is_replayable));
                }
                Err(AttemptError::Failed(error)) => {
                    // The request body's error is more specific than the transport's, so it is
                    // returned instead. If no connection was made, the body's error came from an
                    // earlier attempt and is ignored. A body that is sent only once has no earlier
                    // attempt.
                    if !(error.is_connect() && call.is_replayable)
                        && let Some(aborted) = body.as_ref().and_then(PreparedBody::failure)
                    {
                        return Err(aborted.into());
                    }
                    self.wait_after_failure(error, retries_taken, &call).await?;
                }
            }
            retries_taken += 1;
        }
    }

    fn middleware_for(&self, parts: &RequestParts) -> Arc<[SharedMiddleware]> {
        let client = &self.inner.config.middleware;
        if parts.options.middleware.is_empty() {
            return Arc::clone(client);
        }
        client
            .iter()
            .chain(&parts.options.middleware)
            .cloned()
            .collect()
    }

    fn attempt_options(&self, retries_taken: u32, call: &CallContext<'_>) -> AttemptOptions {
        AttemptOptions {
            timeout: (!call.is_streamed)
                .then_some(call.timeout)
                .filter(is_finite),
            read_timeout: call
                .is_streamed
                .then_some(call.read_timeout)
                .filter(is_finite),
            connect_timeout: Some(self.inner.config.connect_timeout()).filter(is_finite),
            expect_stream: call.is_streamed,
            retries_taken,
            max_retries: if call.is_replayable {
                call.max_retries
            } else {
                0
            },
            ..AttemptOptions::default()
        }
    }

    /// Sends one attempt. Without middleware or a platform, it goes straight to the transport,
    /// which saves about 30 allocations.
    async fn send_attempt(
        &self,
        outgoing: Outgoing,
        parts: &RequestParts,
        retries_taken: u32,
        call: &mut CallContext<'_>,
        deadline: &mut Deadline,
    ) -> Result<(Arc<Target>, Attempt), AttemptError> {
        let options = self.attempt_options(retries_taken, call);
        if call.middleware.is_empty() && !self.targets_platform(&outgoing) {
            return attempt(&self.inner.http, outgoing, &options, call, deadline).await;
        }
        // No per-attempt timeout covers the middleware's own code. `Sender::send` limits each
        // request that a middleware sends, and the deadline below limits reading a body that a
        // middleware created.
        let (target, head, body) = Box::pin(self.through_middleware(
            Arc::clone(&call.middleware),
            outgoing,
            parts,
            options,
            call.observer.clone(),
            call.timeout,
        ))
        .await?;
        *deadline = Deadline::new(&self.inner.sleep, call.timeout);
        let attempt = read(|| target.host.clone(), head, body, call, deadline).await?;
        Ok((target, attempt))
    }

    fn streamed_reply(
        &self,
        mut head: http::response::Parts,
        body: Body,
        call: &CallContext<'_>,
    ) -> (http::response::Parts, ReplyBody) {
        mark_may_retry(&mut head, call);
        let chunks = match head.extensions.remove() {
            Some(HasReadTimeout) => BodyChunks::unlimited(body),
            None => BodyChunks::new(body, self.inner.sleep.clone(), call.read_timeout),
        };
        (head, ReplyBody::Streaming(chunks))
    }

    /// Waits before the retry after an error response, or returns the error if there is no retry.
    async fn wait_after_status(
        &self,
        (target, head, body): (Arc<Target>, http::response::Parts, Body),
        retries_taken: u32,
        call: &mut CallContext<'_>,
        deadline: &mut Deadline,
    ) -> Result<(), CallError> {
        let wait = server_delay(&head.headers).unwrap_or_else(|| self.backoff(retries_taken));
        if call.may_retry(&head) && call.allows_retry(retries_taken, wait) {
            let retry = call.retry(retries_taken, wait);
            call.observer.log.retrying_response(&head, retry);
            self.wait_and_drain(wait, body).await;
            return Ok(());
        }
        Err(self.status_error(target, head, body, call, deadline).await)
    }

    /// Waits before the retry after a failed attempt, or returns the error if there is no retry.
    async fn wait_after_failure(
        &self,
        failure: CallError,
        retries_taken: u32,
        call: &CallContext<'_>,
    ) -> Result<(), CallError> {
        let may_retry = failure.is_retryable() && (!call.non_idempotent || failure.is_unsent());
        let wait = self.backoff(retries_taken);
        if may_retry && call.allows_retry(retries_taken, wait) {
            let retry = call.retry(retries_taken, wait);
            call.observer.log.retrying_failure(&failure, retry);
            self.inner.sleep.sleep(wait).await;
            return Ok(());
        }
        Err(failure.with_retryable(may_retry && call.is_replayable))
    }

    /// Builds the error for a response that is not retried. If reading the body times out or
    /// fails, the error has an empty body.
    async fn status_error(
        &self,
        target: Arc<Target>,
        head: http::response::Parts,
        body: Body,
        call: &mut CallContext<'_>,
        deadline: &mut Deadline,
    ) -> CallError {
        call.set_partial_error(&target, &head);
        let reading = pin!(self.read_error_body(body, call.error_body_timeout()));
        let raw_body = match deadline.race(reading).await {
            Ok(Some(bytes)) => lossy_string(bytes),
            Ok(None) | Err(DeadlinePassed) => String::new(),
        };
        call.observer.log.response_body(raw_body.as_bytes());
        call.api_error(target, head, raw_body)
    }

    /// Creates the call's `Observer`, which holds its log and its span. For a method generated from
    /// the API spec, it also runs `custom::check` and starts the span. Other calls, and those of a
    /// client for token requests, have no span.
    fn observe(&self, parts: &RequestParts) -> Result<Observer, RequestError> {
        let conversation_id = parts.options.conversation_id.as_deref();
        let log = CallLog::new(
            parts.operation.map(|operation| operation.name),
            conversation_id,
            !self.inner.config.hides_bodies,
        );
        let Some(operation) = parts.operation else {
            return Ok(Observer {
                span: CallSpan::default(),
                log,
            });
        };
        let bytes = match &parts.body {
            Some(RequestBody::Bytes { bytes, .. }) => bytes,
            _ => &[][..],
        };
        let request = crate::telemetry::Request {
            operation,
            method: &parts.method,
            path: &parts.path,
            headers: &|| {
                self.build_request(parts, None, self.inner.config.timeout(), 0)
                    .map(|request| request.headers)
                    .unwrap_or_default()
            },
            bytes,
            parsed: std::cell::OnceCell::new(),
            warned: &self.inner.warned,
            event_stream: matches!(parts.streaming, Some(StreamKind::Sse)),
            conversation_id,
            batch_size: parts.batch_size,
        };
        super::custom::check(&request, chosen_timeout(&parts.options))?;
        let span = if log.is_token_request() {
            CallSpan::default()
        } else {
            CallSpan::start(&self.inner.tracer, &request)
        };
        parts.deprecations.warn(&self.inner.warned);
        Ok(Observer { span, log })
    }

    /// Returns the host of the base URL.
    fn host(&self) -> String {
        url::Url::parse(&self.inner.base_url).map_or_else(|_| String::new(), |url| host_of(&url))
    }
}

/// Returns the longest wait for more data from a streamed body.
fn read_timeout(parts: &RequestParts) -> Duration {
    let default = match parts.streaming {
        Some(StreamKind::Sse | StreamKind::Jsonl) => Duration::from_secs(300),
        _ => Client::DEFAULT_TIMEOUT,
    };
    let options = &parts.options;
    options.read_timeout.or(options.timeout).unwrap_or(default)
}

/// Returns the per-attempt timeout if the caller set one, or else the shorter of the total and
/// end-to-end timeouts, if it is not longer than `Client::DEFAULT_TIMEOUT`.
pub(super) fn chosen_timeout(options: &RequestOptions) -> Option<Duration> {
    let total = options
        .total_timeout
        .into_iter()
        .chain(options.end_to_end_timeout)
        .min();
    options
        .timeout
        .or(total.filter(|total| *total <= Client::DEFAULT_TIMEOUT))
}

/// Returns `true` if the API may have already processed the request: it was redirected, or a
/// middleware had already sent it and got neither a 4xx status nor a failure to connect. Call it
/// only for a 4xx response.
pub(super) fn may_be_applied(head: &http::response::Parts) -> bool {
    head.extensions
        .get::<Sent>()
        .is_some_and(|sent| sent.may_be_applied)
}

/// Records whether an error in the body of this successful response may count as retryable.
fn mark_may_retry(head: &mut http::response::Parts, call: &CallContext<'_>) {
    let may_retry =
        retry_directive(&head.headers) != Some(false) && !call.non_idempotent && call.is_replayable;
    if let Some(sent) = head.extensions.get_mut::<Sent>() {
        sent.may_retry = may_retry;
    }
}
