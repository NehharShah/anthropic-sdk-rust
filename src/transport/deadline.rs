// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{
    pin::Pin,
    task::{Context, Poll, ready},
    time::Duration,
};

use futures_util::{FutureExt, StreamExt, stream};
use sync_wrapper::SyncFuture;

use super::{AsyncSleep, Body, BoxError, BoxFuture, SharedAsyncSleep};
use crate::time::Instant;

#[derive(Debug, Clone, Copy)]
pub(crate) struct DeadlinePassed;

/// A time limit shared by consecutive calls to `race`. The timer starts the first time a future
/// returns `Pending`. A future that is ready succeeds, even if the deadline has passed.
pub(crate) struct Deadline {
    sleep: SharedAsyncSleep,
    limit: Duration,
    /// Returns whether the task was polled late.
    timer: Option<BoxFuture<'static, bool>>,
    has_response: bool,
    passed: bool,
}

impl Deadline {
    pub(crate) fn new(sleep: &SharedAsyncSleep, limit: Duration) -> Self {
        Self {
            sleep: sleep.clone(),
            limit,
            timer: None,
            has_response: false,
            passed: false,
        }
    }

    pub(crate) fn limit(&self) -> Duration {
        self.limit
    }

    /// Records that the response headers have arrived. From now on, a task that is polled late
    /// gets extra time ([`grace`]) to read the body. It gets none earlier, because its request may
    /// not have been sent yet, and extra time would send it just before the retry sends it again.
    pub(crate) fn response_arrived(&mut self) {
        self.has_response = true;
    }

    /// Runs `work` until it completes or the deadline passes.
    pub(crate) async fn race<T>(
        &mut self,
        work: impl Future<Output = T>,
    ) -> Result<T, DeadlinePassed> {
        let mut work = std::pin::pin!(work);
        std::future::poll_fn(|cx| {
            if let Poll::Ready(value) = work.as_mut().poll(cx) {
                return Poll::Ready(Ok(value));
            }
            while !self.passed {
                let timer = self
                    .timer
                    .get_or_insert_with(|| Box::pin(wakes_late(self.sleep.clone(), self.limit)));
                if ready!(timer.as_mut().poll(cx)) && self.has_response {
                    *timer = Box::pin(grace(self.sleep.clone(), self.limit).map(|()| false));
                } else {
                    self.timer = None;
                    self.passed = true;
                }
            }
            Poll::Ready(Err(DeadlinePassed))
        })
        .await
    }
}

/// An absolute deadline shared by the request and its response body.
pub(crate) struct EndToEndDeadline {
    sleep: SharedAsyncSleep,
    started: Instant,
    limit: Duration,
    timer: Option<SyncFuture<BoxFuture<'static, ()>>>,
}

impl EndToEndDeadline {
    pub(crate) fn new(sleep: &SharedAsyncSleep, limit: Duration) -> Self {
        Self {
            sleep: sleep.clone(),
            started: Instant::now(),
            limit,
            timer: None,
        }
    }

    pub(crate) fn expires_at(&self) -> Option<Instant> {
        self.started.checked_add(self.limit)
    }

    pub(crate) fn limit(&self) -> Duration {
        self.limit
    }

    /// A response body may be consumed on a different runtime from the request.
    pub(crate) fn response_arrived(&mut self) {
        self.timer = None;
    }

    fn remaining(&self) -> Duration {
        self.limit.saturating_sub(self.started.elapsed())
    }

    /// Checks the deadline without arming a new timer.
    pub(crate) fn poll_expired(&mut self, cx: &mut Context<'_>) -> Poll<Duration> {
        if self.remaining().is_zero()
            || self
                .timer
                .as_mut()
                .is_some_and(|timer| Pin::new(timer).poll(cx).is_ready())
        {
            return Poll::Ready(self.limit);
        }
        Poll::Pending
    }

    /// Registers a wakeup when the work has to wait.
    pub(crate) fn poll_wait(&mut self, cx: &mut Context<'_>) -> Poll<Duration> {
        let remaining = self.remaining();
        if remaining.is_zero() {
            return Poll::Ready(self.limit);
        }
        let timer = self.timer.get_or_insert_with(|| {
            let sleep = self.sleep.clone();
            SyncFuture::new(Box::pin(async move { sleep.sleep(remaining).await }))
        });
        Pin::new(timer).poll(cx).map(|()| self.limit)
    }

    pub(crate) async fn race<T>(
        &mut self,
        work: impl Future<Output = T>,
    ) -> Result<T, DeadlinePassed> {
        let mut work = std::pin::pin!(work);
        std::future::poll_fn(|cx| {
            if self.poll_expired(cx).is_ready() {
                return Poll::Ready(Err(DeadlinePassed));
            }
            match work.as_mut().poll(cx) {
                Poll::Ready(value) if self.poll_expired(cx).is_pending() => Poll::Ready(Ok(value)),
                Poll::Ready(_) => Poll::Ready(Err(DeadlinePassed)),
                Poll::Pending => self.poll_wait(cx).map(|_| Err(DeadlinePassed)),
            }
        })
        .await
    }
}

/// Sleeps for `time`, and returns whether the task was polled late afterwards, as in `buffered`
/// while the consumer is busy.
pub(crate) async fn wakes_late(sleep: SharedAsyncSleep, time: Duration) -> bool {
    const LATE: Duration = Duration::from_millis(50);

    let start = Instant::now();
    sleep.sleep(time).await;
    start.elapsed().saturating_sub(time) >= LATE
}

/// The extra time in which a task that was polled late reads the data that arrived meanwhile: a
/// second at most, and the same again if the task is late once more.
pub(crate) async fn grace(sleep: SharedAsyncSleep, limit: Duration) {
    let time = limit.min(Duration::from_secs(1));
    if wakes_late(sleep.clone(), time).await {
        sleep.sleep(time).await;
    }
}

/// Returns a body that fails if it has to wait for data after `deadline` has passed. `fail` builds
/// the error from the body's own error, or from `None` if the deadline passed. The size hint and
/// trailers are dropped.
pub(crate) fn body_within(
    body: Body,
    mut deadline: Deadline,
    fail: impl FnOnce(Option<BoxError>) -> crate::CallError + Send + 'static,
) -> Body {
    deadline.response_arrived();
    let state = Some((body.into_stream(), deadline, fail));
    let chunks = stream::unfold(state, |state| async move {
        let (mut chunks, mut deadline, fail) = state?;
        match deadline.race(chunks.next()).await {
            Ok(Some(Ok(chunk))) => Some((Ok(chunk), Some((chunks, deadline, fail)))),
            Ok(Some(Err(error))) => Some((Err(fail(Some(error))), None)),
            Ok(None) => None,
            Err(DeadlinePassed) => Some((Err(fail(None)), None)),
        }
    });
    Body::from_stream(chunks.fuse())
}

/// Runs `work` under a [`Deadline`] of its own.
pub(crate) async fn with_deadline<T>(
    work: impl Future<Output = T>,
    sleep: &SharedAsyncSleep,
    limit: Duration,
) -> Result<T, DeadlinePassed> {
    Deadline::new(sleep, limit).race(work).await
}
