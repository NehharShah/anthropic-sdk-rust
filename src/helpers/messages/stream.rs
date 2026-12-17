// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{
    fmt,
    pin::Pin,
    task::{Context, Poll, ready},
};

use futures_util::{
    StreamExt, TryStreamExt,
    stream::{FusedStream, Stream},
};

use super::accumulator::{AccumulateError, MessageAccumulator, MessageEvent};
use crate::{
    Call, CallError, StreamError, call::ResponseIds, streaming::EventStream,
    transport::TransportError, types::messages::MessageStreamEvent, wire,
};

impl<E: MessageEvent> Call<EventStream<E>> {
    /// Makes the stream build the message while you read its events.
    ///
    /// ```no_run
    /// # use anthropic::types::messages::MessageCreateParams;
    /// # async fn run(client: anthropic::Client, params: MessageCreateParams) -> anthropic::Result<()> {
    /// let mut stream = client.messages().create_stream(params).accumulate().await?;
    /// while let Some(event) = stream.try_next().await? {
    ///     if let Some(text) = event.text_delta() {
    ///         print!("{text}");
    ///     }
    /// }
    /// let message = stream.final_message().await?;
    /// println!("{:?}", message.stop_reason);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// For a long reply, prefer this to `create`, even if you need only the whole message. The call's
    /// [`timeout`](Call::timeout) covers only the wait for the response headers. After that, the
    /// [`read_timeout`](Call::read_timeout) limits each wait for data. To limit the whole reply,
    /// including streaming, use [`end_to_end_timeout`](Call::end_to_end_timeout).
    #[doc(alias = "stream")]
    pub fn accumulate(self) -> Call<MessageStream<E>> {
        self.header("x-stainless-helper-method", "stream")
            .header("x-stainless-stream-helper", E::RESOURCE)
            .with_reader(|reply| {
                Ok(MessageStream::new(EventStream::of_wire(
                    reply.into_chunks(),
                )))
            })
    }
}

/// A stream of the events of a message, which also builds the message. Dropping it cancels the
/// request.
///
/// To get one, call [`accumulate`](Call::accumulate) on a `create_stream` call.
///
/// The type parameter is the type of the events. For beta events, the type is
/// [`BetaMessageStream`](crate::streaming::BetaMessageStream).
#[must_use = "dropping it cancels the request"]
pub struct MessageStream<E: MessageEvent = MessageStreamEvent> {
    events: EventStream<E>,
    accumulator: MessageAccumulator<E>,
    // A copy of the error that ended the stream, for `final_message`.
    error: Option<StreamError>,
}

impl<E: MessageEvent> MessageStream<E> {
    /// Returns the next event, or `None` at the end.
    ///
    /// This method is cancel safe: if its future is dropped, no event is lost.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as [`EventStream::try_next`]. Also returns a
    /// [`StreamError::Connection`] if the response ends before the message is complete. Any error
    /// ends the stream.
    pub async fn try_next(&mut self) -> Result<Option<E>, StreamError> {
        TryStreamExt::try_next(self).await
    }

    /// Reads the remaining events and returns the message.
    ///
    /// # Errors
    ///
    /// Fails in the same cases as [`try_next`](Self::try_next). If `try_next` has already failed, this
    /// method returns that error again. Also fails with an [`AccumulateError`] if an event belongs to
    /// a content block that has not started.
    #[doc(alias = "get_final_message")]
    pub async fn final_message(mut self) -> Result<E::Message, StreamError> {
        while self.try_next().await?.is_some() {}
        if let Some(error) = self.error {
            return Err(error);
        }
        let message = self.accumulator.finish();
        let mut message = message.map_err(|error| CallError::other(error).in_stream())?;
        wire::set_response_ids(&mut message, || ResponseIds::of(self.events.headers()));
        Ok(message)
    }

    /// Returns the message received so far, or `None` before the first event.
    ///
    /// Use it to keep what arrived before the stream failed. The `input` of a tool call is usually
    /// empty until its `content_block_stop` event.
    #[doc(alias("current_message_snapshot", "snapshot"))]
    #[must_use]
    pub fn message_so_far(&self) -> Option<&E::Message> {
        self.accumulator.message_so_far()
    }

    /// Returns the status of the response. It can be compared with a number: `status() == 200`.
    #[must_use]
    pub fn status(&self) -> http::StatusCode {
        self.events.status()
    }

    /// Returns the headers of the response.
    #[must_use]
    pub fn headers(&self) -> &http::HeaderMap {
        self.events.headers()
    }

    /// Returns the first value of a header, if it is present and valid UTF-8. The name is a
    /// `&str` or a constant from [`header`](crate::header).
    #[must_use]
    pub fn header(&self, name: impl http::header::AsHeaderName) -> Option<&str> {
        self.events.header(name)
    }

    /// Returns the id that the API assigned to the request. Include it when you report a
    /// problem with the request.
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        self.events.request_id()
    }

    /// Returns the `anthropic-workspace-id` header of the response.
    #[doc(alias = "workspace_id")]
    #[must_use]
    pub fn request_workspace_id(&self) -> Option<&str> {
        self.events.request_workspace_id()
    }

    fn new(events: EventStream<E>) -> Self {
        events.record_reply();
        Self {
            events,
            accumulator: MessageAccumulator::new(),
            error: None,
        }
    }
}

impl<E: MessageEvent> Stream for MessageStream<E> {
    type Item = Result<E, StreamError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.error.is_some() {
            return Poll::Ready(None);
        }
        let item = match ready!(self.events.poll_next_unpin(cx)) {
            None if !self.accumulator.is_complete() => {
                let error = self.events.incomplete(AccumulateError::Incomplete);
                Some(Err(error.in_stream()))
            }
            item => item,
        };
        match &item {
            Some(Ok(event)) => self.accumulator.push(event),
            Some(Err(error)) => self.error = Some(copy(error, &self.events)),
            None => {}
        }
        Poll::Ready(item)
    }
}

impl<E: MessageEvent> FusedStream for MessageStream<E> {
    fn is_terminated(&self) -> bool {
        self.error.is_some() || (self.accumulator.is_complete() && self.events.is_terminated())
    }
}

impl<E: MessageEvent> fmt::Debug for MessageStream<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MessageStream").field(&self.events).finish()
    }
}

/// Copies an error. Timeouts and connection errors cannot be cloned, so it creates new ones.
fn copy<E>(error: &StreamError, events: &EventStream<E>) -> StreamError {
    let error = match error {
        StreamError::Event(error) => return error.clone().into(),
        StreamError::Decode(error) => return error.clone().into(),
        StreamError::Timeout(error) => {
            events.incomplete(TransportError::timeout(error.to_string()))
        }
        _ => events.incomplete("an earlier read failed"),
    };
    error.in_stream()
}
