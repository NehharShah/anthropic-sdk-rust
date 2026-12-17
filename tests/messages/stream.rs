// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! `create_stream(…).accumulate()`

use anthropic::{
    StreamError,
    streaming::{AccumulateError, MessageStream},
    transport::{Body, mock::MockHttpClient},
};
use futures_util::StreamExt;
use serde_json::json;
use std::time::Duration;

use crate::messages::support::*;

async fn stream(body: impl Into<Body>) -> MessageStream {
    let mock = MockHttpClient::new();
    mock.push_response(event_stream(body));
    let call = mock.client().messages().create_stream(params());
    call.accumulate().await.unwrap()
}

#[tokio::test]
async fn the_request_names_the_helper() {
    let mock = MockHttpClient::new();
    for _ in 0..2 {
        mock.push_response(event_stream(frames(&hello())));
    }
    let client = mock.client();
    let stable = client.messages().create_stream(params()).accumulate();
    let stable = stable.header("x-team", "search").await.unwrap();
    assert_eq!(stable.final_message().await.unwrap().text(), "Hello world");
    let beta = client.beta().messages().create_stream(beta_params());
    let beta = beta.header("x-team", "search").accumulate().await.unwrap();
    assert_eq!(beta.final_message().await.unwrap().text(), "Hello world");

    for (request, resource) in mock.requests().iter().zip(["messages", "beta.messages"]) {
        assert_eq!(request.header("x-stainless-helper-method"), Some("stream"));
        assert_eq!(request.header("x-stainless-stream-helper"), Some(resource));
        assert_eq!(request.header("x-team"), Some("search"));
        assert_eq!(request.json()["stream"], true);
    }
}

#[tokio::test]
async fn a_stream_yields_its_events_and_builds_the_message() {
    let mut stream = stream(frames(&mixed())).await;
    assert_eq!(stream.request_id(), Some("req_1"));
    assert!(stream.message_so_far().is_none());
    let mut text = String::new();
    for event in mixed() {
        let received = stream.try_next().await.unwrap().unwrap();
        assert_eq!(json!(received), event);
        text.extend(received.text_delta());
        assert_eq!(stream.message_so_far().unwrap().text(), text);
    }
    assert!(stream.try_next().await.unwrap().is_none());

    // The future is `Send`.
    let message = tokio::spawn(stream.final_message()).await.unwrap().unwrap();
    assert_eq!(message.text(), "It is green");
    assert_eq!(message.request_id(), Some("req_1"));
}

#[tokio::test]
async fn the_first_error_ends_the_stream() {
    type Ending = (fn(String) -> Body, fn(&StreamError) -> bool);
    let endings: [Ending; 5] = [
        (
            |events| {
                (events + &frame(&api_error("overloaded_error", "No")) + &frame(&stop())).into()
            },
            |error| matches!(error, StreamError::Event(error) if error.message() == Some("No")),
        ),
        (
            |events| (events + "event: content_block_delta\ndata: {\n\n" + &frame(&stop())).into(),
            |error| matches!(error, StreamError::Decode(_)),
        ),
        (
            then_reset,
            |error| matches!(error, StreamError::Connection(error) if error.is_incomplete_body()),
        ),
        (
            Body::from,
            |error| matches!(error, StreamError::Connection(error) if error.is_incomplete_body()),
        ),
        // The mock does not wait, so the read times out at once.
        (then_stall, |error| matches!(error, StreamError::Timeout(_))),
    ];
    for (ending, is_expected) in endings {
        let body = || ending(frames(&hello()[..3]));
        let error = stream(body()).await.final_message().await.unwrap_err();
        assert!(is_expected(&error), "{error:?}");

        let mut read = stream(body()).await;
        let mut items: Vec<_> = read.by_ref().collect().await;
        let error = items.pop().unwrap().unwrap_err();
        assert!(is_expected(&error), "{error:?}");
        assert_eq!(items.len(), 3);
        assert_eq!(read.message_so_far().unwrap().text(), "Hello");
        let again = read.final_message().await.unwrap_err();
        assert!(is_expected(&again), "{again:?}");
        assert_eq!(again.request_id(), Some("req_1"));
    }
}

#[tokio::test]
async fn an_error_after_the_last_event_is_not_hidden() {
    let late = || frames(&hello()) + &frame(&api_error("overloaded_error", "No"));
    stream(late()).await.final_message().await.unwrap_err();

    let mut read = stream(late()).await;
    let errors = read
        .by_ref()
        .filter(|item| std::future::ready(item.is_err()));
    assert_eq!(errors.count().await, 1);
    assert_eq!(read.message_so_far().unwrap().text(), "Hello world");
    read.final_message().await.unwrap_err();
}

#[tokio::test]
async fn a_message_with_a_missing_block_is_an_error() {
    let mut events = hello();
    events.remove(1);
    let error = stream(frames(&events)).await.final_message().await;
    let error = error.unwrap_err();
    let error = error.downcast_ref::<AccumulateError>();
    assert_eq!(error, Some(&AccumulateError::OutOfOrder));
}

#[tokio::test(start_paused = true)]
async fn end_to_end_timeout_keeps_the_accumulated_message_despite_heartbeats() {
    let mock = MockHttpClient::new();
    let client = anthropic::Client::builder()
        .api_key("test-key")
        .http_client(mock.clone())
        .async_sleep(anthropic::transport::sleep_fn(tokio::time::sleep))
        .build()
        .unwrap();
    for beta in [false, true] {
        let messages = futures_util::stream::iter([frames(&hello()[..3])])
            .chain(futures_util::stream::repeat(frame(
                &json!({"type": "ping"}),
            )))
            .then(|data| async move {
                tokio::time::sleep(Duration::from_millis(5)).await;
                Ok::<_, std::io::Error>(data)
            });
        mock.push_response(event_stream(Body::from_stream(messages)));
        let limit = Duration::from_millis(20);
        let read = Duration::from_millis(10);
        let error = if beta {
            let mut stream = client
                .beta()
                .messages()
                .create_stream(beta_params())
                .end_to_end_timeout(limit)
                .read_timeout(read)
                .accumulate()
                .await
                .unwrap();
            for _ in 0..3 {
                stream.try_next().await.unwrap().unwrap();
            }
            let error = stream.try_next().await.unwrap_err();
            assert_eq!(stream.message_so_far().unwrap().text(), "Hello");
            assert!(matches!(
                stream.final_message().await,
                Err(StreamError::Timeout(_))
            ));
            error
        } else {
            let mut stream = client
                .messages()
                .create_stream(params())
                .end_to_end_timeout(limit)
                .read_timeout(read)
                .accumulate()
                .await
                .unwrap();
            for _ in 0..3 {
                stream.try_next().await.unwrap().unwrap();
            }
            let error = stream.try_next().await.unwrap_err();
            assert_eq!(stream.message_so_far().unwrap().text(), "Hello");
            assert!(matches!(
                stream.final_message().await,
                Err(StreamError::Timeout(_))
            ));
            error
        };
        assert!(
            matches!(&error, StreamError::Timeout(error) if error.request_id() == Some("req_1"))
        );
        assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
    }
    assert_eq!(mock.requests().len(), 2);
}
