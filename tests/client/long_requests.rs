// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Requests that could take longer than the default timeout.

use std::time::Duration;

use anthropic::{
    Client, Error,
    error::RequestError,
    types::{
        beta::messages as beta,
        messages::{MessageCreateParams, MessageParam},
    },
};
use serde_json::json;

use crate::{
    client::{builder, client, sent},
    common::{messages::MODEL, mocked::mocked},
};

fn with_max_tokens(model: &str, max_tokens: i64) -> MessageCreateParams {
    MessageCreateParams::builder()
        .model(model)
        .messages([MessageParam::user("Hi")])
        .max_tokens(max_tokens)
        .build()
}

#[track_caller]
fn assert_streaming_required<T>(result: Result<T, impl Into<anthropic::Error>>, row: &str) {
    let result: anthropic::Result<T> = result.map_err(Into::into);
    let Err(Error::Request(error)) = result else {
        panic!("{row}: sent");
    };
    assert!(
        matches!(error, RequestError::StreamingRequired { .. }),
        "{row}"
    );
    let sentence = "streaming is required for operations that may take longer than 10 minutes";
    assert!(error.to_string().starts_with(sentence), "{error}");
}

#[tokio::test]
async fn a_request_over_the_limit_of_its_model_requires_streaming() {
    let (client, mock) = client();
    for (model, limit) in [
        ("claude-opus-5-5", 21_333),
        ("anthropic.claude-opus-4-1-20250805-v1:0", 8192),
    ] {
        let create = |max_tokens| client.messages().create(with_max_tokens(model, max_tokens));
        let beta_create = |max_tokens| {
            let params = beta::MessageCreateParams::builder()
                .model(model)
                .messages([])
                .max_tokens(max_tokens)
                .build();
            client.beta().messages().create(params)
        };
        sent(&mock, create(limit)).await;
        sent(&mock, beta_create(limit)).await;
        assert_streaming_required(create(limit + 1).await, model);
        assert_streaming_required(beta_create(limit + 1).await, model);
    }
}

#[tokio::test]
async fn only_a_timeout_allows_a_long_request_without_streaming() {
    let minute = Duration::from_secs(60);
    let long = |client: &Client| client.messages().create(with_max_tokens(MODEL, 128_000));
    let (untimed, mock) = client();
    for (row, call) in [
        ("default", long(&untimed)),
        ("header", long(&untimed).header("x-team", "batch")),
        ("max_retries", long(&untimed).max_retries(0)),
        ("read_timeout", long(&untimed).read_timeout(minute)),
        ("total_timeout", long(&untimed).total_timeout(minute * 11)),
    ] {
        assert_streaming_required(call.await, row);
    }
    sent(&mock, long(&untimed).timeout(minute)).await;
    sent(&mock, long(&untimed).total_timeout(minute)).await;

    let (unlimited, _) = mocked(builder().total_timeout(None));
    assert_streaming_required(long(&unlimited).await, "total_timeout(None)");

    let (timed, mock) = mocked(builder().timeout(Client::DEFAULT_TIMEOUT));
    for client in [timed.to_builder().build().unwrap(), timed] {
        sent(&mock, long(&client)).await;
    }
}

#[tokio::test]
async fn an_end_to_end_timeout_allows_long_messages_only_within_the_default_timeout() {
    let (client, mock) = client();
    let stable = || client.messages().create(with_max_tokens(MODEL, 128_000));
    let beta = || {
        client.beta().messages().create(
            beta::MessageCreateParams::builder()
                .model(MODEL)
                .messages([])
                .max_tokens(128_000)
                .build(),
        )
    };
    let limit = Client::DEFAULT_TIMEOUT;
    sent(&mock, stable().end_to_end_timeout(limit)).await;
    sent(&mock, beta().end_to_end_timeout(limit)).await;
    for (row, timeout) in [
        ("longer than default", Some(limit + Duration::from_secs(1))),
        ("disabled", None),
        ("unlimited", Some(Duration::MAX)),
    ] {
        assert_streaming_required(stable().end_to_end_timeout(timeout).await, row);
        assert_streaming_required(beta().end_to_end_timeout(timeout).await, row);
    }
    assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
async fn a_long_request_whose_body_asks_for_a_stream_is_sent() {
    let (client, mock) = client();
    let long = |stream| {
        let params = with_max_tokens(MODEL, 128_000).extra_field("stream", stream);
        client.messages().create(params)
    };
    assert_streaming_required(long(false).raw().await, "stream: false");
    assert_eq!(sent(&mock, long(true)).await.json()["stream"], true);
}

#[tokio::test]
async fn a_long_request_is_sent_as_a_stream() {
    let (client, mock) = client();
    let params = with_max_tokens(MODEL, 128_000);
    sent(&mock, client.messages().create_stream(params)).await;
}

#[tokio::test]
async fn only_the_top_level_max_tokens_counts() {
    let (client, mock) = client();
    let params = with_max_tokens(MODEL, 1).extra_field("nested", json!({ "max_tokens": 128_000 }));
    sent(&mock, client.messages().create(params)).await;
}
