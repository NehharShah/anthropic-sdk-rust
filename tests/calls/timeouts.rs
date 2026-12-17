// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Limits of the time that a call may take.

use super::*;
use anthropic::error::{ApiErrorKind, BodyError};

#[tokio::test(start_paused = true)]
async fn total_timeout_ends_a_call_that_each_attempt_has_time_for() {
    let limit = Duration::from_millis(50);
    for on_client in [false, true] {
        let (client, mock) = on_the_clock(if on_client {
            builder().total_timeout(limit)
        } else {
            builder()
        });
        mock.push_stall();
        let call = client.get::<()>("/x");
        let error = if on_client {
            call
        } else {
            call.total_timeout(limit)
        }
        .await
        .expect_err("out of time");
        assert!(error.is_timeout(), "{error:?}");
        assert!(
            error.to_string().ends_with("after 50ms in total"),
            "{error}"
        );
        assert!(
            matches!(&error, CallError::Timeout(error) if error.host() == Some("api.test")),
            "{error:?}"
        );
        assert_eq!(mock.requests().len(), 1);
    }
}

#[tokio::test]
async fn a_total_timeout_of_a_one_shot_body_is_not_retryable() {
    let (client, mock) = on_the_clock(builder());
    for (body, retryable) in [
        (Body::from("a"), true),
        (
            Body::from_stream(stream::iter([Ok::<_, std::io::Error>("a")])),
            false,
        ),
    ] {
        mock.push_stall();
        let call = client.post::<()>("/x").body("text/plain", body);
        let error = call
            .total_timeout(Duration::from_millis(20))
            .await
            .expect_err("out of time");
        assert_eq!(error.is_retryable(), retryable, "{error:?}");
    }
}

#[test]
fn a_disabled_timeout_prints_as_unlimited() {
    let shown = format!("{:?}", RequestOptions::new().timeout(None));
    assert!(shown.contains("timeout: Some(unlimited)"), "{shown}");
}

#[tokio::test]
async fn a_retry_that_total_timeout_leaves_no_time_for_is_not_waited_for() {
    for (limit, attempts) in [(30, 1), (90, 2)] {
        let (client, mock, sleep) = mocked(builder());
        mock.push_response(response(429, &[("retry-after", "60")], "{}"))
            .push_json(200, "1");
        let result = client
            .get::<u32>("/x")
            .total_timeout(Duration::from_secs(limit))
            .await;
        assert_eq!(mock.requests().len(), attempts);
        assert_eq!(sleep.sleeps().len(), attempts - 1);
        match result {
            Ok(_) => assert_eq!(attempts, 2),
            Err(error) => assert!(
                matches!(&error, CallError::Api(api) if api.kind() == ApiErrorKind::RateLimit),
                "{error:?}"
            ),
        }
    }
    let (client, mock, sleep) = mocked(builder());
    mock.push_error(TransportError::connect("refused"));
    let error = client
        .get::<u32>("/x")
        .total_timeout(Duration::from_millis(1))
        .await
        .expect_err("no time to retry");
    assert!(error.is_connect() && sleep.sleeps().is_empty(), "{error:?}");

    let (client, mock, _) = mocked(builder().initial_retry_delay(Duration::ZERO));
    mock.push_json(500, "{}");
    let out_of_time = client.get::<u32>("/x").total_timeout(Duration::ZERO).await;
    assert!(
        matches!(out_of_time, Err(CallError::Api(_))),
        "{out_of_time:?}"
    );
}

#[tokio::test]
async fn a_retry_that_end_to_end_timeout_leaves_no_time_for_is_not_waited_for() {
    for (limit, attempts) in [(30, 1), (90, 2)] {
        let (client, mock, sleep) = mocked(builder());
        mock.push_response(response(429, &[("retry-after", "60")], "{}"))
            .push_json(200, "1");
        let result = client
            .get::<u32>("/x")
            .end_to_end_timeout(Duration::from_secs(limit))
            .await;
        assert_eq!(mock.requests().len(), attempts);
        assert_eq!(sleep.sleeps().len(), attempts - 1);
        if attempts == 2 {
            assert_eq!(result.unwrap(), 1);
        } else {
            assert!(
                matches!(result, Err(CallError::Api(api)) if api.kind() == ApiErrorKind::RateLimit)
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn total_timeout_keeps_a_status_whose_body_is_late() {
    let (client, mock) = on_the_clock(builder());
    let silent = stream::pending::<Result<&str, std::io::Error>>();
    mock.push_response(response(400, &[], Body::from_stream(silent)));
    let call = client
        .get::<()>("/x")
        .total_timeout(Duration::from_millis(20));
    let error = call.await.expect_err("a 400");
    assert_eq!(error.status(), Some(http::StatusCode::BAD_REQUEST));
}

#[tokio::test(start_paused = true)]
async fn total_timeout_keeps_the_retry_hint_of_a_success_whose_body_is_late() {
    let silent = || Body::from_stream(stream::pending::<Result<&str, std::io::Error>>());
    let (client, mock) = on_the_clock(builder().total_timeout(Duration::from_secs(9)));
    mock.push_response(response(200, &[("x-should-retry", "false")], silent()));
    let error = client.get::<()>("/x").await.expect_err("out of time");
    assert!(error.is_timeout() && !error.is_retryable(), "{error:?}");
}

#[tokio::test(start_paused = true)]
async fn total_timeout_keeps_the_request_id_of_the_response_being_read() {
    let silent = || Body::from_stream(stream::pending::<Result<&str, std::io::Error>>());
    let (client, mock) = on_the_clock(builder().total_timeout(Duration::from_secs(9)));
    mock.push_response(response(200, &[("request-id", "req_1")], silent()));
    let error = client.get::<()>("/x").await.expect_err("out of time");
    assert_eq!(error.request_id(), Some("req_1"), "{error:?}");

    mock.push_response(response(200, &[("request-id", "req_2")], silent()))
        .push_stall();
    let call = client.get::<()>("/x").timeout(Duration::from_secs(5));
    let error = call.await.expect_err("out of time");
    assert!(error.to_string().ends_with("in total"), "{error}");
    assert_eq!(error.request_id(), None, "that of an earlier attempt");
}

#[tokio::test(start_paused = true)]
async fn total_timeout_ends_when_a_stream_starts() {
    let (client, mock) = on_the_clock(builder());
    let late = stream::once(tokio::time::sleep(Duration::from_millis(60)))
        .map(|()| Ok::<_, std::io::Error>("late"));
    mock.push_response(response(200, &[], Body::from_stream(late)));
    let download: ByteStream = client
        .get("/x")
        .total_timeout(Duration::from_millis(20))
        .await
        .expect("started");
    assert_eq!(download.text().await.expect("all of it"), "late");
}

#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_covers_the_wait_for_headers() {
    let (client, mock) = on_the_clock(builder());
    mock.push_stall();
    let error = client
        .get::<()>("/x")
        .end_to_end_timeout(Duration::from_secs(20))
        .await
        .expect_err("out of time");
    assert!(error.is_timeout(), "{error:?}");
    assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_zero_end_to_end_timeout_does_not_send_a_request() {
    let (client, mock) = on_the_clock(builder());
    let error = client
        .get::<()>("/x")
        .end_to_end_timeout(Duration::ZERO)
        .await
        .expect_err("out of time");
    assert!(error.is_timeout(), "{error:?}");
    assert!(mock.requests().is_empty());
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_includes_retries_and_continuously_arriving_chunks() {
    let (client, mock) = on_the_clock(builder());
    mock.push_response(response(429, &[("retry-after-ms", "25")], "{}"))
        .push_handler(|_, _| async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let chunks = stream::iter(["a", "b", "c"]).then(|chunk| async move {
                tokio::time::sleep(Duration::from_millis(10)).await;
                Ok::<_, std::io::Error>(chunk)
            });
            Ok(response(
                200,
                &[("request-id", "req_final")],
                Body::from_stream(chunks),
            ))
        });
    let start = tokio::time::Instant::now();
    let mut download: ByteStream = client
        .get("/x")
        .read_timeout(Duration::from_millis(15))
        .end_to_end_timeout(Duration::from_millis(50))
        .await
        .expect("started");
    assert_eq!(download.try_next().await.unwrap().unwrap(), "a");
    let error = download.try_next().await.expect_err("out of time");
    assert!(matches!(&error, BodyError::Timeout(error) if error.request_id() == Some("req_final")));
    assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
    assert_eq!(
        tokio::time::Instant::now() - start,
        Duration::from_millis(50)
    );
    assert!(download.try_next().await.unwrap().is_none());
    assert_eq!(mock.requests().len(), 2);
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_keeps_running_on_a_raw_response_that_is_not_polled() {
    let (client, mock) = on_the_clock(builder());
    mock.push_response(response(200, &[("request-id", "req_raw")], "ready"));
    let raw = client
        .get::<String>("/x")
        .end_to_end_timeout(Duration::from_millis(10))
        .raw()
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let error = raw.bytes().await.expect_err("out of time");
    assert!(matches!(&error, BodyError::Timeout(error) if error.request_id() == Some("req_raw")));
    assert_eq!(mock.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn shorter_total_and_read_timeouts_still_apply() {
    let (client, mock) = on_the_clock(builder().end_to_end_timeout(Duration::from_secs(100)));
    mock.push_stall();
    let error = client
        .get::<()>("/x")
        .total_timeout(Duration::from_secs(10))
        .await
        .expect_err("out of time");
    assert!(error.to_string().ends_with("after 10s in total"), "{error}");
    mock.push_response(response(
        200,
        &[],
        Body::from_stream(stream::pending::<Result<&str, std::io::Error>>()),
    ));
    let download: ByteStream = client
        .get("/x")
        .read_timeout(Duration::from_secs(10))
        .await
        .unwrap();
    let error = download.bytes().await.expect_err("no data");
    assert!(error.to_string().contains("read_timeout"), "{error}");
}

#[tokio::test(start_paused = true)]
async fn the_end_to_end_timeout_does_not_stop_with_a_shorter_total_timeout() {
    let (client, mock) = on_the_clock(builder());
    let late = stream::once(tokio::time::sleep(Duration::from_secs(60)))
        .map(|()| Ok::<_, std::io::Error>("late"));
    mock.push_response(response(200, &[], Body::from_stream(late)));
    let download: ByteStream = client
        .get("/x")
        .total_timeout(Duration::from_secs(10))
        .end_to_end_timeout(Duration::from_secs(20))
        .await
        .unwrap();
    let error = download.bytes().await.expect_err("out of time");
    assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
}

#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_can_be_overridden_or_disabled() {
    let (client, mock) = on_the_clock(builder().end_to_end_timeout(Duration::from_secs(5)));
    for limit in [None, Some(Duration::MAX), Some(Duration::from_secs(50))] {
        let late = stream::once(tokio::time::sleep(Duration::from_secs(25)))
            .map(|()| Ok::<_, std::io::Error>("late"));
        mock.push_response(response(200, &[], Body::from_stream(late)));
        let options = RequestOptions::new().end_to_end_timeout(limit);
        let download: ByteStream = client.get("/x").options(&options).await.unwrap();
        assert_eq!(download.text().await.unwrap(), "late");
    }
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_limits_buffered_events_and_lines() {
    let (client, mock) = on_the_clock(builder().end_to_end_timeout(Duration::from_millis(10)));
    mock.push_response(response(
        200,
        &[("content-type", "text/event-stream")],
        event("example", "1") + &event("example", "2"),
    ));
    let mut events: EventStream<u32> = client.get("/x").await.unwrap();
    assert_eq!(events.try_next().await.unwrap(), Some(1));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(matches!(
        events.try_next().await,
        Err(anthropic::StreamError::Timeout(_))
    ));
    assert!(events.try_next().await.unwrap().is_none());

    mock.push_response(response(200, &[], "1\n2\n"));
    let mut lines: JsonlStream<u32> = client.get("/x").await.unwrap();
    assert_eq!(lines.try_next().await.unwrap(), Some(1));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(matches!(
        lines.try_next().await,
        Err(anthropic::StreamError::Timeout(_))
    ));
    assert!(lines.try_next().await.unwrap().is_none());
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn an_end_to_end_timeout_also_limits_buffered_async_reader_bytes() {
    use tokio::io::AsyncReadExt;
    let (client, mock) = on_the_clock(builder().end_to_end_timeout(Duration::from_millis(10)));
    mock.push_response(response(200, &[], "ab"));
    let download: ByteStream = client.get("/x").await.unwrap();
    let mut reader = download.into_async_read();
    assert_eq!(reader.read_u8().await.unwrap(), b'a');
    tokio::time::sleep(Duration::from_millis(20)).await;
    let error = reader.read_u8().await.expect_err("out of time");
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
}

#[tokio::test]
async fn an_end_to_end_timeout_with_an_instant_timer_allows_ready_work() {
    let (client, mock, sleep) = mocked(builder());
    let limit = Duration::from_secs(120);
    mock.push_json(200, "1");
    assert_eq!(
        client
            .get::<u32>("/x")
            .end_to_end_timeout(limit)
            .await
            .unwrap(),
        1
    );
    mock.push_response(response(200, &[], "ready"));
    let body: ByteStream = client.get("/x").end_to_end_timeout(limit).await.unwrap();
    assert_eq!(body.text().await.unwrap(), "ready");
    assert!(sleep.sleeps().is_empty());

    mock.push_stall();
    let error = client
        .get::<u32>("/x")
        .timeout(None)
        .end_to_end_timeout(limit)
        .await
        .unwrap_err();
    assert!(error.is_timeout());
    assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
    assert_eq!(mock.requests().len(), 3);
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn the_timeout_error_identifies_the_deadline_that_expired() {
    let (client, mock) = on_the_clock(builder());
    for end_to_end in [false, true] {
        mock.push_handler(|_, _| async {
            tokio::time::sleep(Duration::from_millis(12)).await;
            Ok(response(200, &[], "1"))
        });
        let mut call = client
            .get::<u32>("/x")
            .total_timeout(Duration::from_millis(10))
            .end_to_end_timeout(end_to_end.then_some(Duration::from_millis(20)))
            .send();
        assert!((&mut call).now_or_never().is_none());
        tokio::time::sleep(Duration::from_millis(25)).await;
        let result = call.await;
        if end_to_end {
            let error = result.expect_err("the end-to-end deadline elapsed");
            assert!(error.is_timeout());
            assert!(
                error.to_string().contains("20ms (end_to_end_timeout)"),
                "{error}"
            );
        } else {
            assert_eq!(result.unwrap(), 1);
        }
    }
}

#[test]
fn a_stream_can_start_reading_after_the_request_runtime_shuts_down() {
    let (client, mock) = on_the_clock(builder());
    mock.push_handler(|_, _| async {
        tokio::task::yield_now().await;
        Ok(response(200, &[], "ready"))
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let body: ByteStream = runtime.block_on(async {
        client
            .get("/x")
            .end_to_end_timeout(Duration::from_secs(60))
            .await
            .unwrap()
    });
    drop(runtime);
    let reader = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    assert_eq!(reader.block_on(body.text()).unwrap(), "ready");
}

#[test]
fn a_stream_does_not_need_the_requests_runtime_to_wake_its_deadline() {
    let (client, mock) = on_the_clock(builder());
    mock.push_handler(|_, _| async {
        tokio::task::yield_now().await;
        Ok(response(
            200,
            &[],
            Body::from_stream(stream::pending::<Result<&str, std::io::Error>>()),
        ))
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let mut body: ByteStream = runtime.block_on(async {
        client
            .get("/x")
            .end_to_end_timeout(Duration::from_millis(200))
            .read_timeout(None)
            .await
            .unwrap()
    });
    let reader = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    reader.block_on(async {
        tokio::select! {
            biased;
            () = tokio::time::sleep(Duration::from_secs(3)) => panic!("the deadline did not wake the reader"),
            result = body.try_next() => {
                let error = result.expect_err("out of time");
                assert!(matches!(error, BodyError::Timeout(_)));
                assert!(error.to_string().contains("end_to_end_timeout"), "{error}");
            }
        }
    });
    drop(runtime);
}

#[tokio::test]
async fn an_end_to_end_timeout_does_not_return_a_chunk_after_a_slow_poll() {
    let (client, mock) = on_the_clock(builder());
    mock.push_response(response(
        200,
        &[],
        Body::from_stream(stream::once(async {
            std::thread::sleep(Duration::from_millis(1100));
            Ok::<_, std::io::Error>("late")
        })),
    ));
    let mut body: ByteStream = client
        .get("/x")
        .end_to_end_timeout(Duration::from_secs(1))
        .await
        .unwrap();
    let error = body.try_next().await.expect_err("out of time");
    assert!(matches!(error, BodyError::Timeout(_)));
    assert!(body.try_next().await.unwrap().is_none());
}

#[tokio::test]
async fn the_longest_durations_mean_no_limit() {
    let (client, mock) = on_the_clock(builder());
    mock.push_handler(|_, _| async {
        tokio::task::yield_now().await;
        Ok(response(200, &[], "1"))
    });
    let call = client
        .get::<u32>("/x")
        .timeout(Duration::MAX)
        .total_timeout(Duration::MAX)
        .read_timeout(Duration::MAX);
    assert_eq!(call.await.expect("an answer"), 1);
}

#[tokio::test(start_paused = true)]
async fn read_timeout_limits_the_silence_of_one_stream() {
    let (client, mock) = on_the_clock(builder());
    let silent = stream::iter([Ok::<_, std::io::Error>("a")]).chain(stream::pending());
    mock.push_response(response(200, &[], Body::from_stream(silent)));
    let limit = Duration::from_millis(20);
    let download: ByteStream = client.get("/x").read_timeout(limit).await.expect("started");
    assert_eq!(mock.last_request().options.read_timeout, Some(limit));
    assert!(matches!(download.bytes().await, Err(BodyError::Timeout(_))));
}

/// A body that has arrived, and that a connection hands over one chunk a turn.
#[cfg(feature = "rt-tokio")]
fn arrived(chunks: [&'static str; 2]) -> Body {
    Body::from_stream(stream::iter(chunks).then(|chunk| async move {
        tokio::task::yield_now().await;
        Ok::<_, std::io::Error>(chunk)
    }))
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn a_call_that_was_not_polled_in_time_reads_what_has_arrived() {
    use anthropic::middleware::from_fn;

    let (client, mock) = on_the_clock(builder().timeout(Duration::from_secs(30)));
    let plain = client.post::<u32>("/x");
    let passes_on = from_fn(|request, next| next.run(request));
    let layered = client.post::<u32>("/x").middleware(passes_on);
    for call in [plain, layered] {
        mock.push_handler(|_, _| async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            Ok(response(200, &[], arrived(["1", "2"])))
        });
        let mut call = call.max_retries(0).send();
        assert!((&mut call).now_or_never().is_none());
        tokio::time::sleep(Duration::from_secs(40)).await;
        assert_eq!(call.await.expect("the answer"), 12);
    }

    for (total, waits) in [(None, 1), (Some(Duration::from_secs(30)), 0)] {
        let silent = stream::pending::<Result<&str, std::io::Error>>();
        mock.push_response(response(200, &[], Body::from_stream(silent)));
        let call = client.post::<u32>("/x").max_retries(0);
        let mut call = call.total_timeout(total).send();
        assert!((&mut call).now_or_never().is_none());
        tokio::time::sleep(Duration::from_secs(40)).await;
        let waiting = tokio::time::Instant::now();
        assert!(call.await.expect_err("no body").is_timeout());
        assert_eq!(waiting.elapsed(), Duration::from_secs(waits));
    }
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn a_call_without_a_response_gets_no_extra_time() {
    let (client, mock) = on_the_clock(builder().timeout(Duration::from_secs(30)));
    mock.push_stall();
    let mut call = client.post::<u32>("/x").max_retries(0).send();
    assert!((&mut call).now_or_never().is_none());
    tokio::time::sleep(Duration::from_secs(40)).await;
    let failed = call.now_or_never().expect("at once");
    assert!(failed.expect_err("no answer").is_timeout());
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn a_stream_that_was_not_polled_in_time_reads_what_has_arrived() {
    let (client, mock) = on_the_clock(builder().read_timeout(Duration::from_secs(30)));
    let late = stream::once(tokio::time::sleep(Duration::from_secs(1)))
        .flat_map(|()| arrived(["1", "2"]).into_stream());
    mock.push_response(response(200, &[], Body::from_stream(late)));
    let mut download: ByteStream = client.get("/x").await.expect("started");
    assert!(download.try_next().now_or_never().is_none());
    tokio::time::sleep(Duration::from_secs(40)).await;
    assert_eq!(download.text().await.expect("all of it"), "12");
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn a_timer_that_is_always_late_extends_a_timeout_twice_at_most() {
    let mock = MockHttpClient::new();
    let late = |time| tokio::time::sleep(time + Duration::from_secs(2));
    let client = builder()
        .http_client(mock.clone())
        .async_sleep(sleep_fn(late));
    let silent = stream::pending::<Result<&str, std::io::Error>>();
    mock.push_response(response(200, &[], Body::from_stream(silent)));
    let call = client.build().expect("a client").post::<()>("/x");
    let waiting = tokio::time::Instant::now();
    let call = call.timeout(Duration::from_secs(600)).max_retries(0);
    assert!(call.await.expect_err("no body").is_timeout());
    assert_eq!(waiting.elapsed(), Duration::from_secs(602 + 3 + 3));
}
