// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    task::Poll,
    time::Duration,
};

use http_body::Body as _;

use super::{
    AsyncSleep, AttemptOptions, Body, Bytes, Deadline, HttpClient, SharedAsyncSleep, client_fn,
    sleep_fn, with_deadline,
};

/// A future that is `Pending` (waking itself) for `polls` polls and
/// then ready; `polled` counts every poll it receives.
fn ready_after(polls: u32, polled: Arc<AtomicU32>) -> impl Future<Output = ()> + Send {
    let mut left = polls;
    Box::pin(std::future::poll_fn(move |cx| {
        polled.fetch_add(1, Ordering::Relaxed);
        if left == 0 {
            return Poll::Ready(());
        }
        left -= 1;
        cx.waker().wake_by_ref();
        Poll::Pending
    }))
}

fn counter() -> Arc<AtomicU32> {
    Arc::default()
}

fn count(counter: &AtomicU32) -> u32 {
    counter.load(Ordering::Relaxed)
}

/// A timer that counts how often it is started and polled, and fires after `polls`.
fn timer(polls: u32, armed: &Arc<AtomicU32>, polled: &Arc<AtomicU32>) -> SharedAsyncSleep {
    let (armed, polled) = (armed.clone(), polled.clone());
    SharedAsyncSleep::new(sleep_fn(move |_| {
        armed.fetch_add(1, Ordering::Relaxed);
        ready_after(polls, polled.clone())
    }))
}

const LIMIT: Duration = Duration::from_secs(1);

/// Polls a self-waking future to completion on this thread.
fn run<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

#[test]
fn a_transport_error_names_its_kind_and_keeps_its_cause() {
    use std::error::Error;

    let error = super::TransportError::io(std::io::Error::other("reset"));
    assert_eq!(error.to_string(), "transport I/O error");
    assert!(error.source().unwrap().is::<std::io::Error>());
    assert!(error.into_inner().is::<std::io::Error>());
}

#[test]
fn work_that_is_ready_never_arms_the_timer() {
    let (armed, polled) = (counter(), counter());
    let sleep = timer(0, &armed, &polled);
    let result = run(with_deadline(std::future::ready(7), &sleep, LIMIT));
    assert_eq!((result.ok(), count(&armed)), (Some(7), 0));
}

#[test]
fn the_timer_is_armed_once_and_kept_across_polls() {
    let (armed, timer_polls) = (counter(), counter());
    // The work needs four polls and the timer ten. One timer serves all polls.
    let sleep = timer(9, &armed, &timer_polls);
    let result = run(with_deadline(ready_after(3, counter()), &sleep, LIMIT));
    assert!(result.is_ok());
    assert_eq!((count(&armed), count(&timer_polls)), (1, 3));
}

#[test]
fn a_timer_that_finishes_first_is_a_passed_deadline() {
    let work_polls = counter();
    let sleep = timer(1, &counter(), &counter());
    let result = run(with_deadline(
        ready_after(5, work_polls.clone()),
        &sleep,
        LIMIT,
    ));
    assert!(result.is_err());
    // Polled once (arming the timer), once more alongside the timer's
    // firing poll, and not again afterwards.
    assert_eq!(count(&work_polls), 2);
}

#[test]
fn the_work_is_polled_before_the_timer() {
    // Both become ready on the same wake-up: the value wins.
    let sleep = timer(1, &counter(), &counter());
    let work = async {
        ready_after(1, counter()).await;
        "value"
    };
    let result = run(with_deadline(work, &sleep, LIMIT));
    assert_eq!(result.ok(), Some("value"));
}

#[test]
fn successive_races_share_one_timer() {
    let (armed, timer_polls) = (counter(), counter());
    let mut deadline = Deadline::new(&timer(4, &armed, &timer_polls), LIMIT);
    assert!(run(deadline.race(ready_after(2, counter()))).is_ok());
    assert_eq!((count(&armed), count(&timer_polls)), (1, 2));
    // The second phase gets the rest of the time.
    assert!(run(deadline.race(ready_after(9, counter()))).is_err());
    assert_eq!((count(&armed), count(&timer_polls)), (1, 5));
}

#[test]
fn after_the_deadline_only_work_that_is_ready_wins() {
    let (armed, timer_polls) = (counter(), counter());
    let mut deadline = Deadline::new(&timer(0, &armed, &timer_polls), LIMIT);
    assert!(run(deadline.race(ready_after(1, counter()))).is_err());
    assert!(run(deadline.race(ready_after(1, counter()))).is_err());
    assert_eq!(run(deadline.race(std::future::ready(7))).ok(), Some(7));
    assert_eq!((count(&armed), count(&timer_polls)), (1, 1));
}

#[test]
fn an_empty_body_is_a_complete_buffer_until_polled() {
    let body = Body::empty();
    assert_eq!(body.as_bytes(), Some(&Bytes::new()));
    assert!(!body.is_streaming());
    assert_eq!(format!("{body:?}"), "Body(empty)");
    assert_eq!(
        Body::from("abc").try_into_bytes().ok(),
        Some(Bytes::from_static(b"abc"))
    );

    let mut polled = Body::from("abc");
    let frame = run(std::future::poll_fn(|cx| {
        std::pin::Pin::new(&mut polled).poll_frame(cx)
    }));
    assert!(frame.is_some());
    assert_eq!(polled.as_bytes(), None);
    assert_eq!(format!("{polled:?}"), "Body(consumed)");
    assert!(polled.try_into_bytes().is_err());
}

#[test]
fn a_body_in_memory_tells_a_transport_how_much_is_left() {
    let left = |body: &Body| (body.size_hint().exact(), body.is_end_stream());
    assert_eq!(left(&Body::empty()), (Some(0), true));
    let mut body = Body::from("abc");
    assert_eq!(left(&body), (Some(3), false));
    run(std::future::poll_fn(|cx| {
        std::pin::Pin::new(&mut body).poll_frame(cx)
    }));
    assert_eq!(left(&body), (Some(0), true));
}

#[test]
fn a_byte_literal_is_a_body() {
    assert_eq!(run(Body::from(b"abc").bytes()).unwrap(), "abc");
}

#[test]
fn a_stream_that_was_read_to_its_end_stays_ended() {
    let once = futures_util::stream::unfold(true, |first| async move {
        first.then_some((Ok::<_, std::io::Error>("abc"), false))
    });
    let mut body = Body::from_stream(once);
    while run(http_body_util::BodyExt::frame(&mut body)).is_some() {}
    assert_eq!(run(body.bytes()).ok(), Some(Bytes::new()));
}

/// Reads a body that is always ready until it yields, and returns the number of bytes read.
fn read_until_yield(piece: &Bytes) -> usize {
    let piece = piece.clone();
    let pieces = futures_util::stream::repeat_with(move || Ok::<_, std::io::Error>(piece.clone()));
    let mut body = Body::from_stream(pieces);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut read = 0;
    for _ in 0..100_000 {
        let Poll::Ready(Some(Ok(frame))) = std::pin::Pin::new(&mut body).poll_frame(&mut cx) else {
            return read;
        };
        read += frame.data_ref().map_or(0, Bytes::len);
    }
    panic!("the body never yielded");
}

#[test]
fn a_body_that_is_always_ready_yields_after_about_a_megabyte() {
    let read = read_until_yield(&Bytes::from(vec![0; 64 * 1024]));
    assert!(read <= 2 << 20, "{read}");
    assert_eq!(read_until_yield(&Bytes::new()), 0);
}

#[cfg(feature = "test-util")]
#[test]
fn an_instant_sleep_is_pending_once_after_a_body_yields() {
    struct Wakes(AtomicU32);
    impl std::task::Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    read_until_yield(&Bytes::new());
    let wakes = Arc::new(Wakes(AtomicU32::new(0)));
    let waker = wakes.clone().into();
    let mut cx = std::task::Context::from_waker(&waker);
    let sleep = super::mock::InstantSleep::new();
    let mut sleeping = std::pin::pin!(super::AsyncSleep::sleep(&sleep, LIMIT));
    assert!(sleeping.as_mut().poll(&mut cx).is_pending());
    assert_eq!(count(&wakes.0), 1);
    assert!(sleeping.poll(&mut cx).is_ready());
}

#[test]
fn a_body_that_is_not_json_is_not_called_a_response() {
    let error = run(Body::from("{").json::<serde_json::Value>()).expect_err("not JSON");
    assert!(
        error.to_string().starts_with("could not parse the body: "),
        "{error}"
    );
}

#[test]
fn json_skips_a_byte_order_mark_as_the_client_does() {
    let value = run(Body::from("\u{feff}1").json::<u32>()).expect("JSON");
    assert_eq!(value, 1);
}

#[test]
fn a_transport_error_has_its_cause_as_the_source() {
    let error = super::TransportError::io("reset");
    let source = std::error::Error::source(&error);
    assert_eq!(source.map(ToString::to_string).as_deref(), Some("reset"));
}

#[test]
fn closures_need_no_type_annotations_and_may_move_their_captures() {
    async fn free_sleep(_: Duration) {}

    let captured = counter();
    let moved = captured.clone();
    let sleep = sleep_fn(move |_| async move {
        moved.fetch_add(1, Ordering::Relaxed);
    });
    run(sleep.sleep(LIMIT));
    run(sleep.sleep(LIMIT));
    assert_eq!(count(&captured), 2);
    run(sleep_fn(free_sleep).sleep(LIMIT));

    let text = String::from("moved");
    let http = client_fn(move |_, _| async move { Ok(http::Response::new(text)) });
    for _ in 0..2 {
        let response = run(http.send(http::Request::default(), AttemptOptions::default()));
        let body = response.expect("a response").into_body();
        assert_eq!(body.as_bytes(), Some(&Bytes::from_static(b"moved")));
    }
}

#[test]
fn a_shared_sleep_is_the_same_as_its_copies_only() {
    let new = || super::SharedAsyncSleep::new(super::sleep_fn(|_| std::future::ready(())));
    let (one, other) = (new(), new());
    assert!(one.ptr_eq(&one.clone()));
    assert!(one.ptr_eq(&super::SharedAsyncSleep::new(one.clone())));
    assert!(!one.ptr_eq(&other));
}

#[test]
fn a_shared_http_client_is_not_wrapped_again() {
    let http = super::client_fn(|_, _| async { Ok(http::Response::new(String::new())) });
    let shared = super::SharedHttpClient::new(http);
    assert!(shared.ptr_eq(&super::SharedHttpClient::new(shared.clone())));
}

#[cfg(feature = "rt-tokio")]
#[tokio::test(start_paused = true)]
async fn an_end_to_end_timer_starts_with_the_remaining_budget() {
    use super::EndToEndDeadline;

    let sleep = SharedAsyncSleep::new(sleep_fn(tokio::time::sleep));
    let mut deadline = EndToEndDeadline::new(&sleep, LIMIT);
    let start = tokio::time::Instant::now();
    tokio::time::advance(Duration::from_millis(400)).await;
    let result = deadline.race(std::future::pending::<()>()).await;
    assert!(result.is_err());
    assert_eq!(start.elapsed(), LIMIT);
}
