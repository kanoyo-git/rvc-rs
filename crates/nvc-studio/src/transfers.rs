use std::cell::RefCell;
use std::rc::Rc;

use gloo_timers::future::TimeoutFuture;
use serde_json::Value;
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{AbortController, EventTarget, File, FormData, ProgressEvent, XmlHttpRequest};

use crate::api::{
    self, ApiError, CancelResponse, JobPageResponse, StartJobResponse, TicketResponse,
    encode_uri_component, parse_response_error,
};
use crate::i18n::{Lang, Msg, t};

fn job_endpoint(id: &str) -> String {
    format!("/api/studio/job/{}", encode_uri_component(id))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TicketOutcome {
    Started(String),
    UploadCancelled,
}

async fn revoke_once(id: &str, lang: Lang) -> Result<TicketOutcome, ApiError> {
    match api::delete_optional_json::<CancelResponse>(&job_endpoint(id), true, lang).await {
        Ok(reply) => {
            if reply.is_some_and(|r| r.upload_cancelled) {
                Ok(TicketOutcome::UploadCancelled)
            } else {
                Ok(TicketOutcome::Started(id.to_owned()))
            }
        }
        Err(err) if err.status == Some(404) => {
            let probe = format!("{}?cursor=0", job_endpoint(id));
            match api::get_json::<JobPageResponse>(&probe, true, lang).await {
                Ok(_) => Ok(TicketOutcome::Started(id.to_owned())),
                Err(lookup) if lookup.status == Some(404) => Ok(TicketOutcome::UploadCancelled),
                Err(lookup) => Err(lookup),
            }
        }
        Err(err) => Err(err),
    }
}

async fn revoke_with_retry(
    id: &str,
    lang: Lang,
    on_retry_notice: impl Fn(),
) -> Result<TicketOutcome, ApiError> {
    let mut attempt: u32 = 1;
    loop {
        match revoke_once(id, lang).await {
            Ok(outcome) => return Ok(outcome),
            Err(err) if err.status.is_some_and(|s| s < 500) => return Err(err),
            Err(_) => {
                if attempt == 1 {
                    on_retry_notice();
                }
                let delay = (attempt.saturating_mul(500)).min(5000);
                attempt = attempt.saturating_add(1);
                TimeoutFuture::new(delay).await;
            }
        }
    }
}

pub fn upload_multipart(
    url: &str,
    settings: &Value,
    files: &[File],
    lang: Lang,
    on_progress: impl Fn(u32) + 'static,
    abort_signal: Option<web_sys::AbortSignal>,
) -> impl std::future::Future<Output = Result<StartJobResponse, ApiError>> {
    let url = url.to_owned();
    let settings_json = serde_json::to_string(settings).unwrap_or_else(|_| "{}".to_owned());
    let files_vec = files.to_vec();

    async move {
        if abort_signal.as_ref().is_some_and(|s| s.aborted()) {
            return Err(ApiError {
                status: None,
                message: "Upload aborted".to_owned(),
            });
        }
        let form = FormData::new().map_err(|_| ApiError {
            status: None,
            message: t(lang, Msg::NetworkError).to_owned(),
        })?;
        let _ = form.set_with_str("settings", &settings_json);
        for file in &files_vec {
            let _ = form.append_with_blob("files", file);
        }

        let (tx, rx) = futures_channel_oneshot();
        let tx = Rc::new(RefCell::new(Some(tx)));

        let xhr = XmlHttpRequest::new().map_err(|_| ApiError {
            status: None,
            message: t(lang, Msg::NetworkError).to_owned(),
        })?;
        xhr.open("POST", &url).map_err(|_| ApiError {
            status: None,
            message: t(lang, Msg::NetworkError).to_owned(),
        })?;

        type AbortCleanup = Rc<RefCell<Option<(web_sys::AbortSignal, Closure<dyn FnMut()>)>>>;
        let abort_cleanup: AbortCleanup = Rc::new(RefCell::new(None));

        if let Some(ref sig) = abort_signal {
            let xhr_abort = xhr.clone();
            let cb = Closure::new(move || {
                let _ = xhr_abort.abort();
            });
            let target: &EventTarget = sig.as_ref();
            let _ = target.add_event_listener_with_callback("abort", cb.as_ref().unchecked_ref());
            *abort_cleanup.borrow_mut() = Some((sig.clone(), cb));
        }

        if let Ok(upload) = xhr.upload() {
            let sig_prog = abort_signal.clone();
            let on_prog = Closure::<dyn FnMut(ProgressEvent)>::new(move |ev: ProgressEvent| {
                if sig_prog.as_ref().is_some_and(|s| s.aborted()) {
                    return;
                }
                if ev.length_computable() && ev.total() > 0.0 {
                    let pct = ((100.0 * ev.loaded()) / ev.total()).round() as u32;
                    on_progress(pct.min(100));
                }
            });
            let upload_target: &EventTarget = upload.as_ref();
            let _ = upload_target
                .add_event_listener_with_callback("progress", on_prog.as_ref().unchecked_ref());
            on_prog.forget();
        }

        {
            let tx_abort = Rc::clone(&tx);
            let xhr_target: &EventTarget = xhr.as_ref();
            let on_abort = Closure::once(move || {
                if let Some(sender) = tx_abort.borrow_mut().take() {
                    let _ = sender.send(Err(ApiError {
                        status: None,
                        message: "Upload aborted".to_owned(),
                    }));
                }
            });
            let _ = xhr_target
                .add_event_listener_with_callback("abort", on_abort.as_ref().unchecked_ref());
            on_abort.forget();
        }

        {
            let tx_err = Rc::clone(&tx);
            let xhr_target: &EventTarget = xhr.as_ref();
            let msg = t(lang, Msg::NetworkError).to_owned();
            let on_err = Closure::once(move || {
                if let Some(sender) = tx_err.borrow_mut().take() {
                    let _ = sender.send(Err(ApiError {
                        status: None,
                        message: msg,
                    }));
                }
            });
            let _ = xhr_target
                .add_event_listener_with_callback("error", on_err.as_ref().unchecked_ref());
            on_err.forget();
        }

        {
            let tx_load = Rc::clone(&tx);
            let xhr_load = xhr.clone();
            let cleanup_ref = Rc::clone(&abort_cleanup);
            let xhr_target: &EventTarget = xhr.as_ref();
            let on_load = Closure::once(move || {
                if let Some((sig, cb)) = cleanup_ref.borrow_mut().take() {
                    let target: &EventTarget = sig.as_ref();
                    let _ = target
                        .remove_event_listener_with_callback("abort", cb.as_ref().unchecked_ref());
                }
                let status = xhr_load.status().unwrap_or(0);
                let text = xhr_load.response_text().ok().flatten().unwrap_or_default();
                let res = if (200..300).contains(&status) {
                    serde_json::from_str::<StartJobResponse>(&text).map_err(|err| ApiError {
                        status: Some(status),
                        message: format!("Invalid JSON response: {err}"),
                    })
                } else {
                    Err(parse_response_error(status, &text))
                };
                if let Some(sender) = tx_load.borrow_mut().take() {
                    let _ = sender.send(res);
                }
            });
            let _ = xhr_target
                .add_event_listener_with_callback("load", on_load.as_ref().unchecked_ref());
            on_load.forget();
        }

        xhr.send_with_opt_form_data(Some(&form))
            .map_err(|_| ApiError {
                status: None,
                message: t(lang, Msg::NetworkError).to_owned(),
            })?;

        rx.await
    }
}

pub async fn send_ticketed_upload(
    settings: &Value,
    files: &[File],
    lang: Lang,
    controller: AbortController,
    on_progress: impl Fn(u32) + 'static,
    on_retry_notice: impl Fn() + 'static,
) -> Result<TicketOutcome, ApiError> {
    let signal = controller.signal();
    let ticket =
        match api::post_empty_json::<TicketResponse>("/api/studio/conversion-ticket", lang).await {
            Ok(t) => t,
            Err(err) => {
                if signal.aborted() {
                    return Ok(TicketOutcome::UploadCancelled);
                }
                return Err(err);
            }
        };

    let url = format!(
        "/api/studio/job?ticket={}",
        encode_uri_component(&ticket.id)
    );
    if !signal.aborted() {
        match upload_multipart(
            &url,
            settings,
            files,
            lang,
            on_progress,
            Some(signal.clone()),
        )
        .await
        {
            Ok(started) if !signal.aborted() => return Ok(TicketOutcome::Started(started.id)),
            Ok(_) => {}
            Err(err) if !signal.aborted() => return Err(err),
            Err(_) => {}
        }
    }

    revoke_with_retry(&ticket.id, lang, on_retry_notice).await
}

/// Minimal local async oneshot channel built on a waker so we avoid extra crate dependencies.
fn futures_channel_oneshot<T>() -> (OneshotSender<T>, OneshotReceiver<T>) {
    let state = Rc::new(RefCell::new(OneshotState {
        value: None,
        waker: None,
    }));
    (
        OneshotSender {
            state: Rc::clone(&state),
        },
        OneshotReceiver { state },
    )
}

struct OneshotState<T> {
    value: Option<T>,
    waker: Option<std::task::Waker>,
}

struct OneshotSender<T> {
    state: Rc<RefCell<OneshotState<T>>>,
}

impl<T> OneshotSender<T> {
    fn send(self, value: T) -> Result<(), T> {
        let mut guard = self.state.borrow_mut();
        guard.value = Some(value);
        if let Some(waker) = guard.waker.take() {
            waker.wake();
        }
        Ok(())
    }
}

struct OneshotReceiver<T> {
    state: Rc<RefCell<OneshotState<T>>>,
}

impl<T> std::future::Future for OneshotReceiver<T> {
    type Output = T;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut guard = self.state.borrow_mut();
        if let Some(val) = guard.value.take() {
            std::task::Poll::Ready(val)
        } else {
            guard.waker = Some(cx.waker().clone());
            std::task::Poll::Pending
        }
    }
}
