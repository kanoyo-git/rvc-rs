use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use js_sys::{Array, Object, Reflect};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use web_sys::{Event, File, IdbDatabase, IdbOpenDbRequest, IdbRequest, IdbTransactionMode};

use crate::session;

fn marker_key(scope: &str, input_id: &str) -> String {
    let tuple = serde_json::to_string(&(scope, input_id)).unwrap_or_default();
    format!("nvc-studio-file-edit:{tuple}")
}

fn idb_key(scope: &str, input_id: &str) -> JsValue {
    Array::of2(&JsValue::from_str(scope), &JsValue::from_str(input_id)).into()
}

fn next_revision(page: &str, seq: &mut u64, has_files: bool) -> String {
    *seq += 1;
    let prefix = if has_files { "file:" } else { "clear:" };
    format!("{prefix}{page}:{}", *seq)
}

#[derive(Clone)]
pub struct FileStore {
    inner: Rc<RefCell<StoreInner>>,
}

struct StoreInner {
    db: Option<IdbDatabase>,
    scope: Option<String>,
    page: String,
    sequence: u64,
    edits: HashMap<String, String>,
    latest_files: HashMap<String, Vec<File>>,
}

impl FileStore {
    pub fn new() -> Self {
        let random = format!("{:.10}", js_sys::Math::random());
        let page = random.trim_start_matches("0.").to_owned();
        Self {
            inner: Rc::new(RefCell::new(StoreInner {
                db: None,
                scope: None,
                page,
                sequence: 0,
                edits: HashMap::new(),
                latest_files: HashMap::new(),
            })),
        }
    }

    /// Record a user file selection (or clear) immediately in memory and IndexedDB.
    pub fn changed(&self, input_id: &str, files: Vec<File>, on_unpersistable: impl Fn() + 'static) {
        let revision = {
            let mut inner = self.inner.borrow_mut();
            let page = inner.page.clone();
            let rev = next_revision(&page, &mut inner.sequence, !files.is_empty());
            inner.edits.insert(input_id.to_owned(), rev.clone());
            inner
                .latest_files
                .insert(input_id.to_owned(), files.clone());
            if let Some(scope) = inner.scope.clone() {
                session::store_preference(&marker_key(&scope, input_id), &rev);
            }
            rev
        };
        let db_and_scope = {
            let inner = self.inner.borrow();
            inner.db.clone().zip(inner.scope.clone())
        };
        if let Some((db, scope)) = db_and_scope {
            self.save_to_db(&db, &scope, input_id, &revision, &files, on_unpersistable);
        }
    }

    fn save_to_db(
        &self,
        db: &IdbDatabase,
        scope: &str,
        input_id: &str,
        revision: &str,
        files: &[File],
        on_unpersistable: impl Fn() + 'static,
    ) {
        let Ok(tx) = db.transaction_with_str_and_mode("files", IdbTransactionMode::Readwrite)
        else {
            return;
        };
        let Ok(store) = tx.object_store("files") else {
            return;
        };
        let key = idb_key(scope, input_id);
        let intent = marker_key(scope, input_id);
        let marked = session::preference(&intent).as_deref() == Some(revision);

        if files.is_empty() {
            let _ = store.delete(&key);
        } else {
            let arr = Array::new();
            for file in files {
                arr.push(file);
            }
            let obj = Object::new();
            let _ = Reflect::set(
                &obj,
                &JsValue::from_str("revision"),
                &JsValue::from_str(revision),
            );
            let _ = Reflect::set(&obj, &JsValue::from_str("files"), &arr);
            let _ = store.put_with_key(&obj, &key);
        }

        let intent_complete = intent.clone();
        let rev_complete = revision.to_owned();
        let on_complete = Closure::once(move || {
            if session::preference(&intent_complete).as_deref() == Some(rev_complete.as_str()) {
                session::remove_preference(&intent_complete);
            }
        });
        tx.set_oncomplete(Some(on_complete.as_ref().unchecked_ref()));
        on_complete.forget();

        let this = self.clone();
        let db_abort = db.clone();
        let scope_abort = scope.to_owned();
        let input_abort = input_id.to_owned();
        let rev_abort = revision.to_owned();
        let intent_abort = intent;
        let on_abort = Closure::once(move || {
            let matches_edit = {
                let inner = this.inner.borrow();
                inner.db.is_some()
                    && inner.edits.get(&input_abort).map(String::as_str) == Some(rev_abort.as_str())
            };
            let stale_mark =
                marked && session::preference(&intent_abort).as_deref() != Some(rev_abort.as_str());
            if !matches_edit || stale_mark {
                return;
            }
            if let Ok(cleanup) =
                db_abort.transaction_with_str_and_mode("files", IdbTransactionMode::Readwrite)
                && let Ok(cstore) = cleanup.object_store("files")
            {
                let _ = cstore.delete(&idb_key(&scope_abort, &input_abort));
                let intent_done = intent_abort.clone();
                let rev_done = rev_abort.clone();
                let done = Closure::once(move || {
                    if session::preference(&intent_done).as_deref() == Some(rev_done.as_str()) {
                        session::remove_preference(&intent_done);
                    }
                });
                cleanup.set_oncomplete(Some(done.as_ref().unchecked_ref()));
                done.forget();
            }
            on_unpersistable();
        });
        tx.set_onabort(Some(on_abort.as_ref().unchecked_ref()));
        on_abort.forget();
    }

    /// Open IndexedDB for the given workspace and restore any saved selections.
    pub fn open_workspace(
        &self,
        workspace: &str,
        input_ids: Vec<String>,
        on_restore: impl Fn(&str, Vec<File>) + Clone + 'static,
        on_unpersistable: impl Fn() + Clone + 'static,
    ) {
        {
            let mut inner = self.inner.borrow_mut();
            inner.scope = Some(workspace.to_owned());
            let edits: Vec<(String, String)> = inner
                .edits
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (id, rev) in edits {
                session::store_preference(&marker_key(workspace, &id), &rev);
            }
        }

        let Some(window) = web_sys::window() else {
            return;
        };
        let Ok(Some(factory)) = window.indexed_db() else {
            return;
        };
        let Ok(req): Result<IdbOpenDbRequest, _> = factory.open_with_u32("nvc-studio-files", 1)
        else {
            return;
        };

        let upgrade = Closure::once(move |event: Event| {
            if let Some(target) = event.target()
                && let Ok(open_req) = target.dyn_into::<IdbOpenDbRequest>()
                && let Ok(result) = open_req.result()
                && let Ok(db) = result.dyn_into::<IdbDatabase>()
                && !db.object_store_names().contains("files")
            {
                let _ = db.create_object_store("files");
            }
        });
        req.set_onupgradeneeded(Some(upgrade.as_ref().unchecked_ref()));
        upgrade.forget();

        let this = self.clone();
        let workspace_owned = workspace.to_owned();
        let on_unpersistable_err = on_unpersistable.clone();
        let success = Closure::once(move |event: Event| {
            let Some(target) = event.target() else {
                return;
            };
            let Ok(open_req) = target.dyn_into::<IdbOpenDbRequest>() else {
                return;
            };
            let Ok(result) = open_req.result() else {
                return;
            };
            let Ok(db) = result.dyn_into::<IdbDatabase>() else {
                return;
            };

            let this_vc = this.clone();
            let db_vc = db.clone();
            let vc = Closure::once(move || {
                db_vc.close();
                this_vc.inner.borrow_mut().db = None;
            });
            db.set_onversionchange(Some(vc.as_ref().unchecked_ref()));
            vc.forget();

            this.inner.borrow_mut().db = Some(db.clone());

            for input_id in input_ids {
                let pending_edit = {
                    let inner = this.inner.borrow();
                    inner
                        .edits
                        .get(&input_id)
                        .cloned()
                        .zip(inner.latest_files.get(&input_id).cloned())
                };
                if let Some((rev, files)) = pending_edit {
                    this.save_to_db(
                        &db,
                        &workspace_owned,
                        &input_id,
                        &rev,
                        &files,
                        on_unpersistable.clone(),
                    );
                    continue;
                }

                let intent = marker_key(&workspace_owned, &input_id);
                let pending = session::preference(&intent);
                let mode = if pending.as_deref().is_some_and(|p| p.starts_with("clear:")) {
                    IdbTransactionMode::Readwrite
                } else {
                    IdbTransactionMode::Readonly
                };
                let Ok(tx) = db.transaction_with_str_and_mode("files", mode) else {
                    continue;
                };
                let Ok(store) = tx.object_store("files") else {
                    continue;
                };
                let key = idb_key(&workspace_owned, &input_id);
                let Ok(get_req) = store.get(&key) else {
                    continue;
                };

                let this_get = this.clone();
                let scope_get = workspace_owned.clone();
                let id_get = input_id.clone();
                let intent_get = intent.clone();
                let pending_get = pending.clone();
                let on_restore_get = on_restore.clone();
                let get_cb = Closure::once(move |ev: Event| {
                    if this_get.inner.borrow().edits.contains_key(&id_get) {
                        return;
                    }
                    let Some(target) = ev.target() else {
                        return;
                    };
                    let Ok(req) = target.dyn_into::<IdbRequest>() else {
                        return;
                    };
                    let Ok(val) = req.result() else {
                        return;
                    };
                    if val.is_undefined() || val.is_null() {
                        return;
                    }

                    let latest = session::preference(&intent_get);
                    let stored_rev = Reflect::get(&val, &JsValue::from_str("revision"))
                        .ok()
                        .and_then(|v| v.as_string());

                    if let Some(ref latest_rev) = latest
                        && stored_rev.as_deref() != Some(latest_rev.as_str())
                    {
                        on_restore_get(&id_get, Vec::new());
                        if pending_get.as_deref() == Some(latest_rev.as_str())
                            && mode == IdbTransactionMode::Readwrite
                        {
                            let _ = store.delete(&idb_key(&scope_get, &id_get));
                            let intent_clean = intent_get.clone();
                            let latest_clean = latest_rev.clone();
                            let on_done = Closure::once(move || {
                                if session::preference(&intent_clean).as_deref()
                                    == Some(latest_clean.as_str())
                                {
                                    session::remove_preference(&intent_clean);
                                }
                            });
                            tx.set_oncomplete(Some(on_done.as_ref().unchecked_ref()));
                            on_done.forget();
                        }
                        return;
                    }

                    if let Some(ref latest_rev) = latest
                        && session::preference(&intent_get).as_deref() == Some(latest_rev.as_str())
                    {
                        session::remove_preference(&intent_get);
                    }

                    let raw_files = if Array::is_array(&val) {
                        val
                    } else {
                        Reflect::get(&val, &JsValue::from_str("files"))
                            .unwrap_or(JsValue::UNDEFINED)
                    };
                    if !Array::is_array(&raw_files) {
                        return;
                    }
                    let arr = Array::from(&raw_files);
                    let mut restored = Vec::with_capacity(arr.length() as usize);
                    for item in arr.iter() {
                        if let Ok(file) = item.dyn_into::<File>() {
                            restored.push(file);
                        }
                    }
                    if !restored.is_empty() {
                        on_restore_get(&id_get, restored);
                    }
                });
                get_req.set_onsuccess(Some(get_cb.as_ref().unchecked_ref()));
                get_cb.forget();
            }
        });
        req.set_onsuccess(Some(success.as_ref().unchecked_ref()));
        success.forget();

        let err_cb = Closure::once(move || {
            let _ = on_unpersistable_err;
        });
        req.set_onerror(Some(err_cb.as_ref().unchecked_ref()));
        err_cb.forget();
    }
}

impl Default for FileStore {
    fn default() -> Self {
        Self::new()
    }
}
