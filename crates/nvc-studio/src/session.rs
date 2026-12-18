use std::collections::BTreeMap;

use serde_json::Value;

pub const LANG_KEY: &str = "nvc-studio-lang";
pub const VOLUME_KEY: &str = "nvc-studio-volume";

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok().flatten()
}

pub fn preference(key: &str) -> Option<String> {
    storage()?.get_item(key).ok().flatten()
}

pub fn store_preference(key: &str, value: &str) {
    if let Some(store) = storage() {
        let _ = store.set_item(key, value);
    }
}

pub fn remove_preference(key: &str) {
    if let Some(store) = storage() {
        let _ = store.remove_item(key);
    }
}

pub fn draft_storage_key(pathname: &str, workspace: &str) -> String {
    format!("nvc-studio-draft-v1:{pathname}:{workspace}")
}

fn contains_credential(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if lower.contains("-----begin ") && lower.contains("private key") {
        return true;
    }
    for prefix in [
        "bearer ",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "hf_",
        "kgat_",
        "sk-",
    ] {
        if lower.contains(prefix) {
            return true;
        }
    }
    for param in ["token=", "signature=", "api_key=", "api-key=", "password="] {
        if lower.contains(param) {
            return true;
        }
    }
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_sensitive_param_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("auth")
        || lower.contains("token")
        || lower.contains("secret")
        || lower.contains("passw")
        || lower.contains("credential")
        || lower.contains("signature")
        || lower.contains("resourcekey")
        || lower.contains("policy")
        || lower.contains("expires")
        || lower == "googleaccessid"
    {
        return true;
    }
    if lower.starts_with("x-amz-") || lower.starts_with("x-goog-") || lower.starts_with("x-ms-") {
        return true;
    }
    if matches!(
        lower.as_str(),
        "jwt" | "session" | "code" | "hmac" | "keypairid" | "sig" | "key"
    ) {
        return true;
    }
    lower.ends_with("-sig")
        || lower.ends_with("_sig")
        || lower.starts_with("sig-")
        || lower.starts_with("sig_")
        || lower.ends_with("-key")
        || lower.ends_with("_key")
        || lower.starts_with("key-")
        || lower.starts_with("key_")
}

fn is_jwt(text: &str) -> bool {
    let mut parts = text.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    let Some(second) = parts.next() else {
        return false;
    };
    let Some(_) = parts.next() else {
        return false;
    };
    first.starts_with("eyJ") && !second.is_empty()
}

pub fn is_public_link(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("http://") {
        let _ = r;
        &text[7..]
    } else if let Some(r) = lower.strip_prefix("https://") {
        let _ = r;
        &text[8..]
    } else {
        return false;
    };
    let (authority_and_path, fragment) = match rest.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (rest, None),
    };
    let (authority_path, query) = match authority_and_path.split_once('?') {
        Some((before, q)) => (before, Some(q)),
        None => (authority_and_path, None),
    };
    let (authority, path) = match authority_path.split_once('/') {
        Some((a, p)) => (a, p),
        None => (authority_path, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if host.is_empty() {
        return false;
    }
    if let Some(query) = query {
        for pair in query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if is_sensitive_param_name(k) || contains_credential(v) || is_jwt(v) {
                return false;
            }
        }
    }
    if let Some(frag) = fragment {
        if host == "mega.nz"
            || host == "mega.co.nz"
            || host == "mega.io"
            || host.ends_with(".mega.nz")
            || host.ends_with(".mega.co.nz")
            || host.ends_with(".mega.io")
        {
            return false;
        }
        let mut chars = frag.chars();
        let valid_first = chars.next().is_some_and(|c| c.is_ascii_alphabetic());
        let valid_rest = frag.len() <= 32
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
        if !(valid_first && valid_rest) {
            return false;
        }
    }
    !contains_credential(path)
}

pub fn is_safe_text(value: &str) -> bool {
    if value.len() > 4096 || value.contains('\0') || contains_credential(value) {
        return false;
    }
    let lower = value.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return is_public_link(value);
    }
    if lower.contains("://") || lower.contains("data:") || lower.contains("blob:") {
        return false;
    }
    true
}

pub fn read_draft(storage_key: &str) -> BTreeMap<String, Value> {
    let Some(raw) = preference(storage_key) else {
        return BTreeMap::new();
    };
    if raw.len() > 512 * 1024 {
        return BTreeMap::new();
    }
    serde_json::from_str::<BTreeMap<String, Value>>(&raw).unwrap_or_default()
}

pub fn write_draft_field(storage_key: &str, key: &str, value: Option<Value>) {
    if storage_key.is_empty() {
        return;
    }
    let mut map = read_draft(storage_key);
    match value {
        None => {
            map.remove(key);
        }
        Some(Value::String(s)) => {
            if is_safe_text(&s) {
                map.insert(key.to_owned(), Value::String(s));
            } else {
                map.remove(key);
            }
        }
        Some(val) => {
            map.insert(key.to_owned(), val);
        }
    }
    if let Ok(serialized) = serde_json::to_string(&map) {
        store_preference(storage_key, &serialized);
    }
}

pub fn current_pathname() -> String {
    web_sys::window()
        .and_then(|w| w.location().pathname().ok())
        .unwrap_or_else(|| "/".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_link_allows_clean_urls_and_rejects_credentials() {
        assert!(is_public_link(
            "https://huggingface.co/owner/model/resolve/main/voice.pt"
        ));
        assert!(is_public_link("https://drive.google.com/file/d/12345/view"));
        assert!(!is_public_link("https://mega.nz/file/abc#secretKey"));
        assert!(!is_public_link("https://example.com/file.pt?token=abc"));
        assert!(!is_public_link("https://user:pass@example.com/file.pt"));
        assert!(!is_public_link(
            "https://example.com/file.pt?X-Amz-Signature=123"
        ));
    }

    #[test]
    fn safe_text_rejects_secrets_and_data_uris() {
        assert!(is_safe_text("datasets/singer"));
        assert!(is_safe_text("my_voice"));
        assert!(!is_safe_text("hf_secret123456789012345"));
        assert!(!is_safe_text("data:audio/wav;base64,AAAA"));
        assert!(!is_safe_text("ftp://example.com/file.wav"));
        assert!(!is_safe_text("-----BEGIN PRIVATE KEY-----"));
    }
}
