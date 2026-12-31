use super::{Driver, ToolOutput, current_url_result, press_key};
use crate::desktop::gnome::GnomeDesktop;
use crate::desktop::session_env;

pub(crate) fn blocked_ui_err(out: &ToolOutput) -> Option<String> {
    session_env::is_protected_ui_blocked(out.structured.as_ref())
        .then(|| "extension popup blocked: tab.protected_ui.blocked=true".into())
}

fn wait_until_url_ready_opts(
    d: &mut dyn Driver,
    tab: &str,
    stop_on_popup: bool,
    delays_ms: &[u64],
) -> bool {
    let mut idx = 0usize;
    loop {
        match current_url_result(d, tab) {
            Ok(_) => return true,
            Err(e) if stop_on_popup && session_env::is_extension_popup_err(&e) => {
                return false;
            }
            Err(_) => {}
        }
        let Some(&delay) = delays_ms.get(idx) else {
            return false;
        };
        idx += 1;
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
    }
}

#[cfg(test)]
pub fn wait_until_url_ready_for_test(
    d: &mut dyn Driver,
    tab: &str,
    stop_on_popup: bool,
    delays_ms: &[u64],
) -> bool {
    wait_until_url_ready_opts(d, tab, stop_on_popup, delays_ms)
}

pub fn dismiss_extension_popup(
    d: &mut dyn Driver,
    tab: &str,
    desktop: Option<&GnomeDesktop>,
    web_window_id: Option<u64>,
    foreground: bool,
) -> bool {
    let _ = press_key(d, tab, "Escape", 3_000, None);
    if wait_until_url_ready_opts(d, tab, true, &[]) {
        return true;
    }
    if foreground && let Some(desk) = desktop {
        let _ = desk.dismiss_extension_popup(web_window_id);
        let _ = press_key(d, tab, "Escape", 3_000, None);
        let delays: &[u64] = if cfg!(test) { &[0] } else { &[120, 250] };
        return wait_until_url_ready_opts(d, tab, false, delays);
    }
    false
}
