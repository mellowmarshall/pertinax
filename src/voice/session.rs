use super::cli::{TurnOutcome, VoiceConfig};
use super::context::{ActiveTarget, detect_active_target};
use super::disambig::{DisambigState, disambig_matches_active, match_choice_by_label};
use super::dom_confirm::approve_dom_hit;
use super::focus_dom::{FocusHit, clear_focus_state};
use super::parse::{VoiceIntent, is_disambig_refinement, parse_utterance};
use crate::browse::act::Driver;
use crate::browse::client::BrowseClient;
use crate::browse::overlay::panel;
use crate::desktop::gnome::{DesktopWindow, GnomeDesktop};
use crate::grammar::step::{Plan, Step, Surface, Verb};
use crate::handoff::packet::NoHint;
use crate::ledger::writer::{Ledger, default_root};
use crate::mcp::watch::WatchHook;
use crate::pick::policy::Policy;
use crate::pick::wire::connect_picker;
use crate::run::engine::Engine;
use crate::run::engine::surface::NullDriver;
use crate::run::report::RunReport;
use serde_json::Value;

#[derive(Debug, Clone)]
pub(super) struct FocusedWebState {
    pub(super) tab: String,
    pub(super) query: String,
    pub(super) within: Option<String>,
    pub(super) hit: FocusHit,
}

pub struct VoiceSession {
    pub(super) cfg: VoiceConfig,
    ledger: Option<Ledger>,
    pub(super) browse: Option<BrowseClient>,
    pub(super) desktop: Option<GnomeDesktop>,
    pub(super) last_tab: Option<String>,
    pub(super) owned_tabs: Vec<String>,
    pub(super) last_web_window_id: Option<u64>,
    pub(super) last_desktop: Option<DesktopWindow>,
    pub(super) last_disambig: Option<DisambigState>,
    pub(super) last_focused_hit: Option<FocusedWebState>,
    watch: WatchHook,
}

impl VoiceSession {
    pub fn new(cfg: VoiceConfig) -> VoiceSession {
        let ledger = default_root().and_then(|r| Ledger::open(&r).ok());
        VoiceSession {
            cfg,
            ledger,
            browse: None,
            desktop: GnomeDesktop::from_env(),
            last_tab: None,
            owned_tabs: Vec::new(),
            last_web_window_id: None,
            last_desktop: None,
            last_disambig: None,
            last_focused_hit: None,
            watch: WatchHook::new(),
        }
    }

    pub(super) fn notify_open(&mut self) {
        self.watch.notify_open("voice");
    }

    pub(super) fn ensure_browse(&mut self) -> Result<(), String> {
        if self.browse.as_ref().is_some_and(BrowseClient::is_dead) {
            self.browse = None;
        }
        if self.browse.is_none() {
            self.browse = Some(BrowseClient::spawn().map_err(|e| format!("browse unavailable: {e}"))?);
        }
        Ok(())
    }

    pub(super) fn clear_focus_spotlight(&mut self) {
        if let Some(fh) = self.last_focused_hit.take()
            && let Some(b) = self.browse.as_mut()
        {
            clear_focus_state(b, &fh.tab);
        }
    }

    pub(super) fn approve_dom_hit(&mut self, verb: Verb, tab: &str, query: &str, within: Option<&str>, hit: &FocusHit) -> Result<(), String> {
        let use_panel = self.cfg.use_panel;
        let driver = self.browse.as_mut().map(|b| b as &mut dyn Driver);
        approve_dom_hit(driver, use_panel, verb, tab, query, within, hit)
    }

    pub(super) fn set_panel(&self, status: &str, text: &str, step: Option<&str>) {
        if self.cfg.use_panel && panel::enabled() {
            let _ = panel::send_status(status, Some(text), step);
        }
    }

    pub(super) fn init_panel(&self) {
        if !self.cfg.use_panel || !panel::enabled() {
            return;
        }
        panel::rotate_session();
        let _ = panel::send_plan(Some("Pertinax Voice Mode"), None, None, None, None);
        let _ = panel::send_status("listening", Some("Say a command (e.g. click, find, scroll, open)"), None);
    }

    pub(super) fn sync_panel_window(&self, window_id: Option<u64>, geom: Option<[i64; 4]>) {
        if self.cfg.use_panel && panel::enabled() && let Some(wid) = window_id {
            panel::set_target_window(wid, geom);
        }
    }

    pub(super) fn active_target(&mut self, ensure_web: bool) -> ActiveTarget {
        if ensure_web {
            let _ = self.ensure_browse();
        }
        if !self.cfg.foreground && let Some(tab) = self.last_tab.clone() {
            return ActiveTarget::Web { tab, window_id: self.last_web_window_id, geom: None };
        }
        let desktop_ref = self.desktop.as_ref();
        let browse_ref = self.browse.as_mut().map(|b| b as &mut dyn Driver);
        let target = detect_active_target(browse_ref, desktop_ref, self.last_tab.as_deref(), self.last_web_window_id);
        match &target {
            ActiveTarget::Web { tab, window_id, geom } => {
                self.last_tab = Some(tab.clone());
                if window_id.is_some() {
                    self.last_web_window_id = *window_id;
                }
                self.sync_panel_window(*window_id, *geom);
            }
            ActiveTarget::Desktop(w) => {
                self.last_desktop = Some(w.clone());
                self.sync_panel_window(Some(w.window_id), Some([w.x, w.y, w.w, w.h]));
            }
            ActiveTarget::None => {}
        }
        target
    }

    pub(super) fn run_plan(&mut self, mut plan: Plan) -> Result<RunReport, String> {
        plan.auto_accept = true;
        if plan.allow_origins.is_empty() {
            plan.allow_origins = self.cfg.allow_origins.clone();
        }
        plan.foreground = self.cfg.foreground;
        plan.overlay = self.cfg.use_panel && panel::enabled();
        plan.max_retries = 0;
        let needs_web = crate::run::engine::surface::plan_needs_web(&plan);
        if needs_web {
            self.ensure_browse()?;
        }
        let policy = Policy::active();
        let mut picker = connect_picker(&policy.picker_mode);
        let mut null_driver = NullDriver;
        let driver: &mut dyn Driver = match (needs_web, self.browse.as_mut()) {
            (true, Some(c)) => c,
            (true, None) => return Err("browse unavailable".into()),
            (false, _) => &mut null_driver,
        };
        let mut engine = Engine::new(driver, picker.as_mut(), &NoHint, self.ledger.as_mut(), policy);
        let prefs = crate::browse::overlay::prefs::load();
        engine.full_auto = prefs.full_auto;
        engine.natural_input = prefs.input_mode == crate::browse::overlay::prefs::InputMode::Natural;
        engine.desktop = self.desktop.clone();
        engine.web_window_id = self.last_web_window_id;
        let opened_new = plan.tab.is_none();
        let report = engine.run(&plan);
        if let Some(t) = report.tab.as_ref().filter(|s| !s.is_empty()) {
            if opened_new && !self.owned_tabs.contains(t) {
                self.owned_tabs.push(t.clone());
            }
            self.last_tab = Some(t.clone());
        }
        if engine.web_window_id.is_some() {
            self.last_web_window_id = engine.web_window_id;
        }
        Ok(report)
    }

    pub(super) fn base_plan_for(&self, target: &ActiveTarget, steps: Vec<Step>, summary: &str) -> Plan {
        let mut plan = Plan {
            url: None,
            tab: None,
            app: None,
            surface: Surface::Auto,
            auto_accept: true,
            allow_origins: self.cfg.allow_origins.clone(),
            max_retries: 0,
            overlay: self.cfg.use_panel,
            foreground: self.cfg.foreground,
            brain_summary: Some(summary.to_string()),
            goal: Some("Pertinax Voice Mode".into()),
            tasks: Vec::new(),
            task: None,
            done_tasks: Vec::new(),
            failed_tasks: Vec::new(),
            overlay_hold_ms: Some(0),
            include_text: false,
            steps,
        };
        match target {
            ActiveTarget::Web { tab, .. } => {
                plan.tab = Some(tab.clone());
                plan.surface = Surface::Web;
            }
            ActiveTarget::Desktop(w) => {
                plan.app = Some(w.app_name.clone());
                plan.surface = Surface::Desktop;
            }
            ActiveTarget::None => {}
        }
        plan
    }

    pub fn handle_utterance(&mut self, raw: &str) -> TurnOutcome {
        let intent = parse_utterance(raw);
        if !matches!(intent, VoiceIntent::Empty) {
            self.watch.notify_open("voice");
        }
        let outcome = match intent {
            VoiceIntent::Empty => TurnOutcome::new(raw, false, "empty", String::new(), self.last_tab.clone(), None),
            VoiceIntent::Exit => {
                self.clear_disambig();
                self.clear_focus_spotlight();
                self.set_panel("stopped", "Exiting voice mode", None);
                return TurnOutcome { exit: Some(true), ..TurnOutcome::new(raw, true, "control", "Exiting voice mode".into(), self.last_tab.clone(), None) };
            }
            VoiceIntent::Stop => {
                self.clear_disambig();
                self.clear_focus_spotlight();
                self.set_panel("listening", "Stopped — ready for next command", None);
                return TurnOutcome::new(raw, true, "control", "Stopped".into(), self.last_tab.clone(), None);
            }
            VoiceIntent::EscalateFallback { clarification } => {
                self.clear_focus_spotlight();
                self.handle_escalate_fallback(raw, clarification.as_deref())
            }
            VoiceIntent::PickChoice { index, raw: choice_raw } => {
                self.clear_focus_spotlight();
                self.handle_pick_choice(raw, index, &choice_raw)
            }
            other => {
                if self.last_disambig.is_some() {
                    let active = self.active_target(false);
                    if self.last_disambig.as_ref().is_some_and(|d| !disambig_matches_active(d, &active)) {
                        self.clear_disambig();
                    }
                }
                if let Some(d) = self.last_disambig.as_ref() {
                    let candidate_q = match &other {
                        VoiceIntent::ClickTarget { target, .. } | VoiceIntent::FocusDom { target, .. } | VoiceIntent::Select { target, .. } => Some(target.as_str()),
                        _ => None,
                    };
                    if let Some(q) = candidate_q {
                        if let Some(idx) = match_choice_by_label(&d.choices, raw).or_else(|| match_choice_by_label(&d.choices, q)) {
                            let out = self.handle_pick_choice(raw, idx, q);
                            self.set_panel("listening", &out.message, None);
                            return out;
                        }
                        if is_disambig_refinement(raw) {
                            let out = self.handle_escalate_fallback(raw, Some(raw));
                            self.set_panel("listening", &out.message, None);
                            return out;
                        }
                    }
                }
                self.clear_disambig();
                if !matches!(&other, VoiceIntent::PressKey { key } if key.web == "Enter") {
                    self.clear_focus_spotlight();
                }
                match other {
                    VoiceIntent::Scroll { value } => self.handle_scroll(raw, &value),
                    VoiceIntent::HistoryNav { dir } => self.handle_history(raw, dir),
                    VoiceIntent::PressKey { key } => self.handle_press_key(raw, &key),
                    VoiceIntent::TypeText { text } => self.handle_type_text(raw, &text),
                    VoiceIntent::MouseClick { target, within, double, right } => self.handle_mouse_click(raw, target.as_deref(), within.as_deref(), double, right),
                    VoiceIntent::FocusDom { target, role_hint, within, press_enter, explicit_find } => {
                        self.handle_focus_dom(raw, &target, role_hint.as_deref(), within.as_deref(), press_enter, explicit_find)
                    }
                    VoiceIntent::OpenUrl { url } => self.handle_open_url(raw, &url),
                    VoiceIntent::AppAction { launch, app } => self.handle_app_action(raw, launch, &app),
                    VoiceIntent::Fill { target, role_hint, within, value, submit } => {
                        self.handle_fill(raw, &target, role_hint.as_deref(), within.as_deref(), &value, submit)
                    }
                    VoiceIntent::Select { target, within, value } => self.handle_select(raw, &target, within.as_deref(), &value),
                    VoiceIntent::ClickTarget { target, role_hint, within } => self.handle_click_target(raw, &target, role_hint.as_deref(), within.as_deref()),
                    VoiceIntent::Empty | VoiceIntent::Exit | VoiceIntent::Stop | VoiceIntent::EscalateFallback { .. } | VoiceIntent::PickChoice { .. } => unreachable!(),
                }
            }
        };
        if outcome.exit != Some(true) {
            self.set_panel("listening", &outcome.message, None);
        }
        outcome
    }

    pub(super) fn process_event_line(&mut self, line: &str) -> Option<TurnOutcome> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed)
            && let Some(kind) = v.get("type").and_then(Value::as_str)
        {
            match kind {
                "ready" => {
                    let bk = v["backend"].as_str().unwrap_or("CPU");
                    self.set_panel("listening", &format!("Listening ({bk}) — speak a command"), None);
                    return None;
                }
                "speech_start" => {
                    self.set_panel("listening", "Hearing...", None);
                    return None;
                }
                "error" => {
                    self.set_panel("failed", v["message"].as_str().unwrap_or("STT error"), None);
                    return None;
                }
                "utterance" => {
                    let text = v["text"].as_str().unwrap_or_default().trim();
                    if text.is_empty() {
                        self.set_panel("listening", "Listening — speak a command", None);
                        return None;
                    }
                    return Some(self.handle_utterance(text));
                }
                _ => return None,
            }
        }
        Some(self.handle_utterance(trimmed))
    }

    pub(super) fn shutdown(&mut self) {
        self.clear_disambig();
        self.clear_focus_spotlight();
        if self.cfg.close_owned && let Some(b) = self.browse.as_mut() {
            for t in self.owned_tabs.drain(..) {
                crate::browse::act::tabs::close_tab(b, &t);
            }
        }
        if self.cfg.use_panel && panel::enabled() {
            panel::close();
        }
        self.browse = None;
        if let Some(d) = self.desktop.as_ref() {
            d.shutdown();
        }
        self.watch.wait_idle(std::time::Duration::from_millis(2500));
    }
}

#[cfg(test)]
mod tests;
