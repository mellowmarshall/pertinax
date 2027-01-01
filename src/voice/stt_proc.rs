use super::cli::{VoiceConfig, emit_outcome};
use super::session::VoiceSession;
use crate::browse::overlay::panel;
use crate::framing::{Line, read_line_bounded};
use crate::mcp::signal::term_requested;
use crate::stdio_rpc::strip_secrets;
use std::io::BufRead;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

const MAX_VOICE_LINE: usize = 64 * 1024;
const GRACEFUL_STOP_MS: u64 = 2_500;

pub(super) struct SttChild {
    child: Child,
    exited: bool,
}

impl SttChild {
    pub(super) fn spawn(cfg: &VoiceConfig) -> Result<SttChild, String> {
        let script = find_stt_script(cfg.stt_bin.as_deref())?;
        let py = std::env::var("PERTINAX_VOICE_PYTHON")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "python3".into());
        let mut cmd = if script.extension().is_some_and(|e| e == "py") {
            let mut c = Command::new(py);
            c.arg(&script);
            c
        } else {
            Command::new(&script)
        };
        cmd.env("GGML_VK_DISABLE", "1")
            .env("VK_ICD_FILENAMES", "/dev/null")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        for (k, v) in [
            ("PERTINAX_VOICE_STT_LIB", &cfg.stt_lib),
            ("PERTINAX_VOICE_STT_MODEL", &cfg.stt_model),
            ("PERTINAX_VOICE_THREADS", &cfg.threads),
            ("PERTINAX_VOICE_SILENCE_MS", &cfg.silence_ms),
        ] {
            if let Some(val) = v {
                cmd.env(k, val);
            }
        }
        Self::spawn_cmd(cmd)
    }

    fn spawn_cmd(mut cmd: Command) -> Result<SttChild, String> {
        strip_secrets(&mut cmd);
        let parent = unsafe { libc::getpid() };
        unsafe {
            cmd.pre_exec(move || {
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM as libc::c_ulong) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    return Err(std::io::Error::other("parent already exited"));
                }
                Ok(())
            });
        }
        let child = cmd.spawn().map_err(|e| format!("failed to start CPU STT runner: {e}"))?;
        Ok(SttChild { child, exited: false })
    }

    pub(super) fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    pub(super) fn shutdown(&mut self) {
        if self.exited {
            return;
        }
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            self.exited = true;
            return;
        }
        let pid = self.child.id() as libc::pid_t;
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(GRACEFUL_STOP_MS);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                self.exited = true;
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.exited = true;
    }
}

impl Drop for SttChild {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn find_stt_script(explicit: Option<&str>) -> Result<PathBuf, String> {
    if let Some(p) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(p);
        return if path.is_file() { Ok(path) } else { Err(format!("STT runner not found at {p}")) };
    }
    if let Ok(p) = std::env::var("PERTINAX_VOICE_STT_BIN")
        && !p.trim().is_empty()
    {
        let path = PathBuf::from(p.trim());
        if path.is_file() {
            return Ok(path);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for cand in [dir.join("pertinax-voice-stt"), dir.join("../voice/voice_stt.py")] {
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    let repo_cand = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("voice/voice_stt.py");
    if repo_cand.is_file() {
        return Ok(repo_cand);
    }
    Err("voice_stt.py not found; pass --stt-bin or set PERTINAX_VOICE_STT_BIN".into())
}

pub(super) fn run_line_loop<R: BufRead + Send + 'static>(session: &mut VoiceSession, mut reader: R) {
    let (tx, rx) = mpsc::sync_channel::<String>(64);
    std::thread::spawn(move || {
        while let Ok(Some(line)) = read_line_bounded(&mut reader, MAX_VOICE_LINE) {
            let Line::Text(line) = line else { continue };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    loop {
        if term_requested() || (session.cfg.use_panel && (panel::is_stopped() || panel::is_dismissed())) {
            break;
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                if let Some(out) = session.process_event_line(&line) {
                    emit_outcome(&out);
                    if out.exit == Some(true) {
                        break;
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Read};

    #[test]
    fn stt_child_strips_secrets_and_sends_sigterm_before_sigkill() {
        unsafe { std::env::set_var("PERTINAX_SECRET_STTTEST", "s3cr3t") };
        let mut cmd = Command::new("sh");
        cmd.args(["-c", r#"printf '%s\n' "${PERTINAX_SECRET_STTTEST:-absent}""#])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = SttChild::spawn_cmd(cmd).unwrap();
        let mut out = String::new();
        child.take_stdout().unwrap().read_to_string(&mut out).unwrap();
        child.shutdown();
        unsafe { std::env::remove_var("PERTINAX_SECRET_STTTEST") };
        assert_eq!(out.trim(), "absent");

        let mut term_cmd = Command::new("sh");
        term_cmd
            .args([
                "-c",
                "trap 'echo got-term; exit 0' TERM; echo ready; while :; do sleep 0.05; done",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut term_child = SttChild::spawn_cmd(term_cmd).unwrap();
        let mut reader = BufReader::new(term_child.take_stdout().unwrap());
        let mut first = String::new();
        reader.read_line(&mut first).unwrap();
        assert_eq!(first.trim(), "ready");
        term_child.shutdown();
        let mut second = String::new();
        let _ = reader.read_line(&mut second);
        assert_eq!(second.trim(), "got-term");
    }
}
