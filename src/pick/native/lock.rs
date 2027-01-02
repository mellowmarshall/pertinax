use super::engine::NativeSetEngine;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq, Eq)]
pub enum AcquireErr {
    Busy,
    Poisoned,
}

pub struct LockedEngine<T> {
    busy: Mutex<bool>,
    cv: Condvar,
    inner: Mutex<T>,
}

pub struct EnginePermit<'a, T> {
    owner: &'a LockedEngine<T>,
    guard: Option<std::sync::MutexGuard<'a, T>>,
}

impl<T> std::ops::Deref for EnginePermit<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.guard.as_ref().unwrap()
    }
}

impl<T> std::ops::DerefMut for EnginePermit<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().unwrap()
    }
}

impl<T> Drop for EnginePermit<'_, T> {
    fn drop(&mut self) {
        self.guard.take();
        if let Ok(mut b) = self.owner.busy.lock() {
            *b = false;
            self.owner.cv.notify_one();
        }
    }
}

impl<T> LockedEngine<T> {
    pub fn new(engine: T) -> LockedEngine<T> {
        LockedEngine { busy: Mutex::new(false), cv: Condvar::new(), inner: Mutex::new(engine) }
    }

    pub fn is_poisoned(&self) -> bool {
        self.busy.is_poisoned() || self.inner.is_poisoned()
    }

    pub fn acquire(&self, timeout: Duration) -> Result<EnginePermit<'_, T>, AcquireErr> {
        let deadline = Instant::now() + timeout;
        let mut busy = self.busy.lock().map_err(|_| AcquireErr::Poisoned)?;
        while *busy {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(AcquireErr::Busy);
            }
            let (g, res) = self.cv.wait_timeout(busy, rem).map_err(|_| AcquireErr::Poisoned)?;
            busy = g;
            if res.timed_out() && *busy {
                return Err(AcquireErr::Busy);
            }
        }
        *busy = true;
        drop(busy);
        match self.inner.lock() {
            Ok(guard) => Ok(EnginePermit { owner: self, guard: Some(guard) }),
            Err(_) => {
                if let Ok(mut b) = self.busy.lock() {
                    *b = false;
                    self.cv.notify_one();
                }
                Err(AcquireErr::Poisoned)
            }
        }
    }
}

pub struct ServerState {
    pub engine: LockedEngine<NativeSetEngine>,
    pub manifest_raw: Vec<u8>,
    health_base: serde_json::Value,
    pub cached_graphs: AtomicI32,
    last_error: Mutex<Option<String>>,
}

impl ServerState {
    pub fn new(engine: NativeSetEngine) -> ServerState {
        let manifest_raw = engine.manifest_raw.clone();
        let health_base = engine.healthz_json();
        let cached = engine.cached_graphs();
        ServerState {
            engine: LockedEngine::new(engine),
            manifest_raw,
            health_base,
            cached_graphs: AtomicI32::new(cached),
            last_error: Mutex::new(None),
        }
    }

    pub fn healthz_json(&self) -> serde_json::Value {
        let mut v = self.health_base.clone();
        if let Some(obj) = v.as_object_mut() {
            obj.insert("cached_graphs".into(), serde_json::json!(self.cached_graphs.load(Ordering::Relaxed)));
            if self.engine.is_poisoned() {
                obj.insert("ok".into(), serde_json::json!(false));
                obj.insert("last_error".into(), serde_json::json!("engine_poisoned"));
            } else {
                let err = self.last_error.lock().ok().and_then(|g| g.clone());
                obj.insert("last_error".into(), serde_json::json!(err));
            }
        }
        v
    }

    pub fn set_last_error(&self, err: Option<String>) {
        if let Ok(mut g) = self.last_error.lock() {
            *g = err;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn locked_engine_distinguishes_poisoned_from_busy() {
        let eng = Arc::new(LockedEngine::new(42u32));
        assert!(!eng.is_poisoned());
        let e2 = Arc::clone(&eng);
        let _ = std::thread::spawn(move || {
            let _g = e2.acquire(Duration::from_millis(100)).unwrap();
            panic!("intentional test panic");
        })
        .join();
        assert!(eng.is_poisoned());
        assert_eq!(eng.acquire(Duration::from_millis(50)).err(), Some(AcquireErr::Poisoned));
    }
}
