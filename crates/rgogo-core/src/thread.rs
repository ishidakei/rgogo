/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The thread primitives of `engine/thread.h` that `std` does not have as
//! such. Upstream implements them per platform (`win/thread_win.h`,
//! `win/thread.c`, `pthread/thread_pthread.h`, `linux/thread.c`); mutexes
//! and threads map to `std::sync::Mutex` and `std::thread` directly.

use std::sync::{Condvar, Mutex, PoisonError};

/*
 * The type below is ported from win/thread_win.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `gogo_semaphore`: a binary semaphore that starts out free.
///
/// This follows the Windows implementation (`CreateSemaphore(NULL, 1, 1,
/// NULL)`), the one behind the original gogo.dll: the count never exceeds 1,
/// and releasing a free semaphore fails. Upstream's POSIX implementation
/// (`sem_init(.., 0, 1)`) has no maximum; the two only differ when
/// `MPGE_processFrame()` is called again after the stream has ended.
pub struct Semaphore {
    free: Mutex<bool>,
    released: Condvar,
}

impl Semaphore {
    /// `gogo_create_semaphore()`.
    pub fn new() -> Self {
        Self {
            free: Mutex::new(true),
            released: Condvar::new(),
        }
    }

    /// `gogo_lock_semaphore()`: waits until the semaphore is free and takes
    /// it.
    pub fn lock(&self) {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while !*free {
            free = self
                .released
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free = false;
    }

    /// `gogo_unlock_semaphore()`: releases the semaphore, from any thread.
    /// Returns false, as upstream returns non-zero, when it is free already.
    pub fn unlock(&self) -> bool {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        if *free {
            return false;
        }
        *free = true;
        self.released.notify_one();
        true
    }
}

impl Default for Semaphore {
    fn default() -> Self {
        Self::new()
    }
}

/*
 * The function below is ported from win/thread.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// Sets the number of CPUs (when `*cpus` is 0: automatic) and the number of
/// encoding threads to create.
///
/// The count of CPUs comes from `std::thread::available_parallelism()`,
/// where upstream asks the OS (`GetSystemInfo()`, `/proc/cpuinfo`).
///
/// Ported from `gogo_get_cpu_count()` in win/thread.c.
pub fn gogo_get_cpu_count(cpus: &mut i32, threads: &mut i32) {
    if *cpus == 0 {
        // auto
        *cpus = std::thread::available_parallelism()
            .map_or(1, |n| n.get().min(i32::MAX as usize) as i32);
    }
    *threads = if *cpus > 1 { *cpus } else { 1 };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn semaphore_is_binary() {
        let s = Semaphore::new();
        assert!(!s.unlock());
        s.lock();
        assert!(s.unlock());
        assert!(!s.unlock());
        s.lock();
    }

    #[test]
    fn semaphore_wakes_a_waiter() {
        let s = Arc::new(Semaphore::new());
        s.lock();
        let waiter = {
            let s = Arc::clone(&s);
            std::thread::spawn(move || s.lock())
        };
        assert!(s.unlock());
        waiter.join().unwrap();
        assert!(s.unlock());
    }

    #[test]
    fn cpu_count() {
        let (mut cpus, mut threads) = (3, 0);
        gogo_get_cpu_count(&mut cpus, &mut threads);
        assert_eq!((cpus, threads), (3, 3));
        let (mut cpus, mut threads) = (1, 0);
        gogo_get_cpu_count(&mut cpus, &mut threads);
        assert_eq!((cpus, threads), (1, 1));
        let (mut cpus, mut threads) = (0, 0);
        gogo_get_cpu_count(&mut cpus, &mut threads);
        assert!(cpus >= 1 && threads == cpus);
    }
}
