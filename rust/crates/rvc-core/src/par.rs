//! Independent work split over the CPU's threads. Each piece is computed exactly as it would be
//! on one thread, so results do not depend on the split.
//!
//! The threads are started once and kept (a small pool, std only): creating a thread costs about
//! 0.3 ms on a Windows machine with security software hooking thread creation, so spawning 32
//! threads per call ate most of what splitting a 20 ms job gained. The caller works too, and every
//! call waits until all its jobs are done before it returns (also when one panics), which is what
//! lets the jobs borrow the caller's data.

use std::{
    any::Any,
    cell::Cell,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        mpsc::{self, Receiver, Sender},
    },
};

/// Threads available to the process.
pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Run every job, on the pool and the calling thread, and return when all are done. A panic in
/// any job is raised again here once the others have finished. Called from inside a pool job, the
/// jobs run one after another on that thread (a pool thread waiting for the pool could deadlock).
pub fn run_all<'a>(jobs: Vec<Box<dyn FnOnce() + Send + 'a>>) {
    let mut jobs = jobs.into_iter();
    let Some(first) = jobs.next() else { return };
    let rest: Vec<_> = jobs.collect();
    if rest.is_empty() || IN_POOL.get() {
        first();
        rest.into_iter().for_each(|job| job());
        return;
    }
    let latch = Arc::new(Latch::new(rest.len()));
    let pool = pool();
    for job in rest {
        let latch = latch.clone();
        let wrapped: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            let result = panic::catch_unwind(AssertUnwindSafe(job));
            latch.done(result.err());
        });
        // SAFETY: the job may borrow data that lives for 'a, which ends after this call returns;
        // this call does not return (nor unwind: the caller's own job is caught below) before the
        // latch has counted every job as finished, so no job outlives what it borrows.
        let wrapped: Job = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Job>(wrapped) };
        pool.sender.lock().expect("pool sender poisoned").send(wrapped).expect("pool threads are gone");
    }
    let own = panic::catch_unwind(AssertUnwindSafe(first));
    let others = latch.wait();
    if let Some(payload) = own.err().or(others) {
        panic::resume_unwind(payload);
    }
}

/// Run `f(first_row, block)` over contiguous blocks of `out`, each a whole number of rows of
/// `row` values and at least `min_rows` rows (the last may be shorter), one block per thread.
/// Small inputs run on the calling thread.
pub fn rows_mut<T: Send>(out: &mut [T], row: usize, min_rows: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    assert!(row > 0 && out.len() % row == 0, "{} values are not rows of {row}", out.len());
    let rows = out.len() / row;
    let blocks = threads().min(rows / min_rows.max(1)).max(1);
    if blocks == 1 {
        f(0, out);
        return;
    }
    let per = rows.div_ceil(blocks);
    let f = &f;
    let jobs = out
        .chunks_mut(per * row)
        .enumerate()
        .map(|(b, block)| Box::new(move || f(b * per, block)) as Box<dyn FnOnce() + Send + '_>)
        .collect();
    run_all(jobs);
}

type Job = Box<dyn FnOnce() + Send + 'static>;

struct Pool {
    sender: Mutex<Sender<Job>>,
}

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        // the caller of run_all is the last worker
        for i in 0..threads().saturating_sub(1).max(1) {
            let receiver = receiver.clone();
            std::thread::Builder::new()
                .name(format!("rvc-par-{i}"))
                .spawn(move || worker(&receiver))
                .expect("could not start a pool thread");
        }
        Pool { sender: Mutex::new(sender) }
    })
}

fn worker(receiver: &Mutex<Receiver<Job>>) {
    IN_POOL.set(true);
    loop {
        let job = match receiver.lock() {
            Ok(r) => r.recv(),
            Err(_) => return,
        };
        match job {
            Ok(job) => job(), // jobs catch their own panics
            Err(_) => return,
        }
    }
}

/// Counts finished jobs; keeps the first panic.
struct Latch {
    state: Mutex<(usize, Option<Box<dyn Any + Send>>)>,
    zero: Condvar,
}

impl Latch {
    fn new(count: usize) -> Self {
        Self { state: Mutex::new((count, None)), zero: Condvar::new() }
    }

    fn done(&self, panic: Option<Box<dyn Any + Send>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 -= 1;
        if state.1.is_none() {
            state.1 = panic;
        }
        if state.0 == 0 {
            self.zero.notify_all();
        }
    }

    fn wait(&self) -> Option<Box<dyn Any + Send>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.0 > 0 {
            state = self.zero.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.1.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn every_row_is_visited_once_with_its_index() {
        for (rows, min) in [(0usize, 1usize), (1, 1), (7, 1), (1000, 3), (100_000, 1000)] {
            let mut out = vec![0usize; rows * 3];
            rows_mut(&mut out, 3, min, |first, block| {
                for (i, r) in block.chunks_exact_mut(3).enumerate() {
                    for x in r {
                        *x += first + i + 1;
                    }
                }
            });
            assert!(out.chunks_exact(3).enumerate().all(|(i, r)| r.iter().all(|&x| x == i + 1)), "{rows} rows");
        }
    }

    #[test]
    fn jobs_borrow_and_all_finish_before_return() {
        let counter = AtomicUsize::new(0);
        for _ in 0..50 {
            let jobs = (0..40).map(|_| Box::new(|| { counter.fetch_add(1, Ordering::Relaxed); }) as Box<dyn FnOnce() + Send + '_>).collect();
            run_all(jobs);
        }
        assert_eq!(counter.load(Ordering::Relaxed), 2000);
    }

    #[test]
    fn nested_calls_and_concurrent_callers_do_not_deadlock() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut out = vec![0u32; 64];
                    rows_mut(&mut out, 1, 1, |_, block| {
                        // a pool job splitting its own work again
                        let mut inner = vec![1u32; 100];
                        rows_mut(&mut inner, 1, 1, |_, b| b.iter_mut().for_each(|x| *x += 1));
                        block.iter_mut().for_each(|x| *x = inner.iter().sum());
                    });
                    total.fetch_add(out.iter().map(|&x| x as usize).sum(), Ordering::Relaxed);
                });
            }
        });
        assert_eq!(total.load(Ordering::Relaxed), 4 * 64 * 200);
    }

    #[test]
    fn a_panicking_job_panics_the_caller_after_the_rest_finish() {
        let finished = AtomicUsize::new(0);
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            let mut jobs: Vec<Box<dyn FnOnce() + Send + '_>> =
                (0..10).map(|_| Box::new(|| { finished.fetch_add(1, Ordering::Relaxed); }) as Box<dyn FnOnce() + Send + '_>).collect();
            jobs.push(Box::new(|| panic!("job failed")));
            run_all(jobs);
        }));
        assert!(result.is_err());
        assert_eq!(finished.load(Ordering::Relaxed), 10);
        // the pool still works afterwards
        let mut out = vec![0u8; 1000];
        rows_mut(&mut out, 1, 1, |_, b| b.fill(1));
        assert!(out.iter().all(|&x| x == 1));
    }
}
