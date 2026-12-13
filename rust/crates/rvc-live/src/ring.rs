//! A fixed-size queue of samples for one writer thread and one reader thread, without locks: the
//! sound card's callbacks must never wait for the converting thread.
//!
//! The samples are stored as their bit patterns in atomics, so no `unsafe` is needed. The writer
//! publishes with a release store of its counter after writing; the reader acquires it before
//! reading, and publishes what it consumed the same way.

use std::sync::{
    Arc,
    atomic::{AtomicU32, AtomicUsize, Ordering},
};

struct Shared {
    slots: Box<[AtomicU32]>,
    /// Samples written so far (never wraps in practice: 2^64 samples).
    written: AtomicUsize,
    /// Samples consumed so far.
    read: AtomicUsize,
}

impl Shared {
    fn len(&self) -> usize {
        self.written.load(Ordering::Acquire) - self.read.load(Ordering::Acquire)
    }
}

/// The writing end.
pub struct Producer(Arc<Shared>);

/// The reading end.
pub struct Consumer(Arc<Shared>);

/// A queue holding at most `capacity` samples.
pub fn channel(capacity: usize) -> (Producer, Consumer) {
    let shared = Arc::new(Shared {
        slots: (0..capacity.max(1)).map(|_| AtomicU32::new(0)).collect(),
        written: AtomicUsize::new(0),
        read: AtomicUsize::new(0),
    });
    (Producer(shared.clone()), Consumer(shared))
}

impl Producer {
    /// Samples queued and not yet read.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `samples`; what does not fit is dropped. Returns how many were stored.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        self.push_iter(samples.iter().copied())
    }

    /// [`push`](Self::push) for samples computed on the fly (mixing channels in a callback).
    pub fn push_iter(&mut self, samples: impl ExactSizeIterator<Item = f32>) -> usize {
        let shared = &*self.0;
        let capacity = shared.slots.len();
        let written = shared.written.load(Ordering::Relaxed);
        let free = capacity - (written - shared.read.load(Ordering::Acquire));
        let count = samples.len().min(free);
        for (i, sample) in samples.take(count).enumerate() {
            shared.slots[(written + i) % capacity].store(sample.to_bits(), Ordering::Relaxed);
        }
        shared.written.store(written + count, Ordering::Release);
        count
    }
}

impl Consumer {
    /// Samples ready to read.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fill `out` from the front of the queue; returns how many samples were there. The rest of
    /// `out` is left alone.
    pub fn pop(&mut self, out: &mut [f32]) -> usize {
        let shared = &*self.0;
        let capacity = shared.slots.len();
        let read = shared.read.load(Ordering::Relaxed);
        let count = out.len().min(shared.written.load(Ordering::Acquire) - read);
        for (i, slot) in out[..count].iter_mut().enumerate() {
            *slot = f32::from_bits(shared.slots[(read + i) % capacity].load(Ordering::Relaxed));
        }
        shared.read.store(read + count, Ordering::Release);
        count
    }

    /// Throw away up to `count` of the oldest samples; returns how many went.
    pub fn skip(&mut self, count: usize) -> usize {
        let shared = &*self.0;
        let read = shared.read.load(Ordering::Relaxed);
        let count = count.min(shared.written.load(Ordering::Acquire) - read);
        shared.read.store(read + count, Ordering::Release);
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_order_across_the_wrap_and_drops_what_does_not_fit() {
        let (mut tx, mut rx) = channel(5);
        assert_eq!(tx.push(&[1.0, 2.0, 3.0]), 3);
        let mut out = [0.0; 2];
        assert_eq!(rx.pop(&mut out), 2);
        assert_eq!(out, [1.0, 2.0]);
        assert_eq!(tx.push(&[4.0, 5.0, 6.0, 7.0, 8.0]), 4);
        assert_eq!(rx.len(), 5);
        let mut out = [-1.0; 8];
        assert_eq!(rx.pop(&mut out), 5);
        assert_eq!(out, [3.0, 4.0, 5.0, 6.0, 7.0, -1.0, -1.0, -1.0]);
        assert!(rx.is_empty() && tx.is_empty());
    }

    #[test]
    fn skip_drops_the_oldest() {
        let (mut tx, mut rx) = channel(8);
        tx.push(&[1.0, 2.0, 3.0]);
        assert_eq!(rx.skip(2), 2);
        let mut out = [0.0; 1];
        assert_eq!(rx.pop(&mut out), 1);
        assert_eq!(out, [3.0]);
        assert_eq!(rx.skip(9), 0);
    }

    #[test]
    fn a_writer_and_a_reader_thread_lose_nothing() {
        let (mut tx, mut rx) = channel(97);
        const TOTAL: usize = 200_000;
        let writer = std::thread::spawn(move || {
            let mut next = 0usize;
            while next < TOTAL {
                let end = (next + 31).min(TOTAL);
                let piece: Vec<f32> = (next..end).map(|v| v as f32).collect();
                next += tx.push(&piece);
                std::thread::yield_now();
            }
        });
        let mut seen = 0usize;
        let mut out = [0.0; 53];
        while seen < TOTAL {
            let n = rx.pop(&mut out);
            for &v in &out[..n] {
                assert_eq!(v, seen as f32);
                seen += 1;
            }
        }
        writer.join().unwrap();
    }
}
