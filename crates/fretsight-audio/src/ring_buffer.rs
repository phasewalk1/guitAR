use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

/// Lock-free Single-Producer Single-Consumer (SPSC) audio ring buffer for zero-allocation
/// handoff between a real-time capture callback (or WAV replay feeder) and the DSP thread.
pub struct AudioRingBuffer;

impl AudioRingBuffer {
    /// Allocate a new lock-free SPSC ring buffer with capacity `capacity_samples` `f32` samples.
    pub fn new(capacity_samples: usize) -> (AudioProducer, AudioConsumer) {
        let cap = capacity_samples.max(256);
        let rb = HeapRb::<f32>::new(cap);
        let (prod, cons) = rb.split();
        (AudioProducer { inner: prod }, AudioConsumer { inner: cons })
    }
}

/// Producer half of the lock-free SPSC audio ring buffer (safe to move into audio callback thread).
pub struct AudioProducer {
    inner: HeapProd<f32>,
}

impl AudioProducer {
    /// Push a slice of mono `f32` samples into the ring buffer without blocking.
    /// Returns the number of samples actually written (may be less than `samples.len()` on overflow).
    #[inline]
    pub fn push_slice(&mut self, samples: &[f32]) -> usize {
        self.inner.push_slice(samples)
    }

    /// Push a single sample; returns `Err(sample)` if full.
    #[inline]
    pub fn try_push(&mut self, sample: f32) -> Result<(), f32> {
        self.inner.try_push(sample)
    }

    /// Number of free slots remaining.
    #[inline]
    pub fn vacant_len(&self) -> usize {
        self.inner.vacant_len()
    }
}

/// Consumer half of the lock-free SPSC audio ring buffer (owned by the DSP analysis thread).
pub struct AudioConsumer {
    inner: HeapCons<f32>,
}

impl AudioConsumer {
    /// Pop up to `dst.len()` samples into `dst` without blocking. Returns count popped.
    #[inline]
    pub fn pop_slice(&mut self, dst: &mut [f32]) -> usize {
        self.inner.pop_slice(dst)
    }

    /// Number of unread samples currently queued in the ring buffer.
    #[inline]
    pub fn occupied_len(&self) -> usize {
        self.inner.occupied_len()
    }

    /// Discard any backlog exceeding `max_keep` samples to bound real-time queuing latency.
    pub fn drop_oldest_to(&mut self, max_keep: usize) -> usize {
        let occ = self.inner.occupied_len();
        if occ > max_keep {
            let to_skip = occ - max_keep;
            self.inner.skip(to_skip)
        } else {
            0
        }
    }
}
