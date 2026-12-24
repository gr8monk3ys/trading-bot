//! numpy's default generator (PCG64), so seeded rejects, partial fills and
//! latencies come out in the same order with the same values as in Python.

const MULTIPLIER: u128 = (2549297995355413924 << 64) | 4865540595714422341;

pub struct Pcg64 {
    state: u128,
    increment: u128,
    /// The unused half of the last 64-bit draw; 32-bit draws come in pairs.
    spare: Option<u32>,
}

impl Pcg64 {
    pub fn new([state_high, state_low, inc_high, inc_low]: [u64; 4]) -> Self {
        let join = |high: u64, low: u64| ((high as u128) << 64) | low as u128;
        Pcg64 {
            state: join(state_high, state_low),
            increment: join(inc_high, inc_low),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let both = self.next_u64();
        self.spare = Some((both >> 32) as u32);
        both as u32
    }

    /// `Generator.random()`: uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Advance past one `Generator.integers(low, high + 1)` draw. Nothing in a
    /// sweep reports the value (a latency), but the draw moves the stream.
    pub fn skip_integer(&mut self, low: u32, high: u32) {
        let span = (high - low) as u64 + 1;
        if span == 1 {
            return;
        }
        // Lemire's method: redraw while the low half falls in the biased zone.
        let biased = (1u64 << 32) % span;
        while u64::from((u64::from(self.next_u32()) * span) as u32) < biased {}
    }
}
