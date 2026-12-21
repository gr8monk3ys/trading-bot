//! Sums, means and deviations rounded exactly as numpy and pandas round them.

/// numpy's pairwise summation for float64.
pub fn sum(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return x.iter().fold(0.0, |total, v| total + v);
    }
    if n <= 128 {
        let mut r: [f64; 8] = x[..8].try_into().unwrap();
        let whole = n - n % 8;
        for block in x[8..whole].chunks_exact(8) {
            for (total, v) in r.iter_mut().zip(block) {
                *total += v;
            }
        }
        let total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return x[whole..].iter().fold(total, |total, v| total + v);
    }
    let mut half = n / 2;
    half -= half % 8;
    sum(&x[..half]) + sum(&x[half..])
}

pub fn mean(x: &[f64]) -> f64 {
    sum(x) / x.len() as f64
}

/// The last `n` values, or all of them when there are fewer.
pub fn tail(x: &[f64], n: usize) -> &[f64] {
    &x[x.len().saturating_sub(n)..]
}

/// pandas `Series.std()` (one degree of freedom) of the last `n` day-over-day changes.
pub fn change_std(closes: &[f64], n: usize) -> f64 {
    let changes: Vec<f64> = tail(closes, n + 1)
        .windows(2)
        .map(|pair| pair[1] / pair[0] - 1.0)
        .collect();
    if changes.len() < 2 {
        return f64::NAN;
    }
    let average = mean(&changes);
    let squares: Vec<f64> = changes.iter().map(|c| (c - average).powi(2)).collect();
    (sum(&squares) / (changes.len() - 1) as f64).sqrt()
}

/// Wilder's RSI of the last value; mirrors `wilder_rsi` in swing_rsi_strategy.py.
pub fn wilder_rsi(closes: &[f64], period: f64) -> f64 {
    if closes.len() < 2 {
        return 50.0;
    }
    let alpha = 1.0 / period;
    let first = closes[1] - closes[0];
    let (mut up, mut down) = (first.max(0.0), (-first).max(0.0));
    for pair in closes[1..].windows(2) {
        let change = pair[1] - pair[0];
        up = (1.0 - alpha) * up + alpha * change.max(0.0);
        down = (1.0 - alpha) * down + alpha * (-change).max(0.0);
    }
    if down <= 0.0 {
        return if up > 0.0 { 100.0 } else { 50.0 };
    }
    100.0 - 100.0 / (1.0 + up / down)
}
