//! The daily backtest loop, for sweeps over thousands of settings (ADR 0014).
//!
//! `engine/backtest_core.py` lays the bars out as arrays and calls [`backtest_run`].
//! `run_backtest` in Python stays the reference: this must produce the same
//! fills and equity, and `tests/unit/engine/test_backtest_core.py` compares them.
//! Arithmetic therefore keeps Python's order of operations, down to summing the
//! way numpy does, because sizing truncates to whole shares.

mod broker;
mod numeric;
mod rng;
mod strategy;

use broker::{Broker, Fill};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice::from_raw_parts;
use strategy::{Signals, Strategy, Swing, Trend, View, VolManaged};

/// Bars as arrays. Per-session tables are `symbols` rows of `sessions` values.
#[repr(C)]
pub struct RawMarket {
    symbols: usize,
    sessions: usize,
    /// Start of each symbol's bars in `closes` and `volumes`; `symbols + 1` values.
    offsets: *const usize,
    closes: *const f64,
    volumes: *const f64,
    /// Bars strictly before each session: all a strategy may look at.
    seen: *const u32,
    /// Price each session trades and is valued at; NaN before the first bar.
    marks: *const f64,
    /// `year * 12 + month` of each session.
    months: *const i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Costs {
    /// Flat cost per fill in basis points; NaN selects the dynamic model.
    fixed_bps: f64,
    slippage_multiplier: f64,
    partial_fill_multiplier: f64,
    reject_probability: f64,
    min_latency_ms: u32,
    max_latency_ms: u32,
    max_quantity: f64,
    /// numpy PCG64 state and increment, each as high then low 64 bits.
    rng: [u64; 4],
}

pub struct Market<'a> {
    symbols: usize,
    sessions: usize,
    closes: Vec<&'a [f64]>,
    volumes: Vec<&'a [f64]>,
    seen: &'a [u32],
    marks: &'a [f64],
    months: &'a [i32],
}

impl Market<'_> {
    fn seen(&self, symbol: usize, session: usize) -> usize {
        self.seen[symbol * self.sessions + session] as usize
    }
    fn mark(&self, symbol: usize, session: usize) -> f64 {
        self.marks[symbol * self.sessions + session]
    }
    /// Closes strictly before `session`.
    fn history(&self, symbol: usize, session: usize) -> &[f64] {
        &self.closes[symbol][..self.seen(symbol, session)]
    }
    fn volume_history(&self, symbol: usize, session: usize) -> &[f64] {
        &self.volumes[symbol][..self.seen(symbol, session)]
    }
}

/// Walk every session, then liquidate, writing one equity value per session.
fn simulate(
    market: &Market,
    costs: Costs,
    capital: f64,
    strategy: &mut dyn Strategy,
    equity: &mut [f64],
) -> Vec<Fill> {
    let mut broker = Broker::new(costs, capital);
    let mut orders = Vec::new();
    for (session, day) in equity.iter_mut().enumerate() {
        strategy.prepare(market, session);
        // The book only changes when an order is sent, so the view lasts until then.
        let mut view: Option<View> = None;
        for symbol in 0..market.symbols {
            if market.seen(symbol, session) == 0 {
                continue;
            }
            let current = view.get_or_insert_with(|| broker.view(market, session));
            orders.clear();
            strategy.decide(market, session, symbol, current, &mut orders);
            for order in &orders {
                broker.submit(market, session, *order);
                view = None;
            }
        }
        *day = broker.equity(market, session);
    }
    if let Some(last) = market.sessions.checked_sub(1) {
        broker.liquidate(market, last);
        equity[last] = broker.equity(market, last);
    }
    broker.fills
}

/// Run one setting. Returns the number of fills, or -1 if the inputs are unusable
/// or `fills` is too small.
///
/// # Safety
/// Every pointer must be valid for the lengths described on [`RawMarket`];
/// `params` for `param_count`, `signals` for symbols * sessions when strategy is 3,
/// `equity` for `sessions` and `fills` for `fill_capacity`.
#[no_mangle]
pub unsafe extern "C" fn backtest_run(
    raw: *const RawMarket,
    costs: *const Costs,
    capital: f64,
    strategy: u32,
    params: *const f64,
    param_count: usize,
    signals: *const i8,
    equity: *mut f64,
    fills: *mut Fill,
    fill_capacity: usize,
) -> isize {
    let raw = &*raw;
    let (symbols, sessions) = (raw.symbols, raw.sessions);
    let offsets = from_raw_parts(raw.offsets, symbols + 1);
    let columns = |values: *const f64| -> Vec<&[f64]> {
        let all = from_raw_parts(values, offsets[symbols]);
        offsets.windows(2).map(|w| &all[w[0]..w[1]]).collect()
    };
    let market = Market {
        symbols,
        sessions,
        closes: columns(raw.closes),
        volumes: columns(raw.volumes),
        seen: from_raw_parts(raw.seen, symbols * sessions),
        marks: from_raw_parts(raw.marks, symbols * sessions),
        months: from_raw_parts(raw.months, sessions),
    };
    let params = from_raw_parts(params, param_count);
    let equity = std::slice::from_raw_parts_mut(equity, sessions);

    // A panic must not cross into Python.
    let done = catch_unwind(AssertUnwindSafe(|| {
        let mut chosen: Box<dyn Strategy> = match strategy {
            0 => Box::new(Swing::new(params, symbols)),
            1 => Box::new(Trend::new(params, symbols)),
            2 => Box::new(VolManaged::new(params, symbols)),
            3 => Box::new(Signals::new(
                params,
                from_raw_parts(signals, symbols * sessions),
            )),
            _ => return None,
        };
        Some(simulate(&market, *costs, capital, &mut *chosen, equity))
    }));
    match done {
        Ok(Some(made)) if made.len() <= fill_capacity => {
            std::ptr::copy_nonoverlapping(made.as_ptr(), fills, made.len());
            made.len() as isize
        }
        _ => -1,
    }
}
