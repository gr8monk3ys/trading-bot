//! The daily strategies, behind the same two calls as in Python (ADR 0001):
//! `prepare` reads bars strictly before the session, `decide` returns orders.
//! Each one mirrors the file of the same name in strategies/.

use crate::numeric::{change_std, mean, tail, wilder_rsi};
use crate::Market;

/// Share of cash a buy may use, so costs still fit (0.995 in the strategies).
const CASH_LIMIT: f64 = 0.995;

#[derive(Clone, Copy)]
pub struct Order {
    pub symbol: usize,
    /// Whole shares, positive to buy and negative to sell.
    pub quantity: f64,
}

pub struct View {
    pub equity: f64,
    pub cash: f64,
    /// Signed shares per symbol; zero when flat.
    pub held: Vec<f64>,
}

pub trait Strategy {
    fn prepare(&mut self, market: &Market, session: usize);
    fn decide(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        view: &View,
        orders: &mut Vec<Order>,
    );
}

#[derive(Clone, Copy, PartialEq)]
enum Signal {
    None,
    Enter,
    Exit,
}

/// strategies/swing_rsi_strategy.py
pub struct Swing {
    rsi_period: f64,
    entry_rsi: f64,
    trend_days: usize,
    exit_days: usize,
    target_gross: f64,
    signals: Vec<Signal>,
}

impl Swing {
    pub fn new(p: &[f64], symbols: usize) -> Self {
        Swing {
            rsi_period: p[0],
            entry_rsi: p[1],
            trend_days: p[2] as usize,
            exit_days: p[3] as usize,
            target_gross: p[4],
            signals: vec![Signal::None; symbols],
        }
    }

    fn signal(&self, history: &[f64]) -> Signal {
        if history.len() < self.trend_days || history.is_empty() {
            return Signal::None;
        }
        let window = tail(history, self.trend_days + 60);
        let last = window[window.len() - 1];
        if last > mean(tail(window, self.exit_days)) {
            Signal::Exit
        } else if last > mean(tail(window, self.trend_days))
            && wilder_rsi(window, self.rsi_period) < self.entry_rsi
        {
            Signal::Enter
        } else {
            Signal::None
        }
    }
}

impl Strategy for Swing {
    fn prepare(&mut self, market: &Market, session: usize) {
        for symbol in 0..market.symbols {
            self.signals[symbol] = self.signal(market.history(symbol, session));
        }
    }

    fn decide(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        view: &View,
        orders: &mut Vec<Order>,
    ) {
        let held = view.held[symbol];
        let quantity = match self.signals[symbol] {
            Signal::Exit if held > 0.0 => -held,
            Signal::Enter if held == 0.0 => {
                let price = market.mark(symbol, session);
                let slot = view.equity * self.target_gross / market.symbols as f64;
                (slot / price)
                    .trunc()
                    .min((view.cash * CASH_LIMIT / price).trunc())
                    .max(0.0)
            }
            _ => return,
        };
        orders.push(Order { symbol, quantity });
    }
}

/// First session of a month, retried daily until some symbol has enough history.
struct Monthly {
    last: Option<i32>,
    due: bool,
    /// Sells for every symbol go out on the session's first decision.
    sells_sent: bool,
}

impl Monthly {
    fn new() -> Self {
        Monthly {
            last: None,
            due: false,
            sells_sent: false,
        }
    }
    fn start(&mut self, month: i32) -> bool {
        self.due = self.last != Some(month);
        self.sells_sent = false;
        self.due
    }
    fn finish(&mut self, month: i32, any_ready: bool) {
        if any_ready {
            self.last = Some(month);
        } else {
            self.due = false;
        }
    }
}

/// strategies/trend_following_strategy.py
pub struct Trend {
    lookback: usize,
    target_gross: f64,
    /// Some(true) in trend, Some(false) out, None without enough history.
    signals: Vec<Option<bool>>,
    monthly: Monthly,
}

impl Trend {
    pub fn new(p: &[f64], symbols: usize) -> Self {
        Trend {
            lookback: p[0] as usize,
            target_gross: p[1],
            signals: vec![None; symbols],
            monthly: Monthly::new(),
        }
    }
}

impl Strategy for Trend {
    fn prepare(&mut self, market: &Market, session: usize) {
        let month = market.months[session];
        if !self.monthly.start(month) {
            return;
        }
        for symbol in 0..market.symbols {
            let closes = market.history(symbol, session);
            self.signals[symbol] = (closes.len() > self.lookback).then(|| {
                let past = closes[closes.len() - 1 - self.lookback];
                past > 0.0 && closes[closes.len() - 1] / past - 1.0 > 0.0
            });
        }
        let ready = self.signals.iter().any(Option::is_some);
        self.monthly.finish(month, ready);
    }

    fn decide(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        view: &View,
        orders: &mut Vec<Order>,
    ) {
        if !self.monthly.due {
            return;
        }
        if !self.monthly.sells_sent {
            self.monthly.sells_sent = true;
            for (s, &held) in view.held.iter().enumerate() {
                if held > 0.0 && self.signals[s] == Some(false) {
                    orders.push(Order {
                        symbol: s,
                        quantity: -held,
                    });
                }
            }
            if !orders.is_empty() {
                return;
            }
        }
        if self.signals[symbol] != Some(true) || view.held[symbol] != 0.0 {
            return;
        }
        let slot = view.equity * self.target_gross / market.symbols as f64;
        let price = market.mark(symbol, session);
        let quantity = (slot.min(view.cash * CASH_LIMIT) / price).trunc();
        if quantity > 0.0 {
            orders.push(Order { symbol, quantity });
        }
    }
}

/// strategies/vol_managed_strategy.py
pub struct VolManaged {
    lookback: usize,
    target_vol: f64,
    band: f64,
    target_gross: f64,
    /// Fraction of a full slot to hold; None without enough history.
    weights: Vec<Option<f64>>,
    monthly: Monthly,
}

impl VolManaged {
    pub fn new(p: &[f64], symbols: usize) -> Self {
        VolManaged {
            lookback: p[0] as usize,
            target_vol: p[1],
            band: p[2],
            target_gross: p[3],
            weights: vec![None; symbols],
            monthly: Monthly::new(),
        }
    }
}

impl Strategy for VolManaged {
    fn prepare(&mut self, market: &Market, session: usize) {
        let month = market.months[session];
        if !self.monthly.start(month) {
            return;
        }
        for symbol in 0..market.symbols {
            let closes = market.history(symbol, session);
            self.weights[symbol] = (closes.len() > self.lookback).then(|| {
                let vol = change_std(closes, self.lookback) * 252f64.sqrt();
                if vol <= 0.0 {
                    1.0
                } else {
                    (self.target_vol / vol).min(1.0)
                }
            });
        }
        let ready = self.weights.iter().any(Option::is_some);
        self.monthly.finish(month, ready);
    }

    fn decide(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        view: &View,
        orders: &mut Vec<Order>,
    ) {
        if !self.monthly.due {
            return;
        }
        let slot = view.equity * self.target_gross / market.symbols as f64;
        if !self.monthly.sells_sent {
            self.monthly.sells_sent = true;
            for (s, &held) in view.held.iter().enumerate() {
                let Some(weight) = self.weights[s].filter(|_| held > 0.0) else {
                    continue;
                };
                let price = market.mark(s, session);
                let excess = held - (slot * weight / price).trunc();
                if excess > slot / price * self.band {
                    orders.push(Order {
                        symbol: s,
                        quantity: -excess,
                    });
                }
            }
            if !orders.is_empty() {
                return;
            }
        }
        let Some(weight) = self.weights[symbol] else {
            return;
        };
        let (price, held) = (market.mark(symbol, session), view.held[symbol]);
        let add = (slot * weight / price).trunc() - held;
        if add > slot / price * self.band || (held == 0.0 && add > 0.0) {
            let quantity = add.min((view.cash * CASH_LIMIT / price).trunc());
            if quantity > 0.0 {
                orders.push(Order { symbol, quantity });
            }
        }
    }
}

/// `BaseStrategy._daily_intents` on signals worked out beforehand (1 buy, -1 short):
/// enter when flat, exit on the opposite signal, never reverse in one session.
pub struct Signals<'a> {
    size: f64,
    size_from_cash: bool,
    signals: &'a [i8],
}

impl<'a> Signals<'a> {
    pub fn new(p: &[f64], signals: &'a [i8]) -> Self {
        Signals {
            size: p[0],
            size_from_cash: p[1] != 0.0,
            signals,
        }
    }
}

impl Strategy for Signals<'_> {
    fn prepare(&mut self, _: &Market, _: usize) {}

    fn decide(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        view: &View,
        orders: &mut Vec<Order>,
    ) {
        let buying = match self.signals[symbol * market.sessions + session] {
            1 => true,
            -1 => false,
            _ => return,
        };
        let price = market.mark(symbol, session);
        let base = if self.size_from_cash {
            view.cash
        } else {
            view.equity
        };
        let mut quantity = (base * self.size / price).trunc();
        if buying {
            quantity = quantity.min((view.cash / price).trunc());
        }
        if quantity <= 0.0 {
            return;
        }
        let held = view.held[symbol];
        if held == 0.0 {
            let quantity = if buying { quantity } else { -quantity };
            orders.push(Order { symbol, quantity });
        } else if (held < 0.0) == buying {
            orders.push(Order {
                symbol,
                quantity: -held,
            });
        }
    }
}
