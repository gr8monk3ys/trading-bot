//! Fills, costs and the book: `BacktestBroker` in brokers/backtest/, for the
//! market orders without stops that daily strategies send.

use crate::numeric::{change_std, mean, tail};
use crate::rng::Pcg64;
use crate::strategy::{Order, View};
use crate::{Costs, Market};

const SESSIONS_PER_YEAR: f64 = 252.0;
const BASE_SPREAD_BPS: f64 = 3.0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fill {
    pub session: u32,
    pub symbol: u32,
    /// Shares, positive for a buy and negative for a sell.
    pub quantity: f64,
    pub price: f64,
}

pub struct Broker {
    costs: Costs,
    cash: f64,
    /// (symbol, signed shares) in the order opened, which is the order Python sums them.
    positions: Vec<(usize, f64)>,
    pub fills: Vec<Fill>,
    rng: Pcg64,
}

impl Broker {
    pub fn new(costs: Costs, cash: f64) -> Self {
        Broker {
            costs,
            cash,
            positions: Vec::new(),
            fills: Vec::new(),
            rng: Pcg64::new(costs.rng),
        }
    }

    pub fn equity(&self, market: &Market, session: usize) -> f64 {
        self.positions
            .iter()
            .fold(self.cash, |total, &(symbol, quantity)| {
                total + quantity * market.mark(symbol, session)
            })
    }

    pub fn view(&self, market: &Market, session: usize) -> View {
        let mut held = vec![0.0; market.symbols];
        for &(symbol, quantity) in &self.positions {
            held[symbol] = quantity;
        }
        let equity = self.equity(market, session);
        View {
            equity: if equity == 0.0 { self.cash } else { equity },
            cash: self.cash,
            held,
        }
    }

    pub fn liquidate(&mut self, market: &Market, session: usize) {
        for (symbol, quantity) in self.positions.clone() {
            self.submit(
                market,
                session,
                Order {
                    symbol,
                    quantity: -quantity,
                },
            );
        }
    }

    pub fn submit(&mut self, market: &Market, session: usize, order: Order) {
        let (symbol, buying) = (order.symbol, order.quantity > 0.0);
        let wanted = order.quantity.abs();
        if wanted <= 0.0 || wanted > self.costs.max_quantity {
            return;
        }
        self.rng
            .skip_integer(self.costs.min_latency_ms, self.costs.max_latency_ms);
        if self.rng.random() < self.costs.reject_probability {
            return;
        }
        let slot = self.positions.iter().position(|p| p.0 == symbol);
        let held = slot.map_or(0.0, |i| self.positions[i].1);
        if !buying && held > 0.0 && held < wanted {
            return;
        }
        let price = self.fill_price(market, session, symbol, wanted, buying);
        let filled = self.fill_quantity(market, session, symbol, wanted);
        let cost = filled * price;
        // No margin: a buy has to fit in cash.
        if buying && cost > self.cash {
            return;
        }
        let signed = if buying { filled } else { -filled };
        self.cash += if buying { -cost } else { cost };
        match slot {
            None => self.positions.push((symbol, signed)),
            Some(i) if held + signed == 0.0 => {
                self.positions.remove(i);
            }
            Some(i) => self.positions[i].1 = held + signed,
        }
        self.fills.push(Fill {
            session: session as u32,
            symbol: symbol as u32,
            quantity: signed,
            price,
        });
    }

    /// `_calculate_slippage`: a flat cost, or spread plus square-root impact.
    fn fill_price(
        &self,
        market: &Market,
        session: usize,
        symbol: usize,
        quantity: f64,
        buying: bool,
    ) -> f64 {
        let mid = market.mark(symbol, session);
        let slippage = if self.costs.fixed_bps.is_nan() {
            let spread = mid * (spread_bps(market, session, symbol) / 10000.0);
            let participation = quantity / daily_volume(market, session, symbol);
            let history = market.history(symbol, session);
            let volatility = if history.len() < 20 {
                0.30
            } else {
                change_std(history, 20) * SESSIONS_PER_YEAR.sqrt()
            };
            let impact =
                0.6 * volatility * participation.sqrt() + 0.15 * volatility * participation;
            (spread + mid * impact.min(0.10)) * self.costs.slippage_multiplier
        } else {
            mid * self.costs.fixed_bps / 10000.0
        };
        if buying {
            mid + slippage
        } else {
            mid - slippage
        }
    }

    /// `_simulate_partial_fill`: orders above 10% of daily volume fill in part.
    fn fill_quantity(
        &mut self,
        market: &Market,
        session: usize,
        symbol: usize,
        quantity: f64,
    ) -> f64 {
        let participation = quantity / daily_volume(market, session, symbol);
        let (base, width) = match participation {
            p if p > 0.10 && p < 0.2 => (0.85, 0.10),
            p if (0.2..0.5).contains(&p) => (0.75, 0.15),
            p if (0.5..1.0).contains(&p) => (0.65, 0.15),
            p if p >= 1.0 => (0.5, 0.15),
            _ => return quantity,
        };
        let rate = (base + self.rng.random() * width) * self.costs.partial_fill_multiplier;
        (quantity * rate.clamp(0.05, 1.0)).trunc().max(1.0)
    }
}

fn daily_volume(market: &Market, session: usize, symbol: usize) -> f64 {
    let volumes = market.volume_history(symbol, session);
    if volumes.is_empty() {
        return 1_000_000.0;
    }
    mean(tail(volumes, 20)).max(100_000.0)
}

/// `_calculate_dynamic_spread`: wider for thin, cheap or volatile symbols.
fn spread_bps(market: &Market, session: usize, symbol: usize) -> f64 {
    let history = market.history(symbol, session);
    if history.len() < 10 {
        return BASE_SPREAD_BPS;
    }
    let volume = match mean(tail(market.volume_history(symbol, session), 20)) {
        v if v < 500_000.0 => 2.0,
        v if v < 1_000_000.0 => 1.5,
        v if v > 10_000_000.0 => 0.7,
        _ => 1.0,
    };
    let price = match history[history.len() - 1] {
        p if p < 10.0 => 2.0,
        p if p < 50.0 => 1.3,
        p if p > 500.0 => 0.8,
        _ => 1.0,
    };
    let volatility = match change_std(history, 20) * SESSIONS_PER_YEAR.sqrt() {
        v if v > 0.50 => 2.0,
        v if v > 0.30 => 1.5,
        v if v < 0.15 => 0.8,
        _ => 1.0,
    };
    (BASE_SPREAD_BPS * volume * price * volatility).clamp(1.0, 50.0)
}
