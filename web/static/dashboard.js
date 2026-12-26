"use strict";
// Reads the page's own /api every 30 seconds. Everything is written as text nodes,
// so a symbol or strategy name can never become markup.
const $ = (id) => document.getElementById(id);
const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const usd0 = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const signed = (n, f = usd) => (n > 0 ? "+" : n < 0 ? "\u2212" : "") + f.format(Math.abs(n));
const pct = (n) => (n > 0 ? "+" : n < 0 ? "\u2212" : "") + Math.abs(n).toFixed(2) + "%";
const tone = (n) => (n > 0 ? "up" : n < 0 ? "down" : "");
const plural = (n, word) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`;
const when = (iso, opts) => new Date(iso).toLocaleString("en-US", opts);
const DAY = { month: "short", day: "numeric" };
const localDay = (iso) => new Date(iso + "T00:00");

function el(tag, cls, ...kids) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...kids);
  return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

function showAccount(a) {
  if (a.error) {
    $("equity").textContent = "No account";
    $("today").textContent = a.error === "Broker not connected"
      ? "Add your Alpaca paper keys to .env and restart to see it here."
      : `${a.error}. Trying again shortly.`;
    $("holding").textContent = "";
    return;
  }
  $("equity").textContent = usd.format(a.equity);
  $("today").className = `today ${tone(a.day_pnl)}`;
  $("today").textContent = a.day_pnl
    ? `${a.day_pnl > 0 ? "Up" : "Down"} ${usd.format(Math.abs(a.day_pnl))} today, ${pct(a.day_pnl_pct)}`
    : "No change today";
  $("holding").textContent = `${usd.format(a.cash)} in cash`;
}

function showTape(positions, trades) {
  const item = (symbol, figures, gain) =>
    el("li", "", el("b", "", symbol), el("span", "", figures, " ", el("i", tone(gain), signed(gain))));
  const items = [
    ...positions.map((p) => item(p.symbol, `${p.qty}\u00d7${p.current_price.toFixed(2)}`, p.unrealized_pl)),
    ...trades.map((t) => item(t.symbol, `${t.quantity}\u00d7${t.exit_price.toFixed(2)}`, t.pnl)),
  ];
  $("tape").hidden = items.length === 0;
  $("tapeItems").replaceChildren(...items);
}

function showRows(body, rows, empty) {
  body.replaceChildren(...(rows.length ? rows.map((cells) => {
    const tr = el("tr", "");
    cells.forEach(([main, sub, cls]) => tr.append(el("td", "", el("b", cls || "", main), el("small", "", sub))));
    return tr;
  }) : [el("tr", "", Object.assign(el("td", "empty", empty), { colSpan: 3 }))]));
}

function showPositions(positions) {
  showRows($("positions"), positions.map((p) => [
    [p.symbol, `${plural(p.qty, "share")} at ${usd.format(p.avg_entry_price)}`],
    [usd.format(p.market_value), `now ${usd.format(p.current_price)}`],
    [signed(p.unrealized_pl), pct(p.unrealized_plpc * 100), tone(p.unrealized_pl)],
  ]), "Nothing is held right now.");
}

function showTrades(trades) {
  showRows($("trades"), trades.slice(0, 8).map((t) => [
    [`${t.symbol} ${t.side}`, `${when(t.exit_time, DAY)}, ${t.strategy}`],
    [plural(t.quantity, "share"), `${usd.format(t.entry_price)} to ${usd.format(t.exit_price)}`],
    [signed(t.pnl), pct(t.pnl_pct * 100), tone(t.pnl)],
  ]), "No trade has closed yet. The first one shows up here.");
}

function showRecord(p) {
  const line = (name, value, note, cls) => el("div", "", el("dt", "", name), el("dd", cls || "", value), el("dd", "note", note));
  if (!p.total_trades) {
    $("record").replaceChildren(el("p", "empty", "The record starts with the first closed trade."));
    return;
  }
  const lines = [
    line("Closed trades", p.total_trades.toLocaleString("en-US"), `${p.winning_trades} of them made money`),
    line("Win rate", `${p.win_rate.toFixed(1)}%`, "Share of closed trades that made money"),
    line("Total profit", signed(p.total_pnl), "Every closed trade added up", tone(p.total_pnl)),
    p.avg_win != null && line("Average win", signed(p.avg_win), "Per winning trade", tone(p.avg_win)),
    p.avg_loss != null && line("Average loss", signed(-Math.abs(p.avg_loss)), "Per losing trade", "down"),
    p.profit_factor != null && line("Profit factor", p.profit_factor.toFixed(2), "Dollars won for each dollar lost"),
    p.max_drawdown != null && line("Deepest drop", signed(p.max_drawdown), "Fall from the best point, last 90 days", tone(p.max_drawdown)),
    p.sharpe_ratio != null && line("Sharpe ratio", p.sharpe_ratio.toFixed(2), "Return for the swings taken, last 90 days"),
  ].filter(Boolean);
  $("record").replaceChildren(el("dl", "", ...lines));
}

// ---- Profit chart: the running total as a line, each day's result as a bar under it ----
let days = 90;
let daily = [];

function niceTicks(min, max, count) {
  const raw = (max - min) / count || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.floor(min / step) * step; v < max + step; v += step) ticks.push(v);
  return ticks;
}

function drawChart() {
  const box = $("chart");
  if (!daily.length) {
    $("readout").textContent = "";
    box.replaceChildren(el("p", "empty", "No trade has closed in this time, so there is no profit to draw yet."));
    return;
  }
  let sum = 0;
  const points = daily.map((d) => ({ ...d, day: localDay(d.date), total: (sum += d.pnl) }));
  const trades = daily.reduce((n, d) => n + d.trades, 0);
  const rest = `${signed(sum)} from ${plural(trades, "trade")} since ${points[0].day.toLocaleDateString("en-US", DAY)}.`;
  const say = (p) => $("readout").replaceChildren(...(p
    ? [el("b", "", p.day.toLocaleDateString("en-US", { weekday: "long", ...DAY })), `: ${signed(p.pnl)} from ${plural(p.trades, "trade")}. Running total ${signed(p.total)}.`]
    : [rest]));
  say();

  const W = box.clientWidth, H = 280, BARS = 80, GAP = 22, L = 62, R = 14;
  const totals = [0, ...points.map((p) => p.total)];
  const ticks = niceTicks(Math.min(...totals), Math.max(...totals), W < 500 ? 3 : 4);
  const lo = ticks[0], hi = ticks[ticks.length - 1];
  const start = localDay(daily[0].date) - 864e5, end = new Date().setHours(0, 0, 0, 0);
  const x = (d) => L + ((d - start) / (end - start || 1)) * (W - L - R);
  const y = (v) => 24 + (1 - (v - lo) / (hi - lo)) * (H - 24);
  const biggest = Math.max(...points.map((p) => Math.abs(p.pnl))) || 1;
  const mid = H + GAP + BARS / 2;
  const root = svg("svg", { viewBox: `0 0 ${W} ${H + GAP + BARS + 26}`, height: H + GAP + BARS + 26, role: "img",
    "aria-label": `Running total of realised profit. ${rest}` });

  for (const v of ticks) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 0 ? "zero" : "grid" }),
      svg("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end" }, v < 0 ? "\u2212" + usd0.format(-v) : usd0.format(v)));
  }
  root.append(svg("line", { x1: L, x2: W - R, y1: mid, y2: mid, class: "zero" }),
    svg("text", { x: L - 10, y: mid + 4, "text-anchor": "end" }, "Each day"));
  const barW = Math.max(2, Math.min(12, (W - L - R) / ((end - start) / 864e5) - 2));
  for (const p of points) {
    const h = Math.max(1, (Math.abs(p.pnl) / biggest) * (BARS / 2));
    root.append(svg("rect", { x: x(p.day) - barW / 2, width: barW, height: h, y: p.pnl >= 0 ? mid - h : mid, class: `bar ${tone(p.pnl)}` }));
  }
  const last = points[points.length - 1];
  const path = points.map((p) => `H${x(p.day).toFixed(1)}V${y(p.total).toFixed(1)}`).join("");
  root.append(svg("path", { d: `M${x(start)} ${y(0)}${path}H${x(end)}`, class: "line" }));
  root.append(svg("text", { x: W - R, y: y(last.total) - 12, "text-anchor": "end", class: "end" }, signed(last.total)));

  const labels = W < 500 ? 3 : 6;
  for (let i = 0; i < labels; i++) {
    const d = new Date(+start + ((end - start) * i) / (labels - 1));
    root.append(svg("text", { x: x(d), y: H + GAP + BARS + 22, "text-anchor": i === 0 ? "start" : i === labels - 1 ? "end" : "middle" },
      d.toLocaleDateString("en-US", DAY)));
  }

  const cross = svg("line", { y1: 24, y2: H + GAP + BARS, class: "cross" });
  const dot = svg("circle", { r: 6, class: "dot", cx: x(end), cy: y(last.total) });
  root.append(cross, dot);
  root.addEventListener("pointermove", (e) => {
    const at = e.clientX - root.getBoundingClientRect().left;
    const p = points.reduce((a, b) => (Math.abs(x(b.day) - at) < Math.abs(x(a.day) - at) ? b : a));
    cross.style.visibility = "visible";
    cross.setAttribute("x1", x(p.day)); cross.setAttribute("x2", x(p.day));
    dot.setAttribute("cx", x(p.day)); dot.setAttribute("cy", y(p.total));
    say(p);
  });
  root.addEventListener("pointerleave", () => {
    cross.style.visibility = "";
    dot.setAttribute("cx", x(end)); dot.setAttribute("cy", y(last.total));
    say();
  });
  box.replaceChildren(root);
}

function showMarket(m) {
  const at = (iso) => when(iso, { weekday: "short", hour: "numeric", minute: "2-digit" });
  $("market").textContent = m.error ? "Market hours unavailable"
    : m.is_open ? `Market open${m.next_close ? `, closes ${at(m.next_close)}` : ""}`
    : `Market closed${m.next_open ? `, opens ${at(m.next_open)}` : ""}`;
}

async function get(path) {
  const res = await fetch(`/api/${path}`);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

async function refresh() {
  const [account, positions, trades, record, metrics, market, health] = (await Promise.allSettled(
    ["account", "positions", "trades?limit=20", "performance", `daily-metrics?days=${days}`, "market-status", "health"].map(get)
  )).map((r) => (r.status === "fulfilled" ? r.value : null));
  if (account) showAccount(account);
  if (positions) showPositions(positions.positions);
  if (trades) showTrades(trades.trades);
  if (positions || trades) showTape(positions ? positions.positions : [], trades ? trades.trades : []);
  if (record && !record.error) showRecord(record);
  if (metrics) { daily = metrics.metrics; drawChart(); }
  if (market) showMarket(market);
  const now = new Date().toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  const missing = [account, positions, trades, record, metrics].includes(null);
  $("status").textContent = missing ? `Some figures did not load at ${now}. Trying again shortly.`
    : `Up to date at ${now}.${health ? ` The dashboard has been running for ${health.uptime_human}.` : ""}`;
}

document.querySelectorAll(".ranges button").forEach((button) => button.addEventListener("click", async () => {
  days = Number(button.dataset.days);
  document.querySelectorAll(".ranges button").forEach((b) => b.setAttribute("aria-pressed", b === button));
  try { daily = (await get(`daily-metrics?days=${days}`)).metrics; drawChart(); }
  catch { $("status").textContent = "That range did not load. Trying again shortly."; }
}));
let width = 0;
new ResizeObserver(([entry]) => {
  if (daily.length && entry.contentRect.width !== width) drawChart();
  width = entry.contentRect.width;
}).observe($("chart"));
refresh();
setInterval(refresh, 30000);
