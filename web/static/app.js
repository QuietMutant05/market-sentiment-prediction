startClock($("#clock"));
const EXAMPLES = [
  "$AAPL beats estimates, record iPhone sales, very bullish",
  "Analyst downgraded $NFLX to sell, buying puts",
  "$FB earnings call at 5pm today",
  "Huge rally in $AMZN, breakout above resistance",
];
$("#examples").innerHTML = EXAMPLES.map(e => `<button class="chip" style="cursor:pointer">${esc(e)}</button>`).join("");
$("#examples").addEventListener("click", e => { const c = e.target.closest(".chip"); if (c) { $("#scoreText").value = c.textContent; runScore(); } });

const pct = (x, d = 1) => (x >= 0 ? "+" : "") + (x * 100).toFixed(d) + "%";

async function runScore() {
  const text = $("#scoreText").value.trim(); if (!text) return;
  $("#scoreBtn").disabled = true;
  try {
    const r = await api("/api/score", {text});
    const col = r.label === "Bullish" ? "var(--green)" : r.label === "Bearish" ? "var(--red)" : "var(--text2)";
    let html = `<div class="spread"><div class="mid" style="color:${col}">${r.label}</div><div class="mid">${r.mean > 0 ? "+" : ""}${r.mean.toFixed(2)}</div></div>
      <div class="moodbar" title="−1 very bearish, +1 very bullish"><b style="left:${(r.mean + 1) * 50}%"></b></div>
      <div class="spread faint"><span>Bearish −1</span><span>Bullish +1</span></div>`;
    html += r.items.map(i => `<div class="tweet">${i.tokens.map(([t, v]) => v == null ? esc(t) : `<span class="${v > 0 ? "tok-pos" : "tok-neg"}" title="word score ${v}">${esc(t)}</span>`).join("")}
       <div class="faint">${i.label} · ${i.compound > 0 ? "+" : ""}${i.compound.toFixed(2)}</div></div>`).join("");
    $("#scoreOut").innerHTML = html;
  } catch (e) { $("#scoreOut").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  $("#scoreBtn").disabled = false;
}
$("#scoreBtn").onclick = runScore;
$("#scoreText").addEventListener("keydown", e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) runScore(); });

let S;
async function loadSummary() {
  S = await api("/api/summary");
  const sel = S.models.find(m => m.selected);
  $("#headAcc").textContent = fmtPct(sel.accuracy);
  $("#headSub").textContent = `${sel.name}, chosen on validation`;
  $("#headMcc").textContent = sel.mcc.toFixed(3);
  const items = S.models.filter(m => m.key !== "previous_day_direction").map(m => ({
    label: m.name + (m.selected ? " ★" : ""), value: m.accuracy,
    color: m.selected ? "var(--accent)" : m.key.startsWith("gru") ? "var(--purple)" : "rgba(142,142,147,.8)"}));
  items.push({label: S.published.name, value: S.published.accuracy, color: "var(--orange)"});
  hbars($("#modelBars"), items, {max: .65, fmt: v => fmtPct(v), marker: .5});

  const d = S.data;
  $("#dataKv").innerHTML = `<span class="muted">Stocks</span><b>${d.stocks}</b><span class="muted">Real tweets</span><b>${d.tweets_raw.toLocaleString()}</b>
    <span class="muted">After spam filter</span><b>${d.tweets_after_filtering.toLocaleString()}</b><span class="muted">Test stock-days</span><b>${d.split_sizes_labeled.test.toLocaleString()}</b>
    <span class="muted">Period</span><b>2014 to 2015</b>`;
  const c = S.confident;
  $("#confBox").innerHTML = `<div class="big">${fmtPct(c.accuracy)}</div><div class="muted">right on its ${c.n} most confident calls (top 10%)</div>
    <div class="faint">vs ${fmtPct(c.all_accuracy)} on all ${c.n_all.toLocaleString()} test days</div>`;
  const ring_el = document.createElement("div"); $("#driveBox").append(ring_el);
  ring(ring_el, [{value: S.tweet_feature_share, color: "#0a84ff"}, {value: 1 - S.tweet_feature_share, color: "#8e8e93"}], fmtPct(S.tweet_feature_share, 0), "from tweets", 110, 13);
  const t = document.createElement("div"); t.className = "muted"; t.style.fontSize = "13px";
  t.innerHTML = `Share of the model's decisions that came from tweet signals. The rest came from <b>price history</b>.`;
  $("#driveBox").append(t);
  hbars($("#featBars"), S.features.slice(0, 7).map(f => ({label: f.name, value: f.share, color: f.tweet ? "#0a84ff" : "#8e8e93"})), {fmt: v => fmtPct(v, 0)});

  $("#tk").innerHTML = S.stocks.map(s => `<option>${esc(s)}</option>`).join("");
  $("#tk").value = S.stocks.includes("AAPL") ? "AAPL" : S.stocks[0];
  await loadDays(true);
}

let BT, btKey = "gross";
const BT_SERIES = [
  ["lgbm_tweets_only", "Tweets-only model", "#0a84ff"],
  ["lgbm_price_plus_tweets", "Price + tweets model", "#bf5af2"],
  ["lgbm_price_only", "Price-only model", "#8e8e93"],
];
function drawBT() {
  const series = BT_SERIES.map(([k, n, c]) => ({name: n, color: c, values: BT[`${k}_${btKey}`]}));
  series.push({name: "Just hold all stocks", color: "#ff9f0a", values: BT.equal_weight_hold, dash: "4 4", width: 1.6});
  lineChart($("#btChart"), BT.dates.map(d => d.slice(5)), series, {yFmt: v => pct(v), height: 190});
  $("#btLegend").innerHTML = series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("");
  const b = S.backtest.lgbm_tweets_only;
  $("#btNote").innerHTML = btKey === "gross"
    ? `Tweets-only strategy: <b class="good">${pct(b.gross_total_return)}</b> over ${b.days} trading days before costs.`
    : `After paying 10 basis points per trade it ends at <b class="bad">${pct(b.net_total_return)}</b>. The edge is real but smaller than trading costs.`;
}
$("#btSeg").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return;
  $$("#btSeg button").forEach(x => x.classList.toggle("on", x === b)); btKey = b.dataset.k; drawBT(); });

let DAYS = [];
async function loadDays(pickTweeted) {
  const r = await api(`/api/days?ticker=${encodeURIComponent($("#tk").value)}`);
  DAYS = r.days;
  $("#dt").innerHTML = DAYS.map(d => `<option value="${d.date}">${d.date} · ${d.n_tweets} tweets</option>`).join("");
  const best = pickTweeted ? [...DAYS].sort((a, b) => b.n_tweets - a.n_tweets)[0] : DAYS[0];
  $("#dt").value = best.date;
  await loadDay();
}
async function loadDay() {
  const r = await api(`/api/day?ticker=${encodeURIComponent($("#tk").value)}&date=${encodeURIComponent($("#dt").value)}`);
  const callCol = r.call === "up" ? "var(--green)" : "var(--red)";
  const res = r.actual == null ? `<span class="faint">no next-day price</span>`
    : `<span class="pill ${r.correct ? "g" : "r"}">${r.correct ? "Model was right" : "Model was wrong"}</span>`;
  const f = r.features;
  $("#dayOut").innerHTML = `
    <div class="callbox">
      <div><div class="faint">Model said</div><div class="v" style="color:${callCol}">${r.call === "up" ? "▲ Up" : "▼ Down"}</div><div class="faint">${fmtPct(r.p_up)} chance of up</div></div>
      <div><div class="faint">Next day (${esc(r.next_date)})</div><div class="v" style="color:${r.next_ret > 0 ? "var(--green)" : "var(--red)"}">${r.next_ret == null ? "–" : pct(r.next_ret, 2)}</div><div>${res}</div></div>
      <div><div class="faint">Tweet mood</div><div class="v">${f.sent_mean == null ? "–" : (f.sent_mean > 0 ? "+" : "") + f.sent_mean.toFixed(2)}</div><div class="faint">${f.n_tweets} tweets · attention ${f.attention_z == null ? "–" : (f.attention_z > 0 ? "+" : "") + f.attention_z.toFixed(1) + "σ"}</div></div>
    </div>
    ${r.counted_in_accuracy ? "" : `<div class="faint">Moves smaller than ±0.5% aren't counted in accuracy (StockNet rule).</div>`}
    <div class="faint" style="margin-top:4px">Tweets from that day (most-followed accounts)</div>
    ${r.tweets.length ? r.tweets.map(t => `<div class="tweet">${esc(t.text)}<div class="faint" style="color:${t.compound >= .05 ? "var(--green)" : t.compound <= -.05 ? "var(--red)" : "var(--text3)"}">mood ${t.compound > 0 ? "+" : ""}${t.compound.toFixed(2)}</div></div>`).join("")
      : `<div class="faint">No tweets that day, so the call leaned on price history.</div>`}`;
}
$("#tk").onchange = () => loadDays(true);
$("#dt").onchange = loadDay;
$("#rnd").onclick = async () => {
  $("#tk").value = S.stocks[Math.floor(Math.random() * S.stocks.length)];
  await loadDays(false);
  const tweeted = DAYS.filter(d => d.n_tweets > 0); const pick = (tweeted.length ? tweeted : DAYS)[Math.floor(Math.random() * (tweeted.length || DAYS.length))];
  $("#dt").value = pick.date; loadDay();
};

(async () => {
  try {
    await loadSummary();
    BT = await api("/api/backtest"); drawBT();
    runScore();
  } catch (e) { notify("Couldn't load results", e.message, "var(--red)"); }
})();
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => BT && drawBT(), 150); });
