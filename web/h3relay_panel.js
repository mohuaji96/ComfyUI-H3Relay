/**
 * H3 Relay — left sidebar panel.
 *
 * The phone hands a whole chain to this server and may then be switched off. This
 * panel is the desktop side of that: it reads the same records the phone reads and
 * shows every chain, which segment is being generated, how long it has been running
 * and, when something stops, why.
 *
 * It only reads and issues pause / resume / stop; submitting is the phone's job. No
 * token is involved anywhere — see h3relay/api.py for why the plugin dropped it.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TAB_ID = "h3relay_chains";
const ICON_CLASS = "h3r-tab-icon";
const POLL_MS = 2000;
const REQUEST_TIMEOUT_MS = 6000;

const STATE_TEXT = {
    queued: "排队中",
    running: "生成中",
    paused: "已暂停",
    done: "已完成",
    failed: "失败",
    stopped: "已停止",
    unknown: "未知",
};

const SEG_TEXT = {
    pending: "等待",
    running: "生成中",
    done: "完成",
    failed: "失败",
    stopped: "已停止",
};

const STATE_RANK = { running: 0, queued: 1, paused: 2, failed: 3, done: 4, stopped: 5, unknown: 6 };
const MAX_CARDS = 12;

/**
 * Work first, history after. Active chains keep the server's queue order so the panel
 * reads the same way the queue does; finished ones come newest first, because that is
 * the one you are looking for when a chain stops.
 */
function orderChains(chains) {
    const rank = (record) => STATE_RANK[record.state] ?? STATE_RANK.unknown;
    return [...chains].sort((a, b) => {
        const diff = rank(a) - rank(b);
        if (diff) return diff;
        if (rank(a) <= STATE_RANK.paused) return (a.startedAt || 0) - (b.startedAt || 0);
        return (b.updatedAt || 0) - (a.updatedAt || 0);
    });
}

const TEMPLATE_TEXT = {
    itv_h3_mobile_r2v: "参考生视频",
    itv_h3_mobile_r2v_turbo: "参考二采 Turbo",
    ttv_h3_mobile_frames: "首尾帧 / 文生",
    itv_h3_mobile_guide_turbo: "首尾帧二采 Turbo",
};

const CSS = `
.h3r-root {
    display: flex;
    flex-direction: column;
    gap: 8px;
    height: 100%;
    min-height: 0;
    padding: 10px 10px 14px;
    box-sizing: border-box;
    overflow-y: auto;
    overflow-x: hidden;
    font-size: 12px;
    color: var(--fg-color, #dcdcdc);
}
.h3r-root > * { min-width: 0; max-width: 100%; }
.h3r-bar {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    flex: 0 0 auto;
}
.h3r-bar .h3r-grow { flex: 1 1 auto; }
.h3r-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--descrip-text, #8a8a8a);
    flex: 0 0 auto;
}
.h3r-dot.ok { background: #4caf7d; }
.h3r-dot.warn { background: #d8a13a; }
.h3r-dot.bad { background: #d9534f; }
.h3r-hint {
    color: var(--descrip-text, #8a8a8a);
    font-size: 11px;
    line-height: 1.45;
}
.h3r-btn {
    border: 1px solid var(--border-color, #444);
    background: var(--comfy-input-bg, #2a2a2a);
    color: inherit;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
    line-height: 1.4;
    cursor: pointer;
    white-space: nowrap;
}
.h3r-btn:hover:not([disabled]) { border-color: var(--fg-color, #888); }
.h3r-btn[disabled] { opacity: .45; cursor: default; }
.h3r-btn.danger { color: #e0776f; border-color: #6b3a37; }
.h3r-card {
    border: 1px solid var(--border-color, #3a3a3a);
    border-radius: 8px;
    background: var(--comfy-input-bg, #242424);
    padding: 8px 9px 7px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 0 0 auto;
}
.h3r-card.running { border-color: #3f6d55; }
.h3r-card.failed { border-color: #6b3a37; }
.h3r-top {
    display: flex; align-items: center; gap: 6px;
    min-width: 0;
}
.h3r-name {
    font-weight: 600;
    font-size: 12px;
    min-width: 0;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.h3r-tpl {
    color: var(--descrip-text, #8a8a8a);
    font-size: 10.5px;
    min-width: 0;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.h3r-pill {
    margin-left: auto;
    flex: 0 0 auto;
    font-size: 10.5px;
    padding: 1px 6px;
    border-radius: 999px;
    border: 1px solid var(--border-color, #3a3a3a);
    white-space: nowrap;
}
.h3r-pill.running { color: #7fd6a4; border-color: #3f6d55; }
.h3r-pill.queued { color: #d8b877; border-color: #6b5a34; }
.h3r-pill.paused { color: #d8b877; border-color: #6b5a34; }
.h3r-pill.done { color: #7fd6a4; border-color: #3f6d55; }
.h3r-pill.failed { color: #e0776f; border-color: #6b3a37; }
.h3r-pill.stopped { color: var(--descrip-text, #8a8a8a); }
.h3r-track {
    position: relative;
    height: 4px;
    border-radius: 2px;
    background: rgba(128,128,128,.22);
    overflow: hidden;
}
.h3r-fill {
    position: absolute; inset: 0 auto 0 0;
    background: #4caf7d;
    transition: width .35s ease;
}
.h3r-card.failed .h3r-fill { background: #d9534f; }
.h3r-card.stopped .h3r-fill { background: #7a7a7a; }
.h3r-dots { display: flex; flex-wrap: wrap; gap: 3px; }
.h3r-seg {
    width: 9px; height: 9px; border-radius: 2px;
    background: rgba(128,128,128,.28);
}
.h3r-seg.done { background: #4caf7d; }
.h3r-seg.running { background: #d8a13a; animation: h3r-pulse 1.1s ease-in-out infinite; }
.h3r-seg.failed { background: #d9534f; }
.h3r-seg.stopped { background: #7a7a7a; }
@keyframes h3r-pulse { 0%,100% { opacity: 1 } 50% { opacity: .35 } }
.h3r-line {
    display: flex; align-items: baseline; flex-wrap: wrap; gap: 0 6px;
    color: var(--descrip-text, #9a9a9a);
    font-size: 11px;
    min-width: 0;
}
.h3r-line .h3r-strong { color: var(--fg-color, #dcdcdc); }
.h3r-err {
    color: #e0776f;
    font-size: 11px;
    line-height: 1.4;
    overflow-wrap: anywhere;
    display: -webkit-box;
    -webkit-line-clamp: 4;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.h3r-actions { display: flex; gap: 6px; flex-wrap: wrap; }
.h3r-fold {
    display: flex; align-items: center; gap: 4px;
    color: var(--descrip-text, #8a8a8a);
    font-size: 10.5px;
    cursor: pointer;
    user-select: none;
}
.h3r-detail {
    display: flex; flex-direction: column; gap: 2px;
    border-top: 1px dashed var(--border-color, #3a3a3a);
    padding-top: 5px;
    margin-top: 1px;
}
.h3r-row {
    display: flex; gap: 6px; align-items: baseline;
    font-size: 10.5px;
    color: var(--descrip-text, #9a9a9a);
}
.h3r-row .h3r-idx { width: 16px; text-align: right; flex: 0 0 auto; }
.h3r-row .h3r-st { width: 40px; flex: 0 0 auto; }
.h3r-row .h3r-file {
    flex: 1 1 auto;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    direction: rtl; text-align: left;
}

.h3r-empty {
    text-align: center;
    color: var(--descrip-text, #8a8a8a);
    font-size: 11.5px;
    line-height: 1.6;
    padding: 22px 6px;
}
`;

function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = String(text);
    return node;
}

function clock(ms) {
    if (!Number.isFinite(ms) || ms < 0) return "--:--";
    const total = Math.floor(ms / 1000);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (v) => String(v).padStart(2, "0");
    return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function shortName(record) {
    const prefix = record.prefix || "";
    if (prefix) return prefix;
    return record.chainId || "连拍";
}

/** Segment durations that actually finished, in ms — the basis for the remaining-time guess. */
function finishedDurations(record) {
    const out = [];
    for (const seg of record.segments || []) {
        if (seg.state === "done" && seg.startedAt && seg.finishedAt && seg.finishedAt > seg.startedAt) {
            out.push(seg.finishedAt - seg.startedAt);
        }
    }
    return out;
}

function currentSegment(record) {
    const index = record.segment || 1;
    return (record.segments || []).find((seg) => seg.index === index) || null;
}

class RelayPanel {
    constructor(host) {
        this.host = host;
        this.timer = null;
        this.busy = false;
        this.info = null;
        this.chains = [];
        this.failure = "";
        this.folded = new Set();
        this.pendingStop = new Map();
        this.onVisibility = () => {
            if (document.visibilityState === "visible") this.load();
        };

        this.root = el("div", "h3r-root");
        host.append(this.root);
        this.paint();
        document.addEventListener("visibilitychange", this.onVisibility);
        this.start();
    }

    destroy() {
        this.stop();
        document.removeEventListener("visibilitychange", this.onVisibility);
        this.root?.remove();
    }

    start() {
        this.stop();
        this.load();
        this.timer = setInterval(() => {
            if (document.visibilityState === "visible" && !this.busy) this.load();
        }, POLL_MS);
    }

    stop() {
        if (this.timer) clearInterval(this.timer);
        this.timer = null;
    }

    async request(path, options = {}) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
        try {
            const headers = Object.assign({}, options.headers);
            const response = await api.fetchApi(path, Object.assign({ cache: "no-store", signal: controller.signal }, options, { headers }));
            const body = await response.json().catch(() => ({}));
            if (!response.ok) {
                const error = new Error(body.message || body.error || `HTTP ${response.status}`);
                error.status = response.status;
                error.body = body;
                throw error;
            }
            return body;
        } finally {
            clearTimeout(timer);
        }
    }

    async load() {
        if (this.busy) return;
        this.busy = true;
        try {
            const [info, list] = await Promise.all([
                this.request("/h3relay/info"),
                this.request("/h3relay/chains"),
            ]);
            this.info = info;
            this.chains = list.chains || [];
            this.failure = "";
        } catch (error) {
            this.failure = error.name === "AbortError" ? "服务器没有响应" : (error.message || "读取失败");
        }
        this.busy = false;
        this.paint();
    }

    async control(chainId, action, cancelCurrent) {
        const body = action === "stop" ? JSON.stringify({ cancelCurrent: !!cancelCurrent }) : "{}";
        try {
            await this.request(`/h3relay/chain/${encodeURIComponent(chainId)}/${action}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body,
            });
        } catch (error) {
            this.failure = error.message || "操作失败";
        } finally {
            this.pendingStop.delete(chainId);
            await this.load();
        }
    }

    paint() {
        if (!this.root) return;
        this.root.replaceChildren();
        this.root.append(this.buildBar());
        if (this.failure) {
            const line = el("div", "h3r-err", this.failure);
            this.root.append(line);
        }
        if (!this.chains.length && !this.failure) {
            const empty = el("div", "h3r-empty");
            empty.append(el("div", null, "暂无连拍任务"));
            empty.append(el("div", null, "手机上打开「连拍模式」提交后，这里会显示每一段的进度。"));
            this.root.append(empty);
        } else {
            const ordered = orderChains(this.chains);
            for (const record of ordered.slice(0, MAX_CARDS)) this.root.append(this.buildCard(record));
            if (ordered.length > MAX_CARDS) {
                this.root.append(el("div", "h3r-hint", `还有 ${ordered.length - MAX_CARDS} 条更早的记录，已折叠`));
            }
        }
        this.root.append(this.buildFooter());
    }

    buildBar() {
        const bar = el("div", "h3r-bar");
        const ok = !this.failure && this.info;
        const dot = el("div", "h3r-dot " + (ok ? "ok" : "bad"));
        bar.append(dot);
        const label = this.failure ? "连接异常" : ok ? "已连接" : "读取中";
        bar.append(el("span", "h3r-hint", label));
        bar.append(el("div", "h3r-grow"));
        if (this.info?.version) bar.append(el("span", "h3r-hint", `插件 ${this.info.version}`));
        const refresh = el("button", "h3r-btn", "刷新");
        refresh.onclick = () => this.load();
        refresh.disabled = this.busy;
        bar.append(refresh);
        return bar;
    }

    buildCard(record) {
        const state = record.state || "unknown";
        const card = el("div", `h3r-card ${state}`);

        const top = el("div", "h3r-top");
        top.append(el("span", "h3r-name", shortName(record)));
        const tpl = TEMPLATE_TEXT[record.templateId];
        if (tpl) top.append(el("span", "h3r-tpl", tpl));
        // A pause cannot cut a segment in half — it stops the next one. Until this
        // segment's video is in, say so instead of claiming the card is idle.
        const pendingPause = state === "running" && !!record.pauseRequested;
        const pill = el("span", `h3r-pill ${pendingPause ? "paused" : state}`,
            pendingPause ? "即将暂停" : (STATE_TEXT[state] || state));
        top.append(pill);
        card.append(top);

        const total = record.of || (record.segments || []).length || 1;
        const done = record.done || 0;
        const track = el("div", "h3r-track");
        const fill = el("div", "h3r-fill");
        fill.style.width = `${Math.min(100, Math.round((done / total) * 100))}%`;
        track.append(fill);
        card.append(track);

        const dots = el("div", "h3r-dots");
        for (const seg of record.segments || []) {
            const dot = el("div", `h3r-seg ${seg.state || "pending"}`);
            dot.title = `第 ${seg.index} 段 · ${SEG_TEXT[seg.state] || seg.state || "等待"}`;
            dots.append(dot);
        }
        card.append(dots);

        const line = el("div", "h3r-line");
        line.append(el("span", null, `${record.segment || 1}/${total} 段`));
        const now = Date.now();
        const began = record.startedAt || now;
        if (state === "running" || state === "queued" || state === "paused") {
            line.append(el("span", null, "·"));
            line.append(el("span", "h3r-strong", `已用 ${clock(now - began)}`));
        } else if (record.startedAt && record.updatedAt) {
            line.append(el("span", null, "·"));
            line.append(el("span", null, `共 ${clock(record.updatedAt - record.startedAt)}`));
        }
        if (state === "running") {
            const seg = currentSegment(record);
            if (seg?.startedAt) {
                line.append(el("span", null, "·"));
                line.append(el("span", null, `本段 ${clock(now - seg.startedAt)}`));
            }
            const durations = finishedDurations(record);
            const left = total - done;
            if (durations.length && left > 0) {
                const avg = durations.reduce((a, b) => a + b, 0) / durations.length;
                line.append(el("span", null, "·"));
                line.append(el("span", null, `预计还剩 ${clock(avg * left)}`));
            }
        }
        card.append(line);

        if (record.error) {
            const why = el("div", "h3r-err", record.error);
            why.title = record.error;
            card.append(why);
        }

        const actions = el("div", "h3r-actions");
        const active = state === "queued" || state === "running" || state === "paused";
        if (pendingPause) {
            const withdraw = el("button", "h3r-btn", "继续");
            withdraw.onclick = () => this.control(record.chainId, "resume");
            actions.append(withdraw);
        } else if (state === "running" || state === "queued") {
            const pause = el("button", "h3r-btn", "暂停");
            pause.onclick = () => this.control(record.chainId, "pause");
            actions.append(pause);
        } else if (state === "paused") {
            const resume = el("button", "h3r-btn", "继续");
            resume.onclick = () => this.control(record.chainId, "resume");
            actions.append(resume);
        }
        if (active) {
            const armed = this.pendingStop.get(record.chainId);
            const stop = el("button", "h3r-btn danger", armed ? "确认停止" : "停止");
            stop.onclick = () => {
                if (this.pendingStop.get(record.chainId)) {
                    this.control(record.chainId, "stop", true);
                    return;
                }
                this.pendingStop.set(record.chainId, Date.now());
                stop.textContent = "确认停止";
                setTimeout(() => {
                    if (this.pendingStop.get(record.chainId)) {
                        this.pendingStop.delete(record.chainId);
                        stop.textContent = "停止";
                    }
                }, 4000);
            };
            actions.append(stop);
        }

        const folded = this.folded.has(record.chainId);
        const fold = el("button", "h3r-btn", folded ? "明细 ▸" : "明细 ▾");
        fold.onclick = () => {
            if (this.folded.has(record.chainId)) this.folded.delete(record.chainId);
            else this.folded.add(record.chainId);
            this.paint();
        };
        actions.append(fold);
        card.append(actions);

        if (folded) card.append(this.buildDetail(record));
        return card;
    }

    buildDetail(record) {
        const box = el("div", "h3r-detail");
        for (const seg of record.segments || []) {
            const row = el("div", "h3r-row");
            row.append(el("span", "h3r-idx", String(seg.index).padStart(2, "0")));
            row.append(el("span", "h3r-st", SEG_TEXT[seg.state] || seg.state || "等待"));
            const length = seg.startedAt && seg.finishedAt ? ` ${clock(seg.finishedAt - seg.startedAt)}` : "";
            const file = seg.video ? seg.video.split("/").pop() : (seg.note || "");
            const cell = el("span", "h3r-file", `${file}${length}`);
            if (seg.video) cell.title = seg.video;
            else if (seg.note) cell.title = seg.note;
            row.append(cell);
            box.append(row);
        }
        return box;
    }

    buildFooter() {
        const foot = el("div", "h3r-line");
        const free = this.info?.diskFreeBytes;
        if (Number.isFinite(free)) {
            foot.append(el("span", null, `磁盘剩余 ${(free / 1024 ** 3).toFixed(1)} GB`));
        }
        if (this.info?.busy) {
            foot.append(el("span", null, "·"));
            foot.append(el("span", "h3r-strong", "正在跑"));
        }
        return foot;
    }
}

function installAssets() {
    if (document.querySelector("style[data-h3r]")) return;
    const style = document.createElement("style");
    style.dataset.h3r = "1";
    style.textContent = CSS;
    document.head.append(style);

    // currentColor mask: the icon follows the theme and the selected state on its own.
    let icon = "";
    try {
        icon = new URL("./icons/relay.svg", import.meta.url).href;
    } catch (error) {
        icon = "";
    }
    if (!icon) return;
    const mask = document.createElement("style");
    mask.dataset.h3rIcon = "1";
    mask.textContent = `
.${ICON_CLASS}::before {
    content: "";
    display: inline-block;
    width: 1.15em;
    height: 1.15em;
    background-color: currentColor;
    -webkit-mask: url("${icon}") center / contain no-repeat;
    mask: url("${icon}") center / contain no-repeat;
}`;
    document.head.append(mask);
}

app.registerExtension({
    name: "H3Relay.SidebarPanel",
    async setup() {
        installAssets();
        const manager = app.extensionManager;
        if (!manager?.registerSidebarTab) {
            console.warn("[H3Relay] 当前前端不支持侧栏标签，跳过「连拍」面板");
            return;
        }
        let panel = null;
        manager.registerSidebarTab({
            id: TAB_ID,
            icon: ICON_CLASS,
            title: "连拍",
            tooltip: "连拍任务进度：手机上提交的每一段都在这里",
            type: "custom",
            render(host) {
                Object.assign(host.style, { height: "100%", minHeight: "0", overflow: "hidden" });
                if (host.querySelector(".h3r-root")) return;
                panel?.destroy();
                panel = new RelayPanel(host);
            },
            destroy() {
                panel?.destroy();
                panel = null;
            },
        });
    },
});
