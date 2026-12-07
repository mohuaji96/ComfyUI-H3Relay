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
const IDLE_POLL_MS = 15000;
// Two ceilings, because a busy server and a broken one look identical from here. A read
// waits behind the loop that is encoding a segment, and behind the browser's own
// connection queue; six seconds turned a working server into "连接异常". Idle answers on
// this machine measure 1–6 ms, so patience costs nothing when nothing is running.
const TIMEOUT_BUSY_MS = 15000;
const TIMEOUT_IDLE_MS = 8000;
// How many reads in a row may miss before the bar admits something is wrong. One miss
// is the loop being busy with a segment, not a broken connection.
const STREAK_BAD = 2;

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
    submitting: "提交中",
    queued: "排队",
    running: "生成中",
    extracting: "取尾帧",
    done: "完成",
    failed: "失败",
    stopped: "已停止",
    unknown: "状态不明",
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
.h3r-btn.on { color: var(--fg-color, #eee); border-color: var(--fg-color, #888); }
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
.h3r-seg.running,
.h3r-seg.submitting,
.h3r-seg.extracting { background: #d8a13a; animation: h3r-pulse 1.1s ease-in-out infinite; }
.h3r-seg.queued { background: #6b5a34; }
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
.h3r-warn {
    color: #d8a13a;
    font-size: 11px;
    line-height: 1.4;
    overflow-wrap: anywhere;
    display: -webkit-box;
    -webkit-line-clamp: 4;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.h3r-actions { display: flex; gap: 6px; flex-wrap: wrap; }
/* The clean sweep asks first: same box as a card, but drawn to be read before it is pressed. */
.h3r-ask {
    border: 1px solid #6b3a37;
    border-radius: 8px;
    background: var(--comfy-input-bg, #242424);
    padding: 8px 9px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    flex: 0 0 auto;
}
.h3r-ask-title {
    font-size: 12px;
    font-weight: 600;
    color: #e0776f;
}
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
/* Row-level tools: small enough to sit beside a segment without pushing it out. */
.h3r-mini {
    flex: 0 0 auto;
    padding: 1px 5px;
    font-size: 10px;
    line-height: 1.5;
    border-radius: 5px;
    border: 1px solid var(--border-color, #4a4a4a);
    background: transparent;
    color: var(--descrip-text, #a8a8a8);
    cursor: pointer;
}
.h3r-mini:hover { color: var(--fg-color, #eee); border-color: var(--fg-color, #eee); }
.h3r-tag {
    flex: 0 0 auto;
    font-size: 9.5px;
    padding: 0 4px;
    border-radius: 4px;
    border: 1px solid var(--border-color, #4a4a4a);
    color: var(--descrip-text, #8a8a8a);
}
.h3r-tag.good { color: #5fa86a; border-color: #3f6d46; }
.h3r-tag.bad { color: #c9675f; border-color: #7a3f3a; }
.h3r-tag.warn { color: #c8a24a; border-color: #7a6630; }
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

/** Why a read failed, in the terms the user can act on. */
function describeReadError(error) {
    if (error && error.name === "AbortError") {
        // Ran out of time. Not the same as a refused connection: this one usually
        // clears itself, so it must not read like a fault. The ceiling that was actually
        // in force is on the error, so the sentence never quotes the wrong number.
        const seconds = Math.round((error.timeoutMs || TIMEOUT_IDLE_MS) / 1000);
        return `读取超时，${seconds} 秒内没有回应`;
    }
    if (error && error.status) {
        // The request layer falls back to "HTTP 500" as the message; repeating that
        // after "服务器报错 500" says the number twice and nothing else.
        const detail = error.message && !/^HTTP \d+$/.test(error.message) ? `：${error.message}` : "";
        return `服务器报错 ${error.status}${detail}`;
    }
    return `连不上服务器：${(error && error.message) || "原因不明"}`;
}

/** Wall-clock time of a timestamp, for saying how old the list on screen is. */
function stamp(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "";
    const at = new Date(ms);
    const pad = (v) => String(v).padStart(2, "0");
    return `${pad(at.getHours())}:${pad(at.getMinutes())}:${pad(at.getSeconds())}`;
}

function shortName(record) {
    const prefix = record.prefix || "";
    if (prefix) return prefix;
    return record.chainId || "连拍";
}

/** Segment durations that actually finished, in ms — the basis for the remaining-time guess. */
function finishedDurations(rows) {
    const out = [];
    for (const seg of rows || []) {
        if (seg.state === "done" && seg.startedAt && seg.finishedAt && seg.finishedAt > seg.startedAt) {
            out.push(seg.finishedAt - seg.startedAt);
        }
    }
    return out;
}

class RelayPanel {
    constructor(host) {
        this.host = host;
        this.timer = null;
        this.busy = false;
        this.info = null;
        this.chains = [];
        this.failure = "";
        // One missed poll is not a broken connection: the server answers these two
        // routes on ComfyUI's own loop, and a generation can hold it for a few seconds.
        // The streak decides whether the bar turns amber or red.
        this.streak = 0;
        // When the last read actually succeeded, so a stale list can say how stale it is.
        this.lastOkAt = 0;
        this.actionError = new Map();
        this.folded = new Set();
        this.details = new Map();
        this.pendingStop = new Map();
        this.pendingDelete = new Map();
        // 清理一次会删掉一批记录，和删除一样必须先问一句：误点一次就全没了，
        // 手机上那二十条任务只剩一张连不上的卡片。
        this.cleanAsk = null;
        // Set only when the server refused a retry because the range is ambiguous.
        this.modeAsk = null;
        // Off by default: an archived chain is kept, not shown. The toggle is the only
        // way back to it, which is what makes archiving useful instead of confusing.
        this.showArchived = false;
        this.capabilities = [];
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

    /**
     * Polling follows the work. While a chain is queued or generating the panel asks
     * every two seconds, because that is the only time the numbers move; with nothing
     * running it drops to one look every fifteen seconds instead of waking the server
     * a thousand times an hour for an idle list.
     */
    hasActive() {
        return this.chains.some((record) =>
            record.state === "queued" || record.state === "running" || record.state === "paused"
            || record.cancelRequested);
    }

    /**
     * How long one read may take before it counts as missed.
     *
     * A segment being encoded holds the loop these routes answer on, and the browser's
     * six connections per origin queue the poll behind previews, so the ceiling has to
     * cover a wait, not just a reply. Nothing read yet counts as busy: the first answer
     * is the one the whole panel depends on.
     */
    readTimeoutMs() {
        return this.hasActive() || !this.lastOkAt ? TIMEOUT_BUSY_MS : TIMEOUT_IDLE_MS;
    }

    start() {
        this.stop();
        this.load();
        this.tick();
    }

    tick() {
        this.stop();
        // Until one read has landed there is nothing on screen to be stale, so the panel
        // retries at the busy cadence instead of leaving a blank box for fifteen seconds.
        const delay = this.hasActive() || !this.lastOkAt ? POLL_MS : IDLE_POLL_MS;
        this.timer = setTimeout(async () => {
            if (document.visibilityState === "visible" && !this.busy) await this.load();
            this.tick();
        }, delay);
    }

    stop() {
        if (this.timer) clearTimeout(this.timer);
        this.timer = null;
    }

    async request(path, options = {}) {
        const timeoutMs = Number.isFinite(options.timeoutMs) ? options.timeoutMs : TIMEOUT_IDLE_MS;
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), timeoutMs);
        try {
            const passed = Object.assign({}, options);
            delete passed.timeoutMs;
            const headers = Object.assign({}, passed.headers);
            const response = await api.fetchApi(path, Object.assign({ cache: "no-store", signal: controller.signal }, passed, { headers }));
            const body = await response.json().catch(() => ({}));
            if (!response.ok) {
                const error = new Error(body.message || body.error || `HTTP ${response.status}`);
                error.status = response.status;
                error.body = body;
                throw error;
            }
            return body;
        } catch (error) {
            // The sentence about the timeout quotes this, so carry it along: the same
            // panel uses two ceilings and "6 秒" would be a lie in half the cases.
            if (error && error.name === "AbortError") error.timeoutMs = timeoutMs;
            throw error;
        } finally {
            clearTimeout(timer);
        }
    }

    async load() {
        if (this.busy) return;
        this.busy = true;
        const timeoutMs = this.readTimeoutMs();
        const [info, list] = await Promise.allSettled([
            this.request("/h3relay/info", { timeoutMs }),
            this.request(`/h3relay/chains${this.showArchived ? "?archived=all" : ""}`, { timeoutMs }),
        ]);
        // Each answer is kept on its own account. Under Promise.all a slow /info threw
        // away a list that had already arrived, and the panel drew that as the chains
        // disappearing — the same look as a delete.
        if (info.status === "fulfilled") {
            this.info = info.value;
            this.capabilities = Array.isArray(info.value.capabilities) ? info.value.capabilities : [];
        }
        if (list.status === "fulfilled") {
            this.chains = list.value.chains || [];
            // The stamp belongs to the list, which is what the stale hint describes.
            this.lastOkAt = Date.now();
            this.pruneDetails();
        }
        const missed = [info, list].find((item) => item.status === "rejected");
        if (missed) {
            // The last good answer stays on screen: blanking the panel over a missed
            // poll would look exactly like every chain having disappeared.
            this.streak += 1;
            this.failure = describeReadError(missed.reason);
        } else {
            this.failure = "";
            this.streak = 0;
        }
        this.busy = false;
        this.paint();
    }

    /** A cached detail belongs to one version of the record; a newer one is fetched again. */
    pruneDetails() {
        for (const [chainId, cached] of [...this.details]) {
            const record = this.chains.find((item) => item.chainId === chainId);
            if (!record) {
                this.details.delete(chainId);
                continue;
            }
            if (cached.updatedAt && record.updatedAt && cached.updatedAt !== record.updatedAt) {
                this.details.delete(chainId);
            }
        }
    }

    /**
     * The list route carries no segment rows — fifty chains of them would be megabytes
     * for a progress bar. They are read when a card is opened, and only then.
     */
    async loadDetail(chainId) {
        const cached = this.details.get(chainId);
        if (cached?.segments || cached?.loading) return;
        this.details.set(chainId, { loading: true });
        this.paint();
        try {
            const body = await this.request(`/h3relay/chain/${encodeURIComponent(chainId)}`);
            this.details.set(chainId, { segments: body.segments || [], updatedAt: body.updatedAt });
        } catch (error) {
            this.details.set(chainId, { error: describeReadError(error) });
        }
        this.paint();
    }

    async control(chainId, action, cancelCurrent) {
        const body = action === "stop" ? JSON.stringify({ cancelCurrent: !!cancelCurrent }) : "{}";
        this.actionError.delete(chainId);
        try {
            await this.request(`/h3relay/chain/${encodeURIComponent(chainId)}/${action}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body,
            });
        } catch (error) {
            // An operation failure is not a connection failure: the panel is talking to
            // the server perfectly well, it is this one chain that refused. Showing it
            // beside the chain keeps the connection dot honest.
            this.actionError.set(chainId, error.message || "操作失败");
        } finally {
            this.pendingStop.delete(chainId);
            await this.load();
        }
    }

    async remove(chainId, outputs) {
        this.actionError.delete(chainId);
        try {
            await this.request(`/h3relay/chain/${encodeURIComponent(chainId)}?outputs=${outputs ? 1 : 0}`, {
                method: "DELETE",
            });
            this.folded.delete(chainId);
            this.details.delete(chainId);
        } catch (error) {
            this.actionError.set(chainId, error.message || "删除失败");
        } finally {
            this.pendingDelete.delete(chainId);
            await this.load();
        }
    }

    /**
     * What the sweep would take right now.
     *
     * The same filter the server applies: only chains that already ended on their own,
     * never one waiting on a person and never one whose record could not be written.
     */
    cleanCandidates() {
        return this.chains
            .filter((record) => !record.archived)
            .filter((record) => record.state === "done" || record.state === "failed"
                || record.state === "stopped")
            .filter((record) => !record.needsReview && !record.storageFailed
                && !record.cancelRequested && record.state !== "unknown")
            .map((record) => record.chainId);
    }

    /**
     * 清理的第一下只摆出问题，不删任何东西。
     *
     * 这个按钮就在「刷新」旁边，误点一次就把二十条记录全清了，手机那边每一条都
     * 变成「服务器上已经没有这条链」。所以先说要删几条、删的是什么、什么会留下，
     * 五秒没人点就自己收回去。
     */
    askClean() {
        const ids = this.cleanCandidates();
        if (!ids.length) {
            this.cleanAsk = null;
            this.failure = "";
            this.notice = "没有可清理的记录";
            this.paint();
            return;
        }
        const at = Date.now();
        this.cleanAsk = { ids, at };
        this.paint();
        setTimeout(() => {
            if (this.cleanAsk && this.cleanAsk.at === at) {
                this.cleanAsk = null;
                this.paint();
            }
        }, 8000);
    }

    /**
     * Clears what is already over in one request. The server refuses every protected
     * record by itself, so a chain waiting on a person cannot be swept away by a button
     * whose filter drifted out of date.
     */
    async cleanFinished() {
        const candidates = this.cleanAsk ? this.cleanAsk.ids : this.cleanCandidates();
        this.cleanAsk = null;
        if (!candidates.length) {
            this.failure = "";
            this.notice = "没有可清理的记录";
            this.paint();
            return;
        }
        this.notice = `正在清理 ${candidates.length} 条…`;
        this.paint();
        try {
            const result = await this.request("/h3relay/chains/cleanup", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ chainIds: candidates, outputs: false }),
            });
            for (const chainId of result.removed || []) {
                this.folded.delete(chainId);
                this.details.delete(chainId);
            }
            const refused = result.refused || [];
            this.notice = refused.length
                ? `已清理 ${(result.removed || []).length} 条，${refused.length} 条需人工确认，已保留`
                : `已清理 ${(result.removed || []).length} 条记录，视频都还在`;
        } catch (error) {
            this.notice = `清理失败：${error.message || "操作失败"}`;
        }
        await this.load();
        setTimeout(() => {
            this.notice = "";
            this.paint();
        }, 4000);
    }

    /** One segment tool: retry, verify, or a tail change. Errors stay beside the chain. */
    async segment(record, index, action, body) {
        this.actionError.delete(record.chainId);
        const path = `/h3relay/chain/${encodeURIComponent(record.chainId)}/segment/${index}/${action}`;
        try {
            return await this.request(path, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body || {}),
            });
        } catch (error) {
            this.actionError.set(record.chainId, error.message || "操作失败");
            return { failed: true, status: error.status, body: error.body || {} };
        } finally {
            this.details.delete(record.chainId);
            await this.load();
        }
    }

    /**
     * Re-running one segment can mean two very different amounts of GPU time, and the
     * server refuses to pick. The panel asks the same question the server does — after
     * the refusal, so the answer covers the segments that are actually finished.
     */
    async retry(record, index) {
        this.modeAsk = null;
        const result = await this.segment(record, index, "retry");
        if (result && result.failed && result.body && result.body.error === "mode_required") {
            this.actionError.delete(record.chainId);
            this.modeAsk = { chainId: record.chainId, index, following: result.body.following || [] };
            this.paint();
        }
    }

    async retryRange(record, index, mode) {
        this.modeAsk = null;
        await this.segment(record, index, "retry", { mode });
    }

    /** A second project from this one: a draft, so nothing of the original moves. */
    async copyProject(record) {
        this.actionError.delete(record.chainId);
        try {
            const result = await this.request("/h3relay/project/copy", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ chainId: record.chainId }),
            });
            this.notice = `已复制为草稿 ${result.chainId}`;
            setTimeout(() => {
                this.notice = "";
                this.paint();
            }, 4000);
        } catch (error) {
            this.actionError.set(record.chainId, error.message || "复制失败");
        } finally {
            await this.load();
        }
    }

    async archive(record, flag) {
        this.actionError.delete(record.chainId);
        try {
            await this.request(`/h3relay/chain/${encodeURIComponent(record.chainId)}/archive`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ archived: flag }),
            });
        } catch (error) {
            this.actionError.set(record.chainId, error.message || "归档失败");
        } finally {
            this.folded.delete(record.chainId);
            await this.load();
        }
    }

    paint() {
        if (!this.root) return;
        this.root.replaceChildren();
        this.root.append(this.buildBar());
        const ask = this.cleanAsk;
        if (ask) {
            const box = el("div", "h3r-ask");
            box.append(el("div", "h3r-ask-title", `清理 ${ask.ids.length} 条已结束的记录？`));
            box.append(el("div", "h3r-hint",
                "只删服务器上的任务记录，视频文件留在输出目录里，不受影响。"));
            box.append(el("div", "h3r-hint",
                "正在生成、排队、等人工确认、写入失败的记录不在这次清理里，会全部保留。"));
            box.append(el("div", "h3r-hint",
                "清掉之后，手机上那几条任务会变成「服务器上已经没有这条链」，只剩复制和重新提交。"));
            const row = el("div", "h3r-actions");
            const go = el("button", "h3r-btn danger", `清理 ${ask.ids.length} 条`);
            go.onclick = () => this.cleanFinished();
            row.append(go);
            const back = el("button", "h3r-btn", "取消");
            back.onclick = () => {
                this.cleanAsk = null;
                this.paint();
            };
            row.append(back);
            box.append(row);
            this.root.append(box);
        }
        if (this.failure) {
            // Amber while it is still just one missed read, red once it keeps missing.
            const severe = this.streak >= STREAK_BAD;
            this.root.append(el("div", severe ? "h3r-err" : "h3r-warn", this.failure));
            const stale = stamp(this.lastOkAt);
            if (stale && this.chains.length) {
                // Whatever is below is the last list that arrived, not the live one —
                // say so, or a frozen "生成中" reads as a chain that got stuck.
                this.root.append(el("div", "h3r-hint", `下面是 ${stale} 读到的列表，连拍仍在服务器上继续`));
            }
        }
        if (this.notice) {
            this.root.append(el("div", "h3r-hint", this.notice));
        }
        const broken = this.info?.unreadable || [];
        if (broken.length) {
            // A record that cannot be read is kept, and said out loud: a history that
            // quietly shrank would be worse than one that explains itself.
            const line = el("div", "h3r-err",
                `${broken.length} 条记录读不出来（文件已保留）：${broken.map((item) => item.chainId).join("、")}`);
            line.title = broken.map((item) => `${item.chainId}: ${item.problem}`).join("\n");
            this.root.append(line);
        }
        if (!this.chains.length && !this.failure) {
            const empty = el("div", "h3r-empty");
            empty.append(el("div", null, "暂无连拍任务"));
            empty.append(el("div", null, "手机上打开「连拍模式」提交后，这里会显示每一段的进度。"));
            this.root.append(empty);
        } else if (!this.chains.length) {
            // Never read successfully, so the panel does not yet know whether there is
            // anything to show. An empty box under a red line reads as "my history is
            // gone"; this says what is actually true — the list has not arrived yet.
            const waiting = el("div", "h3r-empty");
            waiting.append(el("div", null, "还没读到任务列表"));
            waiting.append(el("div", null, "服务器上的记录不会因为读不到而消失，正在重试。"));
            this.root.append(waiting);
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
        // Three states, because two were wrong: a single missed read used to turn this
        // red and say the connection was broken while a segment was still generating.
        const state = !this.failure
            ? (this.info ? "ok" : "")
            : (this.streak >= STREAK_BAD ? "bad" : "warn");
        bar.append(el("div", "h3r-dot " + state));
        const label = state === "ok" ? "已连接"
            : state === "bad" ? "连接异常"
                : state === "warn" ? "读取不稳" : "读取中";
        bar.append(el("span", "h3r-hint", label));
        bar.append(el("div", "h3r-grow"));
        if (this.info?.version) bar.append(el("span", "h3r-hint", `插件 ${this.info.version}`));
        const refresh = el("button", "h3r-btn", "刷新");
        refresh.onclick = () => this.load();
        refresh.disabled = this.busy;
        bar.append(refresh);
        const clean = el("button", `h3r-btn${this.cleanAsk ? " danger" : ""}`, "清理");
        clean.title = "删除已完成、失败、已停止的记录；会先确认一次，视频不受影响";
        clean.onclick = () => this.askClean();
        clean.disabled = this.busy;
        bar.append(clean);
        const archived = el("button", `h3r-btn${this.showArchived ? " on" : ""}`,
            this.showArchived ? "含归档" : "隐藏归档");
        archived.title = this.showArchived ? "点一下只看现行的记录" : "点一下把已归档的记录也列出来";
        archived.onclick = () => {
            this.showArchived = !this.showArchived;
            this.load();
        };
        bar.append(archived);
        return bar;
    }

    buildCard(record) {
        const state = record.state || "unknown";
        const card = el("div", `h3r-card ${state}`);

        const top = el("div", "h3r-top");
        top.append(el("span", "h3r-name", shortName(record)));
        const tpl = TEMPLATE_TEXT[record.templateId];
        if (tpl) top.append(el("span", "h3r-tpl", tpl));

        // Four different things the phone can be told, and they are not the same:
        // a pause or a stop asked for mid-segment, an interruption the queue has not
        // confirmed yet, and a segment nobody can account for.
        let pillText = STATE_TEXT[state] || state;
        let pillState = state;
        if (record.needsReview) {
            pillText = "需人工确认";
            pillState = "failed";
        } else if (record.cancelRequested) {
            pillText = "正在停止";
            pillState = "stopped";
        } else if (state === "running" && record.pauseRequested) {
            pillText = "即将暂停";
            pillState = "paused";
        } else if (state === "running" && record.stopRequested) {
            pillText = "本段结束后停止";
            pillState = "stopped";
        }
        const pill = el("span", `h3r-pill ${pillState}`, pillText);
        top.append(pill);
        card.append(top);

        const total = record.of || 1;
        const done = record.done || 0;
        const track = el("div", "h3r-track");
        const fill = el("div", "h3r-fill");
        fill.style.width = `${Math.min(100, Math.round((done / total) * 100))}%`;
        track.append(fill);
        card.append(track);

        const dots = el("div", "h3r-dots");
        const cached = this.details.get(record.chainId);
        const rows = cached?.segments || null;
        for (let index = 1; index <= total; index += 1) {
            const seg = rows ? rows.find((item) => item.index === index) : null;
            const segState = seg?.state || (index <= done ? "done" : "pending");
            const dot = el("div", `h3r-seg ${segState}`);
            dot.title = `第 ${index} 段 · ${SEG_TEXT[segState] || segState}`;
            dots.append(dot);
        }
        card.append(dots);

        const line = el("div", "h3r-line");
        line.append(el("span", null, `${record.segment || 1}/${total} 段`));
        const now = Date.now();
        const began = record.startedAt || now;
        // 排队中的链还没开始跑，秒数从提交那刻起涨，摆出来只会让人以为已经在算；
        // 这一段留白，等真正开跑再显示。
        if (state === "running" || state === "paused") {
            line.append(el("span", null, "·"));
            line.append(el("span", "h3r-strong", `已用 ${clock(now - began)}`));
        } else if (state !== "queued" && record.startedAt && record.updatedAt) {
            // 排队链的起始时间取的是创建时刻，落进这支会显示成「共 …」，同样不该有。
            line.append(el("span", null, "·"));
            line.append(el("span", null, `共 ${clock(record.updatedAt - record.startedAt)}`));
        }
        if (state === "running") {
            const seg = rows ? rows.find((item) => item.index === (record.segment || 1)) : null;
            if (seg?.startedAt) {
                line.append(el("span", null, "·"));
                line.append(el("span", null, `本段 ${clock(now - seg.startedAt)}`));
            }
            const durations = finishedDurations(rows);
            const left = total - done;
            if (durations.length && left > 0) {
                const avg = durations.reduce((a, b) => a + b, 0) / durations.length;
                line.append(el("span", null, "·"));
                line.append(el("span", null, `预计还剩 ${clock(avg * left)}`));
            }
        }
        card.append(line);

        if (record.error) {
            // What the user can act on first; the raw reason stays in the tooltip.
            const text = record.storageFailed ? "状态保存失败，任务已进入保护状态" : record.error;
            const why = el("div", "h3r-err", text);
            why.title = record.error;
            card.append(why);
        }
        const refused = this.actionError.get(record.chainId);
        if (refused) card.append(el("div", "h3r-err", refused));

        const actions = el("div", "h3r-actions");
        const active = state === "queued" || state === "running" || state === "paused";
        if (record.pauseRequested && state === "running") {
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
            // Two stops, because they are two different promises. The soft one keeps the
            // segment already generating and drops the rest; the hard one throws it away.
            const armed = this.pendingStop.get(record.chainId);
            if (!armed) {
                const soft = el("button", "h3r-btn danger", "停止");
                soft.title = "本段生成完就停，已经画出来的都留着";
                soft.onclick = () => this.control(record.chainId, "stop", false);
                actions.append(soft);
                const hard = el("button", "h3r-btn danger", "立即停止");
                hard.title = "现在中断，本段已经生成的部分会丢弃";
                hard.onclick = () => {
                    this.pendingStop.set(record.chainId, Date.now());
                    this.paint();
                };
                actions.append(hard);
            } else {
                const confirm = el("button", "h3r-btn danger", "确认中断");
                confirm.onclick = () => this.control(record.chainId, "stop", true);
                actions.append(confirm);
                const back = el("button", "h3r-btn", "取消");
                back.onclick = () => {
                    this.pendingStop.delete(record.chainId);
                    this.paint();
                };
                actions.append(back);
                setTimeout(() => {
                    if (this.pendingStop.get(record.chainId)) {
                        this.pendingStop.delete(record.chainId);
                        this.paint();
                    }
                }, 5000);
            }
        }

        if (!active) {
            // A chain that stopped short can be picked up from the segment that failed,
            // and a chain that finished can be put away. Both are the same record; only
            // the files already produced decide whether re-running is worth offering.
            if (record.needsReview || record.storageFailed) {
                const stuck = el("span", "h3r-tag warn", "需人工确认");
                stuck.title = "结果无法确定或状态没有写进磁盘，先到明细里核对再重跑";
                actions.append(stuck);
            } else if (state === "failed" || state === "stopped") {
                const from = record.failedAt || record.segment || 1;
                const again = el("button", "h3r-btn", "重跑本段");
                again.title = `从第 ${from} 段重新生成；已经生成的视频和尾帧都保留`;
                again.onclick = () => this.retry(record, from);
                actions.append(again);
            }
            const copy = el("button", "h3r-btn", "复制");
            copy.title = "按这个项目另建一份草稿；原件不动";
            copy.onclick = () => this.copyProject(record);
            actions.append(copy);
            const put = el("button", "h3r-btn", record.archived ? "取消归档" : "归档");
            put.title = "归档只隐藏记录，不删任何文件";
            put.onclick = () => this.archive(record, !record.archived);
            actions.append(put);
            this.buildDelete(record, actions);
        }

        const folded = this.folded.has(record.chainId);
        const fold = el("button", "h3r-btn", folded ? "明细 ▸" : "明细 ▾");
        fold.onclick = () => {
            if (this.folded.has(record.chainId)) {
                this.folded.delete(record.chainId);
                this.paint();
                return;
            }
            this.folded.add(record.chainId);
            this.paint();
            this.loadDetail(record.chainId);
        };
        actions.append(fold);
        card.append(actions);

        const ask = this.modeAsk;
        if (ask && ask.chainId === record.chainId) {
            const row = el("div", "h3r-actions");
            row.append(el("span", "h3r-hint",
                `第 ${ask.index} 段之后已有 ${ask.following.length} 段完成，重跑范围：`));
            const only = el("button", "h3r-btn", "只重跑这一段");
            only.onclick = () => this.retryRange(record, ask.index, "target_only");
            row.append(only);
            const rest = el("button", "h3r-btn", "连同后面一起重跑");
            rest.onclick = () => this.retryRange(record, ask.index, "target_and_following");
            row.append(rest);
            const cancel = el("button", "h3r-btn", "取消");
            cancel.onclick = () => {
                this.modeAsk = null;
                this.paint();
            };
            row.append(cancel);
            card.append(row);
        }

        if (folded) card.append(this.buildDetail(record, cached));
        return card;
    }

    /** Deleting is two steps: the record alone, or the record and its own videos. */
    buildDelete(record, actions) {
        const armed = this.pendingDelete.get(record.chainId);
        if (!armed) {
            const remove = el("button", "h3r-btn", "删除");
            remove.title = "删除这条记录；视频文件保留";
            remove.onclick = () => {
                this.pendingDelete.set(record.chainId, Date.now());
                this.paint();
                setTimeout(() => {
                    if (this.pendingDelete.get(record.chainId)) {
                        this.pendingDelete.delete(record.chainId);
                        this.paint();
                    }
                }, 5000);
            };
            actions.append(remove);
            return;
        }
        const recordOnly = el("button", "h3r-btn danger", "删记录");
        recordOnly.onclick = () => this.remove(record.chainId, false);
        actions.append(recordOnly);
        const withFiles = el("button", "h3r-btn danger", "连视频一起删");
        withFiles.title = "同时删除这条链自己的视频，其它文件不动";
        withFiles.onclick = () => this.remove(record.chainId, true);
        actions.append(withFiles);
        const back = el("button", "h3r-btn", "取消");
        back.onclick = () => {
            this.pendingDelete.delete(record.chainId);
            this.paint();
        };
        actions.append(back);
    }

    buildDetail(record, cached) {
        const box = el("div", "h3r-detail");
        if (!cached || cached.loading) {
            box.append(el("div", "h3r-hint", "读取分段…"));
            return box;
        }
        if (cached.error) {
            box.append(el("div", "h3r-err", cached.error));
            return box;
        }
        const rows = cached.segments || [];
        if (!rows.length) {
            box.append(el("div", "h3r-hint", "这条记录没有分段"));
            return box;
        }
        const idle = record.state !== "running" && record.state !== "queued";
        for (const seg of rows) {
            const row = el("div", "h3r-row");
            row.append(el("span", "h3r-idx", String(seg.index).padStart(2, "0")));
            row.append(el("span", "h3r-st", SEG_TEXT[seg.state] || seg.state || "等待"));
            const length = seg.startedAt && seg.finishedAt ? ` ${clock(seg.finishedAt - seg.startedAt)}` : "";
            const file = seg.video ? seg.video.split("/").pop() : (seg.note || "");
            const cell = el("span", "h3r-file", `${file}${length}`);
            if (seg.video) cell.title = seg.video;
            else if (seg.note) cell.title = seg.note;
            row.append(cell);

            // What is known about the file, in one short word. Anything other than a
            // positive "valid" is shown as unknown, never as fine.
            const status = (seg.integrity || {}).status;
            if (status) {
                const tag = el("span", `h3r-tag ${status === "valid" ? "good" : status === "invalid" ? "bad" : "warn"}`,
                    status === "valid" ? "已校验" : status === "invalid" ? "文件异常" : "未确认");
                tag.title = (seg.integrity || {}).reason || "";
                row.append(tag);
            }
            if (seg.stale) {
                const stale = el("span", "h3r-tag warn", "尾帧已变");
                stale.title = "这一段完成后尾帧被换过，它的接续关系需要重新核对";
                row.append(stale);
            }
            const tails = (seg.tailVersions || []).length;
            if (tails > 1) {
                const count = el("span", "h3r-tag", `尾帧 ${tails}`);
                count.title = "这一段的尾帧保留了几个版本，换过的那几个都还在";
                row.append(count);
            }

            if (idle && seg.state === "done") {
                const verify = el("button", "h3r-mini", "校验");
                verify.title = "检查这一段和它的尾帧文件是否还在、能不能读";
                verify.onclick = () => this.segment(record, seg.index, "verify", { kind: "video" });
                row.append(verify);
                if (this.capabilities.includes("manualTail")) {
                    const swap = el("button", "h3r-mini", "换尾帧");
                    swap.title = "用输入目录里的一张图作为这一段的最后一帧";
                    swap.onclick = async () => {
                        const name = window.prompt("输入目录里的图片名（例如 my_frame.png）", "");
                        if (!name) return;
                        await this.segment(record, seg.index, "tail", { image: name.trim() });
                    };
                    row.append(swap);
                }
                if (seg.index < (record.of || 1)) {
                    const cut = el("button", "h3r-mini", "重剪");
                    cut.title = "从这一段的视频重新截一次尾帧，旧的版本保留";
                    cut.onclick = () => this.segment(record, seg.index, "tail/reextract");
                    row.append(cut);
                }
            }
            if (idle && (seg.state === "failed" || seg.state === "stopped" || seg.state === "unknown")) {
                const again = el("button", "h3r-mini", "重跑");
                again.title = `从第 ${seg.index} 段重新生成`;
                again.onclick = () => this.retry(record, seg.index);
                row.append(again);
            }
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
        const records = this.info?.recordsBytes;
        if (Number.isFinite(records)) {
            foot.append(el("span", null, "·"));
            const size = records >= 1024 * 1024
                ? `${(records / 1024 ** 2).toFixed(1)} MB`
                : `${Math.max(0, Math.round(records / 1024))} KB`;
            foot.append(el("span", null, `记录占用 ${size}`));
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
