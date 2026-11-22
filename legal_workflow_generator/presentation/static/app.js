
const app = {
    messages: [],        // { id, role, content, pipeline?, trace?, timestamp }
    activeTab: 'chat',
    isLoading: false,
};

const USER_ICON = `<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="8" r="3.2" stroke="currentColor" stroke-width="1.4"/>
  <path d="M6 19c0-3.3 2.7-6 6-6s6 2.7 6 6" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>
</svg>`;

const BOT_ICON = `<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M12 4l1.6 6.4L20 12l-6.4 1.6L12 20l-1.6-6.4L4 12l6.4-1.6L12 4z" fill="currentColor"/>
</svg>`;

// ═══════════════════════════════════════════════════════════════════════════════
// DOM References
// ═══════════════════════════════════════════════════════════════════════════════

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const dom = {
    chatView:       $('#chat-view'),
    labView:        $('#lab-view'),
    chatMessages:   $('#chat-messages'),
    welcomeScreen:  $('#welcome-screen'),
    chatInput:      $('#chat-input'),
    sendBtn:        $('#send-btn'),
    topkSlider:     $('#topk-slider'),
    topkValue:      $('#topk-value'),
    labUnit:        $('#lab-unit'),
    labTopk:        $('#lab-topk'),
    labTopkValue:   $('#lab-topk-value'),
    labQuery:       $('#lab-query'),
    labRunBtn:      $('#lab-run-btn'),
    labResults:     $('#lab-results'),
    labResultsTitle: $('#lab-results-title'),
    labResultsTime:  $('#lab-results-time'),
    labResultsBody:  $('#lab-results-body'),
};

// ═══════════════════════════════════════════════════════════════════════════════
// Initialization
// ═══════════════════════════════════════════════════════════════════════════════

function init() {
    // Tab switching
    $$('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    // Chat input
    dom.chatInput.addEventListener('input', onChatInputChange);
    dom.chatInput.addEventListener('keydown', onChatKeydown);
    dom.sendBtn.addEventListener('click', onSendClick);

    // Settings
    dom.topkSlider.addEventListener('input', () => {
        dom.topkValue.textContent = dom.topkSlider.value;
    });
    dom.labTopk.addEventListener('input', () => {
        dom.labTopkValue.textContent = dom.labTopk.value;
    });

    // Suggestion buttons
    $$('.suggestion-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            dom.chatInput.value = btn.dataset.query;
            onChatInputChange();
            sendChatMessage();
        });
    });

    // Test Lab
    dom.labRunBtn.addEventListener('click', runLabTest);
    dom.labQuery.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runLabTest();
    });
}

// ═══════════════════════════════════════════════════════════════════════════════
// Tab Switching
// ═══════════════════════════════════════════════════════════════════════════════

function switchTab(tab) {
    app.activeTab = tab;
    $$('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
    dom.chatView.classList.toggle('active', tab === 'chat');
    dom.labView.classList.toggle('active', tab === 'lab');
}

// ═══════════════════════════════════════════════════════════════════════════════
// Chat Input Handling
// ═══════════════════════════════════════════════════════════════════════════════

function onChatInputChange() {
    // Auto-resize
    dom.chatInput.style.height = 'auto';
    dom.chatInput.style.height = Math.min(dom.chatInput.scrollHeight, 120) + 'px';
    // Enable/disable send
    dom.sendBtn.disabled = !dom.chatInput.value.trim() || app.isLoading;
}

function onChatKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (dom.chatInput.value.trim() && !app.isLoading) {
            sendChatMessage();
        }
    }
}

function onSendClick() {
    if (dom.chatInput.value.trim() && !app.isLoading) {
        sendChatMessage();
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Chat Messaging
// ═══════════════════════════════════════════════════════════════════════════════

const STAGE_NEXT_LABELS = {
    classify_query:   'Retrieving statutory provisions & generating per-domain steps...',
    domain_pipeline:  'Verifying statutory citations...',
    verify_citations: 'Grading groundedness & answerability...',
    grade_parallel:   'Finalizing compliance workflow...',
    regenerate:       'Re-running domain workers to refine answer...',
    stitch_answer:    'Preparing final response...',
    abstain:          'Preparing response...',
};

function createLiveAssistantMessage() {
    const row = document.createElement('div');
    row.className = 'message assistant';

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.innerHTML = BOT_ICON;

    const body = document.createElement('div');
    body.className = 'msg-body';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble live-bubble';

    const statusBar = document.createElement('div');
    statusBar.className = 'live-status-bar';
    statusBar.innerHTML = `<span class="live-dot"></span><span class="live-status-text">Classifying query &amp; detecting legal domains...</span>`;
    bubble.appendChild(statusBar);

    const pipelineSlot = document.createElement('div');
    pipelineSlot.className = 'live-pipeline-slot';
    bubble.appendChild(pipelineSlot);

    body.appendChild(bubble);
    row.appendChild(avatar);
    row.appendChild(body);
    dom.chatMessages.appendChild(row);
    scrollToBottom();

    return {
        row,
        setStatus(text) {
            statusBar.querySelector('.live-status-text').textContent = text;
        },
        updatePipeline(pipeline, trace) {
            pipelineSlot.innerHTML = '';
            const inspector = renderPipelineInspector(pipeline, trace);
            const toggle = inspector.querySelector('.pipeline-toggle');
            const content = inspector.querySelector('.pipeline-content');
            if (toggle) toggle.remove();
            if (content) content.classList.add('open');

            const stages = Array.from(inspector.querySelectorAll('.stage'));
            const nonTrace = stages.filter(s => s.querySelector('.stage-name')?.textContent !== 'Full Trace');
            const latest = nonTrace[nonTrace.length - 1] || stages[stages.length - 1];
            if (latest) {
                latest.classList.add('open');
                const stageBody = latest.querySelector('.stage-body');
                if (stageBody) stageBody.classList.add('open');
            }
            pipelineSlot.appendChild(inspector);
            scrollToBottom();
        },
    };
}

async function sendChatMessage() {
    const query = dom.chatInput.value.trim();
    if (!query) return;

    // Hide welcome screen
    if (dom.welcomeScreen) {
        dom.welcomeScreen.style.display = 'none';
    }

    // Add user message
    const userMsg = {
        id: genId(),
        role: 'user',
        content: query,
        timestamp: new Date(),
    };
    app.messages.push(userMsg);
    renderMessage(userMsg);

    // Clear input
    dom.chatInput.value = '';
    dom.chatInput.style.height = 'auto';
    dom.sendBtn.disabled = true;

    // Show live streaming card
    app.isLoading = true;
    const live = createLiveAssistantMessage();

    try {
        const res = await fetch('/api/chat/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query,
                top_k: parseInt(dom.topkSlider.value),
            }),
        });

        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let finalData = null;

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            const frames = buffer.split('\n\n');
            buffer = frames.pop();

            for (const frame of frames) {
                if (!frame.trim()) continue;
                let eventType = 'message';
                let dataStr = '';
                for (const line of frame.split('\n')) {
                    if (line.startsWith('event:')) eventType = line.slice(6).trim();
                    else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
                }
                if (!dataStr) continue;
                const payload = JSON.parse(dataStr);

                if (eventType === 'stage') {
                    live.setStatus(STAGE_NEXT_LABELS[payload.node] || `Completed ${payload.node}...`);
                    live.updatePipeline(payload.pipeline, payload.trace);
                } else if (eventType === 'done') {
                    finalData = payload;
                } else if (eventType === 'error') {
                    throw new Error(payload.detail || 'Pipeline error');
                }
            }
        }

        if (!finalData) {
            throw new Error('Stream ended without a final response.');
        }

        live.row.remove();

        const assistantMsg = {
            id: genId(),
            role: 'assistant',
            content: finalData.answer,
            pipeline: finalData.pipeline,
            trace: finalData.trace,
            abstained: finalData.abstained,
            timestamp: new Date(),
        };
        app.messages.push(assistantMsg);
        renderMessage(assistantMsg);

    } catch (err) {
        live.row.remove();
        renderErrorMessage(err.message);
    } finally {
        app.isLoading = false;
        dom.sendBtn.disabled = !dom.chatInput.value.trim();
        scrollToBottom();
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Message Rendering
// ═══════════════════════════════════════════════════════════════════════════════

function renderMessage(msg) {
    const el = document.createElement('div');
    el.className = `message ${msg.role}`;
    el.dataset.msgId = msg.id;

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.innerHTML = msg.role === 'user' ? USER_ICON : BOT_ICON;

    const body = document.createElement('div');
    body.className = 'msg-body';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';

    if (msg.role === 'user') {
        bubble.textContent = msg.content;
    } else {
        bubble.appendChild(renderAnswer(msg));
        if (msg.abstained) bubble.classList.add('abstained');
    }

    body.appendChild(bubble);

    // Meta row: author · time (+ copy for assistant answers)
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.innerHTML = `<span class="msg-author">${msg.role === 'user' ? 'You' : 'Assistant'}</span>` +
        `<span class="msg-time">${escapeHtml(formatTime(msg.timestamp))}</span>`;
    if (msg.role === 'assistant') {
        const copyBtn = document.createElement('button');
        copyBtn.className = 'msg-action';
        copyBtn.type = 'button';
        copyBtn.title = 'Copy answer';
        copyBtn.innerHTML = `${ICONS.copy}<span>Copy</span>`;
        copyBtn.addEventListener('click', () => copyText(msg.content, copyBtn));
        meta.appendChild(copyBtn);
    }
    body.appendChild(meta);

    // Pipeline inspector for assistant messages
    if (msg.role === 'assistant' && msg.pipeline) {
        body.appendChild(renderPipelineInspector(msg.pipeline, msg.trace));
    }

    el.appendChild(avatar);
    el.appendChild(body);
    dom.chatMessages.appendChild(el);
    scrollToBottom();
}

function renderErrorMessage(errorText) {
    const el = document.createElement('div');
    el.className = 'message assistant';

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.textContent = '⚠️';

    const body = document.createElement('div');
    body.className = 'msg-body';

    const errorEl = document.createElement('div');
    errorEl.className = 'msg-error';
    errorEl.textContent = `Error: ${errorText}`;
    body.appendChild(errorEl);

    el.appendChild(avatar);
    el.appendChild(body);
    dom.chatMessages.appendChild(el);
}

function showTypingIndicator() {
    const el = document.createElement('div');
    el.className = 'message assistant';
    el.id = 'typing-msg';

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.innerHTML = BOT_ICON;

    const body = document.createElement('div');
    body.className = 'msg-body';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';

    const typing = document.createElement('div');
    typing.className = 'typing-indicator';
    typing.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';

    bubble.appendChild(typing);
    body.appendChild(bubble);
    el.appendChild(avatar);
    el.appendChild(body);
    dom.chatMessages.appendChild(el);
    return el;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Answer Formatting
// ═══════════════════════════════════════════════════════════════════════════════

// The backend (`_stitch_sections` / `stitch_answer` / `abstain` in agent/nodes.py) returns a plain-text
// document. We parse it into sections and render each one with real structure; anything we don't
// recognise falls back to a generic markdown-ish renderer so no text is ever lost.

const BAR_RE = /^[━═─\-=]{4,}$/;
const SECTION_HEADERS = {
    'LEGAL COMPLIANCE WORKFLOW': 'title',
    'SUMMARY': 'summary',
    'ACTION CHECKLIST': 'checklist',
    'SOURCES': 'sources',
    '⚠ KNOWLEDGE GAPS IDENTIFIED': 'gaps',
};
const STEP_RE = /^Step\s+(\d+):\s*(.*)\s+—\s+\[([^\]]+)\](.*)$/;
const DISCLAIMER_RE = /^(⚠\s*)?(This is informational guidance|Consult a qualified legal professional)/;

function parseWorkflowAnswer(text) {
    const doc = {
        query: '', asOf: '', summary: [], groups: [], sources: [],
        warnings: [], gapsIntro: [], gaps: [], disclaimer: [], extra: [],
    };
    let section = 'preamble';
    let group = null;
    let sawStructure = false;

    for (const raw of text.split('\n')) {
        const line = raw.trim();
        if (!line) continue;
        if (BAR_RE.test(line)) continue;

        if (SECTION_HEADERS[line]) {
            section = SECTION_HEADERS[line];
            if (section === 'summary' || section === 'checklist') sawStructure = true;
            continue;
        }
        if (DISCLAIMER_RE.test(line)) { doc.disclaimer.push(line.replace(/^⚠\s*/, '')); continue; }
        if (line.startsWith('⚠')) { doc.warnings.push(line.replace(/^⚠\s*/, '')); continue; }

        switch (section) {
            case 'title':
            case 'preamble': {
                const m = line.match(/^(Query|Valid as of):\s*(.*)$/);
                if (m && m[1] === 'Query') doc.query = m[2];
                else if (m) doc.asOf = m[2];
                else doc.extra.push(line);
                break;
            }
            case 'summary': {
                const body = line.replace(/^[-*]\s+/, '');
                const idx = body.indexOf(': ');
                doc.summary.push(idx > 0 && idx < 80
                    ? { label: body.slice(0, idx), text: body.slice(idx + 2) }
                    : { label: '', text: body });
                break;
            }
            case 'checklist': {
                const head = line.match(/^\*\*(.+)\*\*$/);
                if (head) { group = { label: head[1], steps: [], notes: [] }; doc.groups.push(group); break; }
                if (!group) { group = { label: '', steps: [], notes: [] }; doc.groups.push(group); }
                const m = line.match(STEP_RE);
                if (m) group.steps.push(parseStep(m));
                else group.notes.push(line);
                break;
            }
            case 'sources': {
                const m = line.match(/^[-*]?\s*\[([^\]]+)\]\s*\|?\s*(.*)$/);
                if (m) doc.sources.push({ id: m[1], title: m[2] });
                else doc.extra.push(line);
                break;
            }
            case 'gaps': {
                if (/^[-*]\s+/.test(line)) {
                    const body = line.replace(/^[-*]\s+/, '');
                    const idx = body.indexOf(': ');
                    doc.gaps.push(idx > 0 ? { label: body.slice(0, idx), text: body.slice(idx + 2) } : { label: '', text: body });
                } else {
                    doc.gapsIntro.push(line);
                }
                break;
            }
        }
    }
    return sawStructure ? doc : null;
}

function parseStep(m) {
    let rest = m[4] || '';
    let appliesTo = '';
    const notes = [];
    rest = rest.replace(/\(applies to:\s*([^)]+)\)/, (_, a) => { appliesTo = a.trim(); return ''; });
    rest = rest.replace(/\[NOTE:\s*(.*?)\]/g, (_, n) => { notes.push(n.trim()); return ''; });
    if (rest.trim()) notes.push(rest.trim());
    return { n: m[1], action: m[2].trim(), provision: m[3].trim(), appliesTo, notes };
}

/** Escape, then apply a small safe subset of inline markdown (bold, italic, code). */
function inlineFormat(text) {
    let html = escapeHtml(text || '');
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])/g, '<em>$1</em>');
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
    return html;
}

function el(tag, className, html) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (html !== undefined) node.innerHTML = html;
    return node;
}

const ICONS = {
    summary: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 5h12M4 10h12M4 15h7"/></svg>',
    checklist: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6l2 2 3-3M4 13l2 2 3-3M12 7h4M12 14h4"/></svg>',
    sources: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3h7l3 3v11H5zM12 3v3h3M8 10h4M8 13h4"/></svg>',
    warning: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3l8 14H2L10 3zM10 8v4M10 14.5v.01"/></svg>',
    info: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7.5"/><path d="M10 9v5M10 6.5v.01"/></svg>',
    copy: '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2"/><path d="M13 7V5a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2"/></svg>',
    check: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 10.5l3.2 3L15 7"/></svg>',
};

function sectionHeader(icon, title, right) {
    const h = el('div', 'ans-section-head');
    h.innerHTML = `<span class="ans-section-icon">${ICONS[icon]}</span><h3>${escapeHtml(title)}</h3>`;
    if (right) h.appendChild(right);
    return h;
}

function callout(kind, title, lines) {
    const c = el('div', `ans-callout ${kind}`);
    c.innerHTML = `<span class="ans-callout-icon">${ICONS[kind === 'warning' ? 'warning' : 'info']}</span>`;
    const body = el('div', 'ans-callout-body');
    if (title) body.appendChild(el('div', 'ans-callout-title', escapeHtml(title)));
    lines.forEach(l => body.appendChild(el('p', '', inlineFormat(l))));
    c.appendChild(body);
    return c;
}

/** Render an assistant answer into a DOM node (structured when possible, generic otherwise). */
function renderAnswer(msg) {
    const text = msg.content || '';
    const doc = parseWorkflowAnswer(text);
    if (doc) return renderWorkflow(doc, msg);
    if (msg.abstained) return renderAbstain(text);
    const wrap = el('div', 'ans-generic');
    wrap.innerHTML = formatGeneric(text);
    return wrap;
}

function renderWorkflow(doc, msg) {
    const root = el('div', 'ans-workflow');
    const uid = msg.id;

    // ── Header ──
    const head = el('div', 'ans-header');
    head.appendChild(el('div', 'ans-eyebrow', 'Compliance workflow'));
    if (doc.query) head.appendChild(el('div', 'ans-query', escapeHtml(doc.query)));
    const meta = el('div', 'ans-meta');
    const stepCount = doc.groups.reduce((a, g) => a + g.steps.length, 0);
    const domains = doc.groups.filter(g => g.label).length;
    if (doc.asOf) meta.appendChild(el('span', 'ans-chip', `Valid as of <strong>${escapeHtml(doc.asOf)}</strong>`));
    if (domains) meta.appendChild(el('span', 'ans-chip', `${domains} domain${domains !== 1 ? 's' : ''}`));
    meta.appendChild(el('span', 'ans-chip', `${stepCount} step${stepCount !== 1 ? 's' : ''}`));
    if (doc.sources.length) meta.appendChild(el('span', 'ans-chip', `${doc.sources.length} source${doc.sources.length !== 1 ? 's' : ''}`));
    head.appendChild(meta);
    root.appendChild(head);

    doc.extra.forEach(l => root.appendChild(el('p', 'ans-extra', inlineFormat(l))));

    // ── Summary ──
    if (doc.summary.length) {
        const sec = el('section', 'ans-section');
        sec.appendChild(sectionHeader('summary', 'Summary'));
        // Group bullets by domain so each domain tag appears once.
        const byDomain = [];
        doc.summary.forEach(s => {
            const key = s.label.replace(/\s*\(.*\)$/, '');
            let g = byDomain.find(x => x.key === key);
            if (!g) byDomain.push(g = { key, items: [] });
            g.items.push(s);
        });
        const wrap = el('div', 'ans-summary');
        byDomain.forEach(g => {
            const row = el('div', 'ans-summary-group');
            if (g.key) row.appendChild(el('span', 'ans-domain-tag', escapeHtml(g.key)));
            const ul = el('ul');
            g.items.forEach(s => {
                const li = el('li');
                if (/not addressed/i.test(s.text) || /not addressed/i.test(s.label)) li.classList.add('muted');
                const qualifier = s.label.match(/\((.*)\)$/);
                li.innerHTML = (qualifier ? `<em class="ans-qualifier">${escapeHtml(qualifier[1])}:</em> ` : '') + inlineFormat(s.text);
                ul.appendChild(li);
            });
            row.appendChild(ul);
            wrap.appendChild(row);
        });
        sec.appendChild(wrap);
        root.appendChild(sec);
    }

    // ── Action checklist ──
    const sourceIds = new Set(doc.sources.map(s => s.id));
    const sourceTitles = Object.fromEntries(doc.sources.map(s => [s.id, s.title]));
    if (doc.groups.length) {
        const sec = el('section', 'ans-section');
        const progress = el('div', 'ans-progress');
        progress.innerHTML = `<span class="ans-progress-text"></span><span class="ans-progress-bar"><span></span></span>`;
        sec.appendChild(sectionHeader('checklist', 'Action checklist', stepCount ? progress : null));

        const updateProgress = () => {
            const boxes = sec.querySelectorAll('.ans-step input[type="checkbox"]');
            const done = Array.from(boxes).filter(b => b.checked).length;
            progress.querySelector('.ans-progress-text').textContent = `${done} of ${boxes.length} done`;
            progress.querySelector('.ans-progress-bar span').style.width = boxes.length ? `${(done / boxes.length) * 100}%` : '0';
            progress.classList.toggle('complete', boxes.length > 0 && done === boxes.length);
        };

        doc.groups.forEach(g => {
            const grp = el('div', 'ans-group');
            if (g.label) {
                const gh = el('div', 'ans-group-head');
                gh.innerHTML = `<span class="ans-group-name">${escapeHtml(g.label)}</span>` +
                    (g.steps.length ? `<span class="ans-group-count">${g.steps.length} step${g.steps.length !== 1 ? 's' : ''}</span>` : '');
                grp.appendChild(gh);
            }
            g.notes.forEach(n => grp.appendChild(el('p', 'ans-group-note', inlineFormat(n))));

            if (g.steps.length) {
                const list = el('ul', 'ans-steps');
                g.steps.forEach(st => {
                    const li = el('li', 'ans-step');
                    const id = `${uid}-step-${st.n}`;
                    const cite = sourceIds.has(st.provision)
                        ? `<a class="ans-cite" href="#${uid}-src-${cssSafe(st.provision)}" title="${escapeHtml(sourceTitles[st.provision] || st.provision)}">${escapeHtml(st.provision)}</a>`
                        : `<span class="ans-cite">${escapeHtml(st.provision)}</span>`;
                    li.innerHTML = `
                        <input type="checkbox" id="${id}">
                        <label for="${id}" class="ans-check" aria-hidden="true">${ICONS.check}</label>
                        <div class="ans-step-body">
                            <label for="${id}" class="ans-step-action"><span class="ans-step-num">${escapeHtml(st.n)}</span>${inlineFormat(st.action)}</label>
                            <div class="ans-step-meta">
                                ${cite}
                                ${st.appliesTo ? `<span class="ans-applies">Applies to: ${escapeHtml(st.appliesTo)}</span>` : ''}
                            </div>
                            ${st.notes.map(n => `<div class="ans-step-note ${noteKind(n)}">${inlineFormat(n)}</div>`).join('')}
                        </div>`;
                    li.querySelector('input').addEventListener('change', (e) => {
                        li.classList.toggle('done', e.target.checked);
                        updateProgress();
                    });
                    list.appendChild(li);
                });
                grp.appendChild(list);
            }
            sec.appendChild(grp);
        });
        updateProgress();
        root.appendChild(sec);
    }

    // ── Sources ──
    if (doc.sources.length) {
        const sec = el('section', 'ans-section');
        sec.appendChild(sectionHeader('sources', 'Sources'));
        const ol = el('ol', 'ans-sources');
        doc.sources.forEach(s => {
            const li = el('li');
            li.id = `${uid}-src-${cssSafe(s.id)}`;
            li.innerHTML = `<code class="ans-source-id">${escapeHtml(s.id)}</code>` +
                `<span class="ans-source-title">${escapeHtml(s.title || '')}</span>`;
            ol.appendChild(li);
        });
        sec.appendChild(ol);
        root.appendChild(sec);
        // Smooth-scroll + flash the source instead of jumping the whole page.
        root.addEventListener('click', (e) => {
            const a = e.target.closest('a.ans-cite');
            if (!a) return;
            e.preventDefault();
            const target = root.querySelector(`[id="${a.getAttribute('href').slice(1)}"]`);
            if (!target) return;
            target.scrollIntoView({ behavior: 'smooth', block: 'center' });
            target.classList.remove('flash');
            void target.offsetWidth;
            target.classList.add('flash');
        });
    }

    // ── Warnings / gaps / disclaimer ──
    doc.warnings.forEach(w => root.appendChild(callout('warning', '', [w])));
    if (doc.gaps.length || doc.gapsIntro.length) {
        const c = callout('warning', 'Knowledge gaps identified',
            doc.gapsIntro.length ? [doc.gapsIntro.join(' ')] : []);
        if (doc.gaps.length) {
            const ul = el('ul', 'ans-gaps');
            doc.gaps.forEach(g => ul.appendChild(el('li', '',
                (g.label ? `<strong>${escapeHtml(g.label)}</strong> — ` : '') + inlineFormat(g.text))));
            c.querySelector('.ans-callout-body').appendChild(ul);
        }
        root.appendChild(c);
    }
    if (doc.disclaimer.length) {
        root.appendChild(el('div', 'ans-disclaimer', `${ICONS.info}<span>${doc.disclaimer.map(escapeHtml).join(' ')}</span>`));
    }
    return root;
}

function noteKind(note) {
    if (/not yet in force/i.test(note)) return 'pending';
    if (/partly supported|not checked/i.test(note)) return 'caution';
    return '';
}

function cssSafe(s) {
    return String(s).replace(/[^a-zA-Z0-9_-]/g, '_');
}

function renderAbstain(text) {
    const wrap = el('div', 'ans-abstain');
    wrap.appendChild(el('div', 'ans-abstain-title', `${ICONS.warning}<span>Unable to give a reliable answer</span>`));
    text.split(/\n{2,}/).forEach(para => {
        const p = para.trim();
        if (!p) return;
        const m = p.match(/^Reason:\s*([\s\S]*)$/);
        if (m) wrap.appendChild(el('div', 'ans-abstain-reason', `<span>Reason</span>${inlineFormat(m[1])}`));
        else wrap.appendChild(el('p', '', inlineFormat(p)));
    });
    return wrap;
}

/** Generic fallback: paragraphs, bullet lists, section titles, warnings. */
function formatGeneric(text) {
    const out = [];
    let list = null;
    const flush = () => { if (list) { out.push(`<ul>${list.join('')}</ul>`); list = null; } };
    for (const raw of text.split('\n')) {
        const line = raw.trim();
        if (!line) { flush(); continue; }
        if (BAR_RE.test(line)) { flush(); out.push('<hr class="answer-hr">'); continue; }
        const bullet = line.match(/^[-*•]\s+(.+)$/);
        if (bullet) { (list ||= []).push(`<li>${inlineFormat(bullet[1])}</li>`); continue; }
        flush();
        if (line.startsWith('⚠')) out.push(`<div class="answer-warning">${inlineFormat(line)}</div>`);
        else if (/^[A-Z][A-Z\s&\/]{3,}$/.test(line)) out.push(`<div class="answer-section-title">${escapeHtml(line)}</div>`);
        else out.push(`<p>${inlineFormat(line)}</p>`);
    }
    flush();
    return out.join('');
}

function formatTime(d) {
    return d instanceof Date ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
}

async function copyText(text, btn) {
    try {
        await navigator.clipboard.writeText(text);
        const prev = btn.innerHTML;
        btn.classList.add('copied');
        btn.innerHTML = `${ICONS.check}<span>Copied</span>`;
        setTimeout(() => { btn.classList.remove('copied'); btn.innerHTML = prev; }, 1500);
    } catch { /* clipboard unavailable (e.g. insecure context) */ }
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Pipeline Inspector
// ═══════════════════════════════════════════════════════════════════════════════

function renderPipelineInspector(pipeline, trace) {
    const container = document.createElement('div');
    container.className = 'pipeline-inspector';

    // Toggle button
    const toggle = document.createElement('button');
    toggle.className = 'pipeline-toggle';
    toggle.innerHTML = '<span>Inspect Pipeline</span> <span class="chevron">▸</span>';

    const content = document.createElement('div');
    content.className = 'pipeline-content';

    const timeline = document.createElement('div');
    timeline.className = 'pipeline-timeline';

    // ── Build stages ──
    const stages = buildPipelineStages(pipeline, trace);
    stages.forEach(s => timeline.appendChild(renderStage(s)));

    content.appendChild(timeline);

    // Toggle logic
    toggle.addEventListener('click', () => {
        const isOpen = content.classList.contains('open');
        content.classList.toggle('open');
        toggle.classList.toggle('open');
    });

    container.appendChild(toggle);
    container.appendChild(content);
    return container;
}

function buildPipelineStages(p, trace) {
    const stages = [];

    // 1. Classification
    if (p.classification) {
        const c = p.classification;
        const confidence = typeof c.confidence === 'number' ? c.confidence.toFixed(2) : '?';
        stages.push({
            name: 'Classification',
            summary: `${c.domain || '?'} • ${confidence}`,
            status: c.domain && c.domain !== 'unknown' ? 'success' : 'error',
            details: [
                { label: 'Intent', value: c.intent },
                { label: 'Domain', value: c.domain },
                { label: 'All Domains', value: (c.all_domains || []).join(', ') || '—' },
                { label: 'Confidence', value: confidence },
                { label: 'Normalized', value: c.normalized_query },
                { label: 'Keywords', value: (c.keywords || []).join(', ') || '—' },
            ],
        });
    }

    // 2. Retrieval
    if (p.retrieval) {
        const r = p.retrieval;
        const docCount = (r.docs || []).length;
        stages.push({
            name: 'Retrieval',
            summary: `${docCount} document${docCount !== 1 ? 's' : ''} retrieved`,
            status: docCount > 0 ? 'success' : 'warning',
            details: [
                ...(r.rewritten_query ? [{ label: 'Rewritten', value: r.rewritten_query }] : []),
                { label: 'Retries', value: String(r.retry_count || 0) },
            ],
            docsTable: r.docs,
        });
    }

    // 3. Context Grading
    if (p.context_grading && p.context_grading.grade) {
        const g = p.context_grading;
        stages.push({
            name: 'Context Grading',
            summary: g.grade,
            status: g.grade === 'sufficient' ? 'success' : 'error',
            details: [
                { label: 'Grade', value: g.grade, badge: g.grade === 'sufficient' ? 'success' : 'error' },
                { label: 'Reason', value: g.reason },
            ],
        });
    }

    // 4. Generation
    if (p.generation) {
        const g = p.generation;
        const citCount = (g.citations || []).length;
        stages.push({
            name: 'Generation',
            summary: `${citCount} citation${citCount !== 1 ? 's' : ''}`,
            status: 'info',
            details: [
                { label: 'Citations', value: (g.citations || []).join(', ') || '—' },
                { label: 'Gen Retries', value: String(g.retry_count || 0) },
            ],
        });
    }

    // 4b. Settings echo (what the run actually used)
    if (p.settings) {
        const st = p.settings;
        stages.push({
            name: 'Run Settings',
            summary: `${st.provider} • top_k=${st.top_k} • as of ${st.as_of}`,
            status: 'info',
            details: [
                { label: 'Provider', value: st.provider },
                { label: 'Top-k per domain', value: String(st.top_k) },
                { label: 'Valid as of', value: st.as_of },
                { label: 'Claim checks', value: st.verify_claims ? 'on' : 'off' },
            ],
        });
    }

    // 4c. Per-domain results with claim-level verdicts (typed DomainResult from the API)
    if (Array.isArray(p.domains) && p.domains.length) {
        const cv = p.claim_verification || {};
        const details = p.domains.map(d => {
            const steps = (d.steps || []).map(st =>
                `[${st.verdict || 'unchecked'}] ${st.action} — ${st.provision_id}` +
                (st.verdict_reason ? ` (${st.verdict_reason})` : '') + (st.note ? ` [NOTE: ${st.note}]` : ''));
            const dropped = (d.dropped_steps || []).map(st => `DROPPED: ${st.action} — ${st.provision_id}`);
            const body = [...steps, ...dropped];
            return {
                label: `${d.domain} (${d.grade})`,
                value: body.length ? body.join('\n') : (d.reason || 'no steps'),
            };
        });
        if (p.domain_gaps && p.domain_gaps.length) {
            details.push({ label: 'Knowledge gaps', value: p.domain_gaps.join('\n') });
        }
        stages.push({
            name: 'Domains & Claim Checks',
            summary: `entailed ${cv.entailed || 0} • partial ${cv.partial || 0} • dropped ${cv.dropped || 0}`,
            status: (cv.dropped || 0) === 0 && (cv.unchecked || 0) === 0 ? 'success' : 'warning',
            details,
        });
    }

    // 5/6. Citation Verification
    if (p.citation_verification) {
        const cv = p.citation_verification;
        const vCount = (cv.verified || []).length;
        const fCount = (cv.failed || []).length;
        stages.push({
            name: 'Citation Verification',
            summary: `${vCount} verified, ${fCount} failed`,
            status: fCount === 0 ? 'success' : 'warning',
            details: [
                { label: 'Verified', value: (cv.verified || []).join(', ') || '—' },
                ...(fCount > 0 ? [{ label: 'Failed', value: cv.failed.join(', ') }] : []),
            ],
        });
    }

    // 6. Groundedness
    if (p.groundedness && p.groundedness.grade) {
        const g = p.groundedness;
        stages.push({
            name: 'Groundedness',
            summary: g.grade,
            status: g.grade === 'grounded' ? 'success' : 'error',
            details: [
                { label: 'Grade', value: g.grade, badge: g.grade === 'grounded' ? 'success' : 'error' },
                { label: 'Reason', value: g.reason },
            ],
        });
    }

    // 7. Answerability
    if (p.answerability && p.answerability.grade) {
        const a = p.answerability;
        stages.push({
            name: 'Answerability',
            summary: a.grade,
            status: a.grade === 'answers' ? 'success' : 'error',
            details: [
                { label: 'Grade', value: a.grade, badge: a.grade === 'answers' ? 'success' : 'error' },
                { label: 'Reason', value: a.reason },
            ],
        });
    }

    // 8. Abstain (if triggered)
    if (p.abstain_info && p.abstain_info.triggered) {
        stages.push({
            name: 'Abstained',
            summary: 'Pipeline abstained',
            status: 'error',
            details: [
                { label: 'Reason', value: p.abstain_info.reason },
            ],
        });
    }

    // 9. Trace log (always)
    if (trace && trace.length > 0) {
        stages.push({
            name: 'Full Trace',
            summary: `${trace.length} entries`,
            status: 'info',
            traceLog: trace,
        });
    }

    return stages;
}

function renderStage(stage) {
    const el = document.createElement('div');
    el.className = `stage ${stage.status}`;

    // Dot
    const dot = document.createElement('div');
    dot.className = 'stage-dot';
    el.appendChild(dot);

    // Header
    const header = document.createElement('div');
    header.className = 'stage-header';
    header.innerHTML = `
        <span class="stage-name">${escapeHtml(stage.name)}</span>
        <span class="stage-summary">${escapeHtml(stage.summary || '')}</span>
        <span class="stage-chevron">▸</span>
    `;

    // Body
    const body = document.createElement('div');
    body.className = 'stage-body';

    // Details
    if (stage.details) {
        stage.details.forEach(d => {
            const row = document.createElement('div');
            row.className = 'stage-detail';

            const label = document.createElement('span');
            label.className = 'detail-label';
            label.textContent = d.label;

            const value = document.createElement('span');
            value.className = 'detail-value';

            if (d.badge) {
                const badge = document.createElement('span');
                badge.className = `status-badge ${d.badge}`;
                badge.textContent = d.value || '—';
                value.appendChild(badge);
            } else {
                value.textContent = d.value || '—';
            }

            row.appendChild(label);
            row.appendChild(value);
            body.appendChild(row);
        });
    }

    // Docs table
    if (stage.docsTable && stage.docsTable.length > 0) {
        body.appendChild(renderDocsTable(stage.docsTable));
    }

    // Trace log
    if (stage.traceLog) {
        body.appendChild(renderTraceLog(stage.traceLog));
    }

    // Toggle
    header.addEventListener('click', () => {
        el.classList.toggle('open');
    });

    el.appendChild(header);
    el.appendChild(body);
    return el;
}

function renderDocsTable(docs) {
    const table = document.createElement('table');
    table.className = 'docs-table';

    const thead = document.createElement('thead');
    thead.innerHTML = `
        <tr>
            <th>#</th>
            <th>Provision ID</th>
            <th>Title</th>
            <th>Score</th>
        </tr>
    `;
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    docs.forEach((d, i) => {
        const tr = document.createElement('tr');
        const score = typeof d.combined_score === 'number' ? d.combined_score.toFixed(3) : '—';
        tr.innerHTML = `
            <td>${i + 1}</td>
            <td>${escapeHtml(d.provision_id || '—')}</td>
            <td>${escapeHtml(d.title || '—')}</td>
            <td class="score">${score}</td>
        `;

        // Add tooltip/expand for text preview if available
        if (d.text) {
            tr.title = d.text.substring(0, 200) + '…';
            tr.style.cursor = 'help';
        }

        tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    return table;
}

function renderTraceLog(trace) {
    const log = document.createElement('div');
    log.className = 'trace-log';
    trace.forEach(entry => {
        const line = document.createElement('div');
        line.className = 'trace-entry';
        line.textContent = entry;
        log.appendChild(line);
    });
    return log;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test Lab
// ═══════════════════════════════════════════════════════════════════════════════

async function runLabTest() {
    const query = dom.labQuery.value.trim();
    if (!query) {
        dom.labQuery.focus();
        return;
    }

    const unit = dom.labUnit.value;
    const topK = parseInt(dom.labTopk.value);

    // Loading state
    dom.labRunBtn.classList.add('loading');
    dom.labRunBtn.disabled = true;
    dom.labResults.classList.remove('visible');

    const startTime = Date.now();

    // Map unit to endpoint
    const endpoints = {
        query: '/api/test/query',
        rag:   '/api/test/rag',
    };

    try {
        const res = await fetch(endpoints[unit], {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, top_k: topK }),
        });

        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }

        const data = await res.json();
        const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);

        // Render result
        dom.labResultsTitle.textContent = `${unitLabel(unit)} — Output`;
        dom.labResultsTime.textContent = `${elapsed}s`;
        dom.labResultsBody.innerHTML = '';
        dom.labResultsBody.appendChild(renderJsonHighlighted(data));
        dom.labResults.classList.add('visible');

    } catch (err) {
        const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
        dom.labResultsTitle.textContent = 'Error';
        dom.labResultsTime.textContent = `${elapsed}s`;
        dom.labResultsBody.innerHTML = '';
        const errEl = document.createElement('div');
        errEl.className = 'lab-error';
        errEl.textContent = err.message;
        dom.labResultsBody.appendChild(errEl);
        dom.labResults.classList.add('visible');
    } finally {
        dom.labRunBtn.classList.remove('loading');
        dom.labRunBtn.disabled = false;
    }
}

function unitLabel(unit) {
    return {
        query: 'Query Processing',
        rag: 'RAG Pipeline',
        classify: 'Domain Classification',
    }[unit] || unit;
}

// ═══════════════════════════════════════════════════════════════════════════════
// JSON Syntax Highlighting
// ═══════════════════════════════════════════════════════════════════════════════

function renderJsonHighlighted(data) {
    const pre = document.createElement('pre');
    const json = JSON.stringify(data, null, 2);

    // Simple syntax highlighting
    const highlighted = json.replace(
        /("(?:\\.|[^"\\])*")\s*:/g,
        '<span class="json-key">$1</span>:'
    ).replace(
        /:\s*("(?:\\.|[^"\\])*")/g,
        ': <span class="json-string">$1</span>'
    ).replace(
        /:\s*(\d+\.?\d*)/g,
        ': <span class="json-number">$1</span>'
    ).replace(
        /:\s*(true|false)/g,
        ': <span class="json-bool">$1</span>'
    ).replace(
        /:\s*(null)/g,
        ': <span class="json-null">$1</span>'
    );

    pre.innerHTML = highlighted;
    return pre;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Utilities
// ═══════════════════════════════════════════════════════════════════════════════

function genId() {
    return 'msg_' + Date.now().toString(36) + '_' + Math.random().toString(36).substring(2, 7);
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
    });
}

// ═══════════════════════════════════════════════════════════════════════════════
// Boot
// ═══════════════════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', init);
