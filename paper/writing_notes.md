# Writing notes for the paper

These notes hold the content of every section of `main.tex` as bullet points: claims, numbers and reasons.
There is no finished prose here. Write each paragraph in your own words from these notes, then paste it over
the matching paragraph in `main.tex`. Keep the tables, figures and references as they are.

Every number below is taken from the result files and already appears in `main.tex`.

Two markers are used. **[REVIEWER]** means a reviewer is likely to question this, so explain it carefully in
your own words. **[CHECK]** means a placeholder or fact only you can confirm.

---

## Abstract (aim for 200–250 words)

- Problem: Indian businesses must follow many statutes at once (data protection, company law, tax, labour, IP).
- LLMs can write compliance procedures, but a step is only useful if it cites the provision that requires it.
- Task name: multi-statute compliance workflow generation.
- Resource:
  - corpus of 4,888 provisions, 56 instruments, with effective dates, including the DPDP Act 2023 and Rules 2025;
  - 200 queries (170 answerable, 30 out of scope) with gold provision lists.
- Finding on LLMs without retrieval:
  - non-existent provisions cited in 37 of 100 queries;
  - judge: 19.8% of claim–citation pairs fully supported, 31.7% unsupported or invalid.
- System (StatuteFlow): split by domain → hybrid search → LLM grader picks context → steps may cite only
  retrieved provisions → each step checked against the cited text.
- Results:
  - 0 non-existent citations over 200 queries;
  - judge rates 0.8% of pairs unsupported;
  - recall 0.862 on the main set (CI 0.813–0.909), +0.243 over the best baseline;
  - recall 0.946 on queries written after freezing.
- Trade-off: a core-citation filter takes precision from 0.156 to 0.529 and costs 0.156 recall. Both settings
  are reported.
- Method note: paired bootstrap CIs; the paper discusses the limits of an LLM judge.

## I. Introduction

- Opening example: a founder launching an app that collects phone numbers.
  - They need ordered steps: notice → consent → grievance contact → breach reporting within the deadline.
  - Each step needs its provision, because that is how a lawyer, auditor or regulator checks it.
- Why India is hard:
  1. Obligations are scattered. One contractor question touches the Income-tax Act, the CGST Act,
     contract-labour law and the Companies Act.
  2. The law changes. The DPDP Act and Rules come into force in phases, and the Income-tax Act 1961 is being
     replaced by the 2025 Act.
- Prior evidence of hallucination:
  - general LLMs: 58–88% on US case law (Dahl et al.);
  - commercial RAG legal tools: more than 17% (Magesh et al.).
- Why a fake citation is worse than none: false assurance that a step is required, or a real requirement
  that goes unnoticed.
- Research question: can every cited provision exist, be in force on the date, and support its step? What
  does that cost in coverage?
- Contributions (4):
  1. Task and benchmark: corpus and queries as above; 100 of the 170 answerable queries are multi-domain;
     50 queries were written after freezing.
  2. Evidence of fabrication: 37% of queries; 19.8% fully supported.
  3. Pipeline: never cites a non-existent provision; +0.243 recall (CI 0.178–0.311).
  4. Precision–recall trade-off, measured with two frozen versions; exact-match precision understates
     citation quality.
- Throughout: paired bootstrap CIs, which query sets each version saw, and limits in Section VII.

## II. Related work (keep the citations exactly as they are)

- Legal hallucination:
  - Dahl; Magesh. Their definition of hallucination (a true claim attributed to a source that does not
    support it) is what our verifier checks.
  - PARCEL: claim-level labels; plausible fake citations are the hardest case.
  - HalluDetect: Indian consumer chatbots, not statutes.
- Statutory retrieval:
  - BSARD (Belgium), SARA (US tax), LegalBench-RAG (contracts), ObliQA/RIRAG (financial regulation).
  - Gokhan & Briscoe: retrieval degrades when several passages are needed, which is our multi-domain case.
  - PrivaCI-Bench: naive RAG can hurt on data-protection questions; we see the same for single-pass RAG.
- Indian legal NLP:
  - Mostly about judgments: ILDC, IL-TUR, NyayaRAG. ILSIC maps queries to statutes as classification.
  - Closest system [REVIEWER]: domain-partitioned hybrid RAG for Indian law.
    - Theirs: 40 synthetic questions, LLM judge, no provision gold labels, no abstention, no dates.
    - Ours adds gold lists, out-of-scope queries, date filtering, a held-out set and step verification.
- Faithfulness and corrective RAG:
  - RAG (Lewis); ALCE; FActScore; RAGAS; ARES.
  - Self-RAG and CRAG (our grader is in this family).
  - Abstention survey (Wen); temporal validity as a hard constraint (Prior et al.).
- Positioning:
  - Other compliance systems return a verdict on an artefact; we generate an ordered procedure with a checked
    citation per step.
  - The components are familiar. The novelty is the task, the resource, the citation guarantees and the
    measured costs.

## III. Task and benchmark

- Task definition: keep the maths as is (q, t, steps s_i, cited c_i in P_t, faithful = exists and entails).
  As-of date: 15 Oct 2026.
- Corpus:
  - 4,888 provisions, 56 instruments, 5 domains (Table I).
  - Fields: ID, statute, chapter, title, text, summary, keywords, penalty flag, effective date.
  - Types: 4,337 sections, 246 rules, 163 forms, 50 model standing orders, 36 schedules, 34 regulations.
  - Median 109 words (mean 262).
  - [CHECK] Sources: say where you got the texts (official gazette / ministry sites?).
- Query sets (Table II):
  - Gold lists average 2.38–3.02 provisions; multi-domain queries span 2–5 domains; 10 OOS queries per set.
  - Main (100): used during development.
  - Held-out A (50): written after an early version; later inspected for v5/v6.
  - Held-out B (50): written after v6 was frozen; clean for v6 only.
  - v7: no clean set (its prompt was compared on v6 outputs of all sets).
  - [REVIEWER] Say who wrote held-out B and how you made sure it was independent. [CHECK]
- Metrics:
  - recall = share of gold cited, per-query mean, refusal = 0;
  - precision pooled, exact ID match;
  - invalid = IDs not in the corpus;
  - abstention and false refusals;
  - judge labels: entailed / partial / unsupported / invalid;
  - bootstrap: 10,000 resamples, seed 0, paired by query.

## IV. System

- Built on LangGraph; structured outputs everywhere (Fig. 1).
- Classification:
  - intent filter;
  - statute-name resolver;
  - LLM with a domain guide assigns 1–5 domains;
  - foreign or out-of-corpus questions refused here.
- One worker per domain, because big domains crowd out small ones (tax = 45% of the corpus).
- Planner: focused query, aspects, up to 8 suggested provisions; unresolvable suggestions are discarded.
- Retrieval:
  - BM25 top 300 in the domain;
  - score = 0.3 × normalised BM25 + 0.7 × cosine (all-mpnet-base-v2, 768-d, pgvector);
  - shallow RRF (k = 2, top 6 per list) across aspects plus the named statute;
  - date filter.
- Grader picks from the top 20, in order of importance (CRAG-like); resolved suggestions are added.
- Constrained generation:
  - the citation field is an enum of the context IDs, so a step cannot cite anything not retrieved;
  - the zero-invalid result follows from the design.
- Claim check:
  - one provision per step; entailed / partial / unsupported; 4,000-char window around the overlapping text;
  - unsupported steps dropped, partial steps kept and flagged;
  - a number missing from the text downgrades entailed to partial.
- Answer grading:
  - groundedness and answerability graders; at most one regeneration;
  - fallback keeps only entailed steps; refuse only if none remain.
- v7 filter:
  - v6 answers cite about 15 provisions;
  - one call lists the issues and keeps the primary obligation-creating provision per issue (a second one if
    two aspects are asked);
  - drops definitions, penalties and powers;
  - always keeps the grader's top pick per domain.
- Version list: P0 → P1 suggestions → P2 rules, statute search, scope → v4 grader → v5 snippets, domain guide,
  stricter grading → v6 suggestion cap and coverage, fallback → v7 filter.

## V. Setup

- Generator gemini-3.1-flash-lite at temperature 0, deliberately small so the pipeline, not scale, explains
  the results.
- Judge gemini-3.5-flash at temperature 0.
- Baselines (5):
  - LLM names only (mapped to IDs);
  - LLM IDs given;
  - single-pass RAG with BM25 and with hybrid search (top 8, no checks);
  - hybrid RAG with an abstain instruction.
- Stability: v4 at temperature 0.2 gave 0.787 vs 0.776; 79 of 90 per-query scores identical.
- Retries until success; no query dropped.

## VI. Results

### Main comparison (Table III)

- Single-pass RAG is weak on multi-domain queries: 0.610 single vs 0.228 multi; retriever recall@20 = 0.509.
  - Why: one embedding cannot cover tax + labour + company law, and big domains crowd out small ones.
- The LLM with no retrieval does better on multi-domain (0.619) but invents citations.
- StatuteFlow v6 multi-domain recall = 0.853.
- Paired comparisons:
  - v6 vs best baseline: +0.243 [0.178, 0.311];
  - v6 vs hybrid RAG: +0.422 [0.342, 0.502];
  - v7: +0.084 [0.020, 0.149] and +0.263 [0.177, 0.351].
- Refusal:
  - RAG + abstain: 10/10 OOS but 11/90 false refusals;
  - StatuteFlow: 10/10 OOS, 1–2 false refusals.
  - Why: scope is decided before retrieval; afterwards it refuses only if no step survives.

### Faithfulness (Table IV, main set, judge)

- LLM only: 19.8% entailed, 16.8% unsupported, 14.8% invalid; 2 in 3 answers have a bad step; 37 queries with
  invalid IDs, 63 distinct fake IDs.
  - The fake IDs look real (correct naming scheme, plausible section numbers), so they are hard to spot.
- Single-pass RAG still invents 8 IDs.
- StatuteFlow: 0 invalid across all 600 pipeline answers.
- Internal check, v6 (2,817 steps): 80.6% entailed, 16.5% partial, 2.9% dropped. v7 almost the same.
  - [REVIEWER] This is the generator checking itself; say clearly that it is not comparable with the
    baselines.
- Judge:
  - v6 0.8% unsupported (CI 0.3–1.5%); v7 1.2% (0.3–2.4%); LLM only 31.7% (25.3–38.7%).
  - v6 makes 3× more claims at the same low rate.
- [REVIEWER] The higher "partial" share (v6 22.5%, v7 33.1%, baselines about 17%) must be explained, not
  hidden:
  - partial = a step adds a detail (deadline, actor, condition) that the one cited provision lacks;
  - v7: steps on the provisions v7 keeps are 70.0% entailed vs 79.2% on the ones it removes; the filter keeps
    broad sections and drops the exact-match procedural ones;
  - precision and strict entailment conflict; citing two provisions per step might fix both.
- Judge stability: 290 identical pairs judged in separate batches; same verdict 267 times (92.1%).

### Development history (Table V)

- Biggest jump +0.125 from the grader (the right provision was often in the top 20 but cut by the fixed top-k).
- v5: the verifier had been removing correct citations because the supporting sentence fell outside its text
  window.
- v6: fixed planner-named provisions the grader skipped, and over-strict refusals.
  - v6 vs v5: +0.046 [0.005, 0.092]; 14 queries better, 4 worse.
  - Fallback fired twice and rescued 1 answer.

### Held-out (Table VI)

- v6 on held-out B: 0.946 [0.896, 0.988]; 35 of 40 answerable queries fully correct.
- Higher than the main set because the main set holds the hard development queries.
- Remaining weakness: domain detection exact match 78% (main) and 80% (held-out B); a missed domain loses all
  its provisions.
- Partnership-firm OOS query answered by both v6 and v7 with loosely related company-law provisions.

### Trade-off (Fig. 2)

- v6 cites 14–16 provisions vs 2.4–3.0 gold; precision 0.144–0.167.
- Where v6 citations go: 16% gold, 37% same statute as gold, 42% other statute in the right domain, 6% wrong
  domain. Most are relevant, and all passed the check, so exact-match precision is a lower bound.
- Offline filter designs on 170 queries (precision / recall):
  - top-2: 0.466 / 0.731;
  - strict: 0.595 / 0.725;
  - strict + top pick (chosen): 0.537 / 0.754;
  - lenient: 0.450 / 0.772.
- Online result: precision 0.156 → 0.529, recall 0.890 → 0.734.
  - Paired drops: main −0.159, A −0.130, B −0.172 (CIs in `main.tex`).
- Offline estimate close to the real result.
- Lost recall: gold lists pairing an Act section with its Rule (DPDP s.8 + r.7), or old and new Income-tax
  provisions.
- 4 selection-call failures on held-out B.
- Framing: two settings for two kinds of reader (checklist for a lawyer vs the controlling provision only).
  Next step: per-query switch or ranking.

### Error analysis

- 63 v5 misses: 40 never retrieved into the top 20, 16 in context but not cited, 5 lost to refusal.
- v6 recovered 24 (7 / 13 / 4) and lost 8. So selection and refusal improved; retrieval did not.
- Fusion simulation: gold in the top-20 pool went only from 279 to 282 of 333, so reranking is not the fix.
- The missing ones are rules, forms and schedules with different wording. Proposed fix: link sections to the
  rules that implement them.

### Cost

- v6: median 60 s, 31.7k tokens; v7: 63 s, 29.1k tokens; baseline: 1 call.
- Free tier, small model; about 6M tokens per 200-query evaluation.

## VII. Limitations (keep all five; reviewers look for these)

- Judge: same model family as the generator; self-preference and other biases; legal judges over-accept.
  - Invalid counts are exact lookups; entailment rates depend on the judge.
  - Need a human audit and a cross-family judge. Only the main set was judged.
- Gold labels: written by non-lawyers, not expert-reviewed; 200 queries is a diagnostic set; exact match
  makes precision a lower bound.
- Leakage: main set and held-out A were used in development; held-out B is clean for v6, not v7.
- Single model, single runs: no stronger generator, no full CRAG / Self-RAG baseline; hosted models change
  (IDs and dates are logged).
- Not legal advice: verified citations do not mean the procedure is complete or applies to a given business.

## VIII. Conclusion

- Restate the task and resource.
- The LLM fabricates in more than a third of queries.
- StatuteFlow: cannot cite unretrieved provisions; checks each step; 0.862 dev and 0.946 held-out recall;
  refuses OOS.
- There is a sharp precision–recall trade-off, measured at two settings.
- Next: human and expert validation of the judge; section-to-rule links; more held-out and adversarial
  queries.

## Back matter [CHECK]

- Authors, institution, emails.
- Repository URL / DOI.
- Acknowledgements. Keep the AI-assistance disclosure sentence (IEEE requires it).
- Every reference marked `% VERIFY` in `main.tex`.

---

## Suggested workflow for your team

1. Split the sections between team members.
2. Each person writes their sections from these notes, without looking at the current paragraphs.
3. Paste each new paragraph over the old one in `main.tex`.
4. Send me the updated file. I'll check every number, claim and reference against the results and flag
   anything that is wrong or overclaimed, without rewriting your sentences.
