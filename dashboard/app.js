const byId = (id) => document.getElementById(id);
const queueView = byId("queue-view");
const reportView = byId("report-view");
const dialog = byId("analysis-dialog");
const contractText = byId("contract-text");
const fileInput = byId("contract-file");
const sourceText = byId("source-text");
const expandSource = byId("expand-source");
const pageSize = 12;
const formatNumber = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });
let sampleQueue;
const sessionReports = [];
let queueMode = "session";
let page = 0;
let report;
let clauses = [];
let selectedClause;
let paragraphs = [];
let fullParagraph = false;
let openingReport = false;
let analysisPending = false;
let retryFiles;

function element(tag, text = "", className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function notify(id, message, isError = false) {
  const node = byId(id);
  node.textContent = message;
  node.classList.toggle("error", isError);
  node.hidden = !message;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function priority(value) {
  return element("span", value, `priority ${value.toLowerCase()}`);
}

function emptyRow(message, span) {
  const row = element("tr");
  const cell = element("td", message, "empty");
  cell.colSpan = span;
  row.append(cell);
  return row;
}

function renderQueue() {
  const query = byId("queue-search").value.trim().toLowerCase();
  const bucket = byId("queue-priority").value;
  const priorityOrder = { High: 0, Medium: 1, Low: 2 };
  const queue = queueMode === "samples" ? (sampleQueue ?? []) : [...sessionReports]
    .sort((a, b) => priorityOrder[a.risk_bucket] - priorityOrder[b.risk_bucket] || b.score - a.score)
    .map((result, index) => ({
      rank: index + 1,
      title: result.contract_title,
      contract_id: result.input_label,
      score: result.score,
      risk_bucket: result.risk_bucket,
      risk_clauses: result.clauses.filter((clause) => clause.risk_level !== "Unrated").length,
      result,
    }));
  const matches = queue.filter((entry) => (
    (bucket === "all" || bucket === entry.risk_bucket)
    && `${entry.title} ${entry.contract_id}`.toLowerCase().includes(query)
  ));
  const start = page * pageSize;
  const rows = matches.slice(start, start + pageSize).map((entry) => {
    const row = element("tr");
    const contract = element("td");
    const button = element("button", entry.title, "text-button contract-link");
    button.type = "button";
    button.addEventListener("click", () => {
      if (entry.result) showReport(entry.result);
      else openReport(`/api/example?rank=${entry.rank}`);
    });
    const identifier = element("span", entry.contract_id, "identifier");
    identifier.title = entry.contract_id;
    contract.append(button, identifier);
    const bucketCell = element("td");
    bucketCell.append(priority(entry.risk_bucket));
    row.append(element("td", entry.rank, "number rank"), contract, bucketCell,
      element("td", formatNumber.format(entry.score), "number"),
      element("td", entry.risk_clauses, "number"));
    return row;
  });
  const empty = queueMode === "session" && !queue.length ? "Add contracts to start your queue."
    : queueMode === "samples" && !sampleQueue ? "Loading sample contracts…" : "No contracts match your filters.";
  byId("queue-rows").replaceChildren(...(rows.length ? rows : [emptyRow(empty, 5)]));
  const total = matches.length === 1 ? "1 contract" : `${matches.length} contracts`;
  byId("queue-count").textContent = matches.length
    ? `${start + 1}–${start + rows.length} of ${total}`
    : "0 contracts";
  byId("previous").disabled = page === 0;
  byId("next").disabled = start + pageSize >= matches.length;
}

async function loadQueue() {
  try {
    sampleQueue = await request("/api/queue");
    if (queueMode === "samples") renderQueue();
  } catch (error) {
    if (queueMode === "samples") notify("page-status", error.message, true);
  }
}

function switchQueue(mode) {
  queueMode = mode;
  page = 0;
  const samples = mode === "samples";
  byId("queue-search").value = "";
  byId("queue-priority").value = "all";
  byId("queue-search").placeholder = samples ? "Contract name or source ID" : "Contract name or filename";
  byId("session-queue").setAttribute("aria-pressed", String(!samples));
  byId("sample-queue").setAttribute("aria-pressed", String(samples));
  byId("example-actions").hidden = !samples;
  byId("queue-description").textContent = samples
    ? "Sample contracts ranked from CUAD annotations. Run the Freeze Tag demo to see a model-scored report."
    : "Your contracts are ranked by review priority, then by score.";
  notify("page-status", "");
  renderQueue();
  if (samples && !sampleQueue) loadQueue();
}

function showSessionQueue() {
  reportView.hidden = true;
  queueView.hidden = false;
  switchQueue("session");
  byId("queue-title").focus();
}

function sourcePages(clause) {
  const grounded = clause.evidence_status === "Grounded";
  const start = grounded ? clause.evidence_start_char : clause.candidate_start_char;
  const end = grounded ? clause.evidence_end_char : clause.candidate_end_char;
  if (start == null || end == null) return [];
  return (report.page_ranges ?? []).filter((page) => start < page.end && end > page.start);
}

function renderSource(clause) {
  sourceText.replaceChildren();
  sourceText.scrollTop = 0;
  expandSource.hidden = true;
  byId("source-clause").textContent = clause?.category ?? "";
  byId("source-detail").textContent = "";
  if (!clause) {
    byId("source-location").textContent = "Select a clause to inspect its source.";
    return;
  }
  const grounded = clause.evidence_status === "Grounded";
  const paragraphIndex = clause.evidence_paragraph_index ?? 0;
  const original = paragraphs[paragraphIndex] ?? [];
  const start = grounded ? clause.evidence_start_char : clause.candidate_start_char;
  const end = grounded ? clause.evidence_end_char : clause.candidate_end_char;
  byId("source-detail").textContent = [clause.evidence_detail, clause.rule_reason, clause.score_reason]
    .filter(Boolean).join(" ");
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > original.length) {
    byId("source-location").textContent = grounded ? "Verified quote" : "No verified source location";
    sourceText.textContent = clause.evidence || "Review this clause against the original contract.";
    return;
  }

  const pages = sourcePages(clause);
  const firstPage = pages[0];
  const lastPage = pages.at(-1);
  const pdfLocation = firstPage && (pages.length === 1 ? `PDF page ${firstPage.page}` : `PDF pages ${firstPage.page}–${lastPage.page}`);
  byId("source-location").textContent = [
    grounded ? "Verified quote" : "Candidate passage",
    pdfLocation,
    paragraphs.length > 1 ? `Paragraph ${paragraphIndex + 1}` : "",
    `Characters ${start.toLocaleString("en-US")}–${end.toLocaleString("en-US")}`,
  ].filter(Boolean).join(" · ");
  const firstChar = Math.min(firstPage?.start ?? 0, start);
  const lastChar = Math.max(lastPage?.end ?? original.length, end);
  const from = fullParagraph ? firstChar : Math.max(firstChar, start - 280);
  const to = fullParagraph ? lastChar : Math.min(lastChar, end + 280);
  const highlight = element("mark", original.slice(start, end).join(""), grounded ? "verified-mark" : "candidate-mark");
  sourceText.append(
    (from > firstChar ? "…" : "") + original.slice(from, start).join(""),
    highlight,
    original.slice(end, to).join("") + (to < lastChar ? "…" : ""),
  );
  expandSource.hidden = !fullParagraph && from === firstChar && to === lastChar;
  const fullLabel = firstPage ? (pages.length === 1 ? "Full page" : "Full pages")
    : paragraphs.length > 1 ? "Full paragraph" : "Full contract";
  expandSource.textContent = fullParagraph ? "Show excerpt" : fullLabel;
  expandSource.setAttribute("aria-pressed", String(fullParagraph));
  sourceText.scrollTop = Math.max(0, highlight.offsetTop - sourceText.offsetTop - 16);
}

function selectClause(clause) {
  selectedClause = clause;
  fullParagraph = false;
  for (const button of byId("clause-rows").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.category === clause?.category));
  }
  renderSource(clause);
}

function renderClauses() {
  const filter = byId("evidence-filter").value;
  const shown = clauses.filter((clause) => filter === "all" || clause.evidence_status === filter);
  const rows = shown.map((clause) => {
    const row = element("tr");
    const name = element("td");
    const button = element("button", clause.category, "text-button contract-link");
    button.type = "button";
    button.dataset.category = clause.category;
    button.addEventListener("click", () => {
      selectClause(clause);
      if (matchMedia("(max-width: 820px)").matches) {
        byId("source-title").scrollIntoView({ block: "start" });
      }
    });
    name.append(button, element("span", clause.risk_level, "clause-level"));
    const evidence = element("td");
    const grounded = clause.evidence_status === "Grounded";
    evidence.append(element("span", grounded ? "Verified quote" : "Needs review", grounded ? "verified" : "manual"));
    row.append(name, evidence, element("td", formatNumber.format(clause.points), "number"));
    return row;
  });
  byId("clause-count").textContent = shown.length === clauses.length
    ? `${clauses.length} detected` : `${shown.length} of ${clauses.length} detected`;
  byId("clause-rows").replaceChildren(...(rows.length ? rows : [emptyRow("No clauses match this filter.", 3)]));
  selectClause(shown.includes(selectedClause) ? selectedClause : shown[0]);
}

function protectionLabel(category) {
  return category === "Cap On Liability" ? "Liability cap" : category;
}

function reviewClauseButton(clause) {
  const button = element("button", clause.category, "text-button");
  button.type = "button";
  button.addEventListener("click", () => {
    byId("evidence-filter").value = "all";
    selectedClause = clause;
    renderClauses();
    byId("source-title").focus();
  });
  return button;
}

function renderReview(reasons) {
  const protections = report.missing_protections ?? [];
  const protectionReasons = new Set(protections.flatMap((check) => check.reasons));
  const reviewChecks = byId("review-checks");
  const checks = protections.map((check) => element("li", `${protectionLabel(check.category)} not detected. Verify in the original contract.`));
  for (const clause of clauses) {
    if (clause.risk_level !== "High" || clause.evidence_status !== "Needs Manual Review") continue;
    const row = element("li");
    row.append(reviewClauseButton(clause), element("span", "High risk · needs review", "review-detail"));
    checks.push(row);
  }
  reviewChecks.replaceChildren(...checks);
  reviewChecks.hidden = !checks.length;

  const drivers = [
    ...protections.map((check) => ({ name: `${protectionLabel(check.category)} not detected`, points: check.points })),
    ...reasons.filter((reason) => !protectionReasons.has(reason.name)),
  ].sort((a, b) => b.points - a.points).slice(0, 3);
  byId("first-review").hidden = !checks.length && !drivers.length;
  byId("score-drivers").parentElement.hidden = !drivers.length;
  byId("score-drivers").replaceChildren(...drivers.map((reason) => {
    const clause = clauses.find((entry) => reason.name.startsWith(`${entry.category} (`));
    const row = element("li");
    row.append(clause ? reviewClauseButton(clause) : element("span", reason.name),
      element("strong", `+${formatNumber.format(reason.points)} pts`, "review-points"));
    return row;
  }));
}

function showReport(result) {
  report = result;
  paragraphs = result.paragraphs.map((text) => Array.from(text));
  clauses = [...result.clauses].sort((a, b) => b.points - a.points || a.category.localeCompare(b.category));
  selectedClause = undefined;
  byId("report-title").textContent = result.contract_title;
  byId("report-source").textContent = result.rank
    ? `CUAD annotations · Queue rank ${result.rank}` : `Model run: ${result.source}`;
  const notes = byId("extraction-notes");
  notes.textContent = (result.extraction_notes ?? []).join(" ");
  notes.hidden = !notes.textContent;
  byId("priority").replaceChildren(priority(result.risk_bucket));
  byId("score").textContent = formatNumber.format(result.score);
  byId("risk-count").textContent = clauses.filter((clause) => clause.risk_level !== "Unrated").length;
  byId("manual-count").textContent = clauses.filter((clause) => clause.evidence_status === "Needs Manual Review").length;
  byId("severity").hidden = !result.severity_floor_applied;
  byId("score-details").open = false;
  const reasons = [...result.reasons].sort((a, b) => b.points - a.points);
  const protectionNames = new Map((result.missing_protections ?? []).flatMap((check) =>
    check.reasons.map((name) => [name, name === "No cap on liability" ? "Liability cap not detected" :
      name === "Uncapped liability with no cap" ? "Uncapped liability detected and liability cap not detected" : name])));
  byId("reasons").replaceChildren(...reasons.map((reason) => {
    const row = element("li");
    row.append(element("span", protectionNames.get(reason.name) ?? reason.name),
      element("strong", `${formatNumber.format(reason.points)} pts`));
    return row;
  }));
  if (!reasons.length) byId("reasons").append(element("li", "No scoring rules added points."));
  byId("evidence-filter").value = "all";
  queueView.hidden = true;
  reportView.hidden = false;
  renderReview(reasons);
  renderClauses();
  notify("page-status", "");
  byId("report-title").focus();
}

async function openReport(path) {
  if (openingReport) return;
  openingReport = true;
  notify("page-status", "Loading contract…");
  try {
    const result = await request(path);
    if (!dialog.open) showReport(result);
  } catch (error) {
    notify("page-status", error.message, true);
  } finally {
    openingReport = false;
    if (dialog.open) notify("page-status", "");
  }
}

function csvCell(value) {
  const str = String(value ?? "");
  const safe = /^[\p{White_Space}\uFEFF]*[=+@-]|^[\t\r\n]/u.test(str) ? "'" + str : str;
  return '"' + safe.replaceAll('"', '""') + '"';
}

function downloadRegister() {
  const fields = [
    "category", "risk_level", "points", "model_confidence", "confidence", "source",
    "evidence_status", "evidence_paragraph_index", "evidence_start_char", "evidence_end_char",
    "candidate_start_char", "candidate_end_char", "evidence", "rule_reason", "score_reason", "risk_rule_version",
  ];
  const rows = [
    ["contract", "review_priority", "risk_score", "report_source", ...fields, "pdf_page_start", "pdf_page_end"],
    ...clauses.map((clause) => {
      const pages = sourcePages(clause);
      return [report.contract_title, report.risk_bucket, report.score, report.source,
        ...fields.map((key) => clause[key]), pages[0]?.page, pages.at(-1)?.page];
    }),
  ];
  const data = rows.map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([data], { type: "text/csv;charset=utf-8" }));
  const link = element("a");
  link.href = url;
  link.download = "clause-register.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setAnalysisPending(pending) {
  analysisPending = pending;
  byId("analyze").disabled = pending;
  byId("close-dialog").disabled = pending;
  fileInput.disabled = pending;
  contractText.readOnly = pending;
  byId("contract-name").readOnly = pending;
}

function analyzeText(payload) {
  return request("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function analyzeFile(file) {
  return request(`/api/analyze?filename=${encodeURIComponent(file.name)}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
}

function clearFileMessages() {
  const results = byId("file-results");
  results.hidden = true;
  results.replaceChildren();
  byId("view-scored").hidden = true;
  byId("analyze").textContent = "Score contracts";
  byId("close-dialog").textContent = "Cancel";
  notify("form-status", "");
}

fileInput.addEventListener("change", () => {
  retryFiles = undefined;
  clearFileMessages();
});

byId("contract-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (analysisPending) return;

  const files = retryFiles ?? [...fileInput.files];
  const title = byId("contract-name").value.trim();
  const text = contractText.value;
  const jobs = files.map((file) => ({ name: file.name, file }));
  if (text.trim()) jobs.push({ name: title || "Pasted contract" });
  if (!jobs.length) {
    notify("form-status", "Choose a file or paste a contract.", true);
    return;
  }

  setAnalysisPending(true);
  clearFileMessages();
  const fileResults = byId("file-results");
  fileResults.hidden = false;
  for (const job of jobs) {
    job.status = element("span", "Waiting");
    const item = element("li");
    item.append(element("strong", job.name), job.status);
    fileResults.append(item);
  }

  const scored = [];
  const failed = [];
  for (const [index, job] of jobs.entries()) {
    notify("form-status", `Scoring ${index + 1} of ${jobs.length}…`);
    job.status.textContent = "Scoring";
    try {
      const result = job.file ? await analyzeFile(job.file) : await analyzeText({ title, text });
      scored.push(result);
      sessionReports.push(result);
      job.status.textContent = "Scored";
      if (!job.file) {
        contractText.value = "";
        byId("contract-name").value = "";
        byId("paste-option").open = false;
      }
    } catch (error) {
      failed.push(job);
      job.status.textContent = error.message;
      job.status.className = "file-error";
    }
  }

  setAnalysisPending(false);
  fileInput.value = "";
  retryFiles = failed.length ? failed.filter((job) => job.file).map((job) => job.file) : undefined;
  if (failed.length) {
    notify("form-status", `${scored.length} scored · ${failed.length} need attention`, true);
    byId("analyze").textContent = "Retry failed contracts";
    byId("close-dialog").textContent = "Close";
    byId("view-scored").hidden = !sessionReports.length;
    return;
  }

  clearFileMessages();
  dialog.close();
  showSessionQueue();
  if (scored.length === 1) showReport(scored[0]);
});

async function runDemo() {
  const button = byId("model-demo");
  button.disabled = true;
  notify("page-status", "Scoring the Freeze Tag contract…");
  try {
    const result = await analyzeText({ sample: "freeze-tag" });
    sessionReports.push(result);
    showSessionQueue();
    showReport(result);
  } catch (error) {
    notify("page-status", error.message, true);
  } finally {
    button.disabled = false;
  }
}

byId("queue-search").addEventListener("input", () => { page = 0; renderQueue(); });
byId("queue-priority").addEventListener("change", () => { page = 0; renderQueue(); });
byId("previous").addEventListener("click", () => { page -= 1; renderQueue(); });
byId("next").addEventListener("click", () => { page += 1; renderQueue(); });
byId("example").addEventListener("click", () => openReport("/api/example"));
byId("model-demo").addEventListener("click", runDemo);
byId("session-queue").addEventListener("click", () => switchQueue("session"));
byId("sample-queue").addEventListener("click", () => switchQueue("samples"));
byId("new-analysis").addEventListener("click", () => dialog.showModal());
function closeAnalysis() {
  dialog.close();
  if (sessionReports.length && queueMode === "session") renderQueue();
}
byId("close-dialog").addEventListener("click", closeAnalysis);
byId("view-scored").addEventListener("click", () => { dialog.close(); showSessionQueue(); });
dialog.addEventListener("cancel", (event) => {
  event.preventDefault();
  if (!analysisPending) closeAnalysis();
});
byId("back-to-queue").addEventListener("click", () => {
  reportView.hidden = true;
  queueView.hidden = false;
  byId("queue-title").focus();
});
byId("evidence-filter").addEventListener("change", renderClauses);
byId("back-to-clauses").addEventListener("click", () => {
  const selection = byId("clause-rows").querySelector('[aria-pressed="true"]');
  (selection ?? byId("evidence-filter")).focus();
});
byId("export").addEventListener("click", downloadRegister);
expandSource.addEventListener("click", () => {
  fullParagraph = !fullParagraph;
  renderSource(selectedClause);
});

switchQueue("session");
