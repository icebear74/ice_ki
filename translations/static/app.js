const sourceLanguage = document.querySelector("#sourceLanguage");
const targetLanguage = document.querySelector("#targetLanguage");
const systemPrompt = document.querySelector("#systemPrompt");
const sourceText = document.querySelector("#sourceText");
const translatedText = document.querySelector("#translatedText");
const translateButton = document.querySelector("#translateButton");
const translateButtonText = document.querySelector("#translateButtonText");
const copyButton = document.querySelector("#copyTranslation");
const status = document.querySelector("#modelStatus");
const statusText = document.querySelector("#modelStatusText");
const message = document.querySelector("#message");
const characterCount = document.querySelector("#characterCount");
const refreshPromptsButton = document.querySelector("#refreshPrompts");
const progressWrap = document.querySelector("#progressWrap");
const progressLabel = document.querySelector("#progressLabel");
const progressPercent = document.querySelector("#progressPercent");
const translationProgress = document.querySelector("#translationProgress");
const chunkChars = document.querySelector("#chunkChars");
const cancelButton = document.querySelector("#cancelButton");
const followTranslation = document.querySelector("#followTranslation");
const followMode = document.querySelector("#followMode");
const sourcePreview = document.querySelector("#sourcePreview");
const editSource = document.querySelector("#editSource");

let modelReady = false;
let translating = false;
let activeJobId = null;
let cancelRequested = false;
let currentPartialStart = 0;
let syncingScroll = false;
let coveredFraction = 1;
let chunkLengths = [];
let currentChunk = 0;
let sourceLength = 0;
let sourceCharacters = [];
let currentOutputChars = 0;
let completedOutputChars = 0;
let completedSourceChars = 0;
let previewActive = false;
let followFrame = null;

function sourceScroller() {
  return previewActive ? sourcePreview : sourceText;
}

function estimatedCurrentSourceLength() {
  const activeLength = chunkLengths[currentChunk] || 0;
  const ratio = completedSourceChars > 0 && completedOutputChars > 0
    ? completedOutputChars / completedSourceChars
    : 1;
  return Math.min(activeLength * 0.95, currentOutputChars / ratio);
}

function renderSource(completed, active) {
  const top = sourcePreview.scrollTop;
  const completedLength = chunkLengths.slice(0, completed).reduce((a, b) => a + b, 0);
  const activeLength = active ? (chunkLengths[completed] || 0) : 0;
  const estimatedLength = activeLength
    ? Math.min(activeLength - 1, Math.floor(estimatedCurrentSourceLength()))
    : 0;
  const done = document.createElement("span");
  done.className = "completed";
  done.textContent = sourceCharacters.slice(0, completedLength).join("");
  const estimated = document.createElement("span");
  estimated.className = "estimated";
  estimated.title = "Geschätzter Fortschritt im aktuellen Abschnitt";
  estimated.textContent = sourceCharacters.slice(completedLength, completedLength + estimatedLength).join("");
  const marker = document.createElement("span");
  marker.className = "source-marker";
  marker.textContent = "\u200b";
  const current = document.createElement("span");
  current.className = "active";
  current.textContent = sourceCharacters.slice(completedLength + estimatedLength, completedLength + activeLength).join("");
  const remaining = document.createTextNode(sourceCharacters.slice(completedLength + activeLength).join(""));
  sourcePreview.replaceChildren(done, estimated, marker, current, remaining);
  sourcePreview.scrollTop = top;
}

function updateProgress(active) {
  const completed = chunkLengths.slice(0, currentChunk).reduce((a, b) => a + b, 0);
  const activeLength = chunkLengths[currentChunk] || 0;
  const estimate = active && activeLength
    ? estimatedCurrentSourceLength() : 0;
  const percent = sourceLength ? Math.min(100, (completed + estimate) / sourceLength * 100) : 0;
  translationProgress.value = percent;
  progressPercent.textContent = `${estimate ? "ca. " : ""}${percent.toFixed(1).replace(".", ",")} %`;
  translationProgress.setAttribute("aria-valuetext", estimate
    ? `Geschätzt ${percent.toFixed(1)} Prozent; abgeschlossene Abschnitte exakt`
    : `${percent.toFixed(1)} Prozent abgeschlossene Abschnitte`);
}

editSource.addEventListener("click", () => {
  if (translating) return;
  previewActive = false;
  sourcePreview.hidden = true;
  sourceText.hidden = false;
  editSource.hidden = true;
  sourceText.focus();
});

function syncScroll(from, to) {
  if (syncingScroll || (translating && followTranslation.checked)) return;
  const fromRange = from.scrollHeight - from.clientHeight;
  const toRange = to.scrollHeight - to.clientHeight;
  if (fromRange <= 0 || toRange <= 0) return;
  syncingScroll = true;
  const fraction = from.scrollTop / fromRange;
  const mapped = from === sourceScroller()
    ? fraction / coveredFraction
    : fraction * coveredFraction;
  to.scrollTop = Math.max(0, Math.min(1, mapped)) * toRange;
  requestAnimationFrame(() => { syncingScroll = false; });
}

sourceText.addEventListener("scroll", () => syncScroll(sourceText, translatedText));
sourcePreview.addEventListener("scroll", () => syncScroll(sourcePreview, translatedText));
translatedText.addEventListener("scroll", () => syncScroll(translatedText, sourceScroller()));

function updateTranslation(text) {
  const shouldFollow = translating && followTranslation.checked && text;
  const top = translatedText.scrollTop;
  const left = translatedText.scrollLeft;
  const previous = translatedText.value;
  if (text.startsWith(previous)) {
    translatedText.setRangeText(text.slice(previous.length), previous.length, previous.length, "preserve");
  } else {
    let unchanged = 0;
    while (unchanged < previous.length && unchanged < text.length && previous[unchanged] === text[unchanged]) {
      unchanged++;
    }
    translatedText.setRangeText(text.slice(unchanged), unchanged, previous.length, "preserve");
  }
  translatedText.scrollLeft = left;
  if (shouldFollow) {
    scheduleFollow();
  } else {
    translatedText.scrollTop = top;
  }
}

function stopFollowing() {
  if (translating && followTranslation.checked) {
    followTranslation.checked = false;
  }
}

for (const element of [sourcePreview, translatedText]) {
  element.addEventListener("wheel", stopFollowing, { passive: true });
  element.addEventListener("touchstart", stopFollowing, { passive: true });
  element.addEventListener("pointerdown", stopFollowing);
  element.addEventListener("keydown", (event) => {
    if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(event.key)) {
      stopFollowing();
    }
  });
}

function scheduleFollow() {
  if (followFrame !== null) return;
  followFrame = requestAnimationFrame(() => {
    followFrame = null;
    if (translating && followTranslation.checked && translatedText.value) {
      followLatest();
    }
  });
}

function followLatest() {
  syncingScroll = true;
  translatedText.scrollTop = translatedText.scrollHeight;
  const current = sourcePreview.querySelector(".source-marker");
  if (current) {
    const top = current.getBoundingClientRect().top - sourcePreview.getBoundingClientRect().top + sourcePreview.scrollTop;
    const lineHeight = parseFloat(getComputedStyle(sourcePreview).lineHeight);
    if (top < sourcePreview.scrollTop || top >= sourcePreview.scrollTop + sourcePreview.clientHeight - lineHeight * 2) {
      const step = followMode.value === "page"
        ? sourcePreview.clientHeight - lineHeight * 2
        : lineHeight * Number(followMode.value);
      sourcePreview.scrollTop = top < sourcePreview.scrollTop ? top : sourcePreview.scrollTop + step;
    }
  }
  requestAnimationFrame(() => { syncingScroll = false; });
}

followTranslation.addEventListener("change", () => {
  if (translating && followTranslation.checked && translatedText.value) {
    scheduleFollow();
  }
});

async function requestCancellation() {
  if (!activeJobId) return;
  try {
    const response = await fetch(`/api/translate/${encodeURIComponent(activeJobId)}/cancel`, {
      method: "POST",
    });
    if (!response.ok && response.status !== 404) {
      const payload = await response.json();
      throw new Error(typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail));
    }
  } catch (error) {
    cancelRequested = false;
    cancelButton.disabled = false;
    setMessage(`Abbruch konnte nicht angefordert werden: ${error.message}`, true);
  }
}

cancelButton.addEventListener("click", () => {
  if (!translating || cancelRequested) return;
  cancelRequested = true;
  cancelButton.disabled = true;
  setMessage("Abbruch angefordert – der laufende Modellschritt wird beendet.");
  requestCancellation();
});

async function requestJson(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

async function refreshPrompts() {
  const previous = systemPrompt.value;
  const config = await requestJson("/api/config");
  systemPrompt.replaceChildren();
  for (const prompt of config.prompts) {
    const option = document.createElement("option");
    option.value = prompt.id;
    option.textContent = prompt.name;
    systemPrompt.append(option);
  }
  if (config.prompts.some((prompt) => prompt.id === previous)) {
    systemPrompt.value = previous;
  }
}

async function refreshStatus() {
  try {
    const current = await requestJson("/api/status");
    modelReady = current.loaded;
    status.className = `status ${current.state}`;
    statusText.textContent = current.loaded
      ? `Bereit · ${current.model}`
      : current.state === "error"
        ? "Modell konnte nicht geladen werden"
        : ({
            starting: "Modellstart …",
            imports: "Bibliotheken werden geladen …",
            tokenizer: "Tokenizer wird geladen …",
            model: "Modell wird heruntergeladen / geladen …",
          }[current.phase] || "Modell lädt …");
    if (current.error) message.textContent = current.error;
  } catch (error) {
    status.className = "status error";
    statusText.textContent = "Server nicht erreichbar";
    modelReady = false;
  }
  updateControls();
}

function updateControls() {
  translateButton.disabled = !modelReady || translating || !sourceText.value.trim();
  copyButton.disabled = !translatedText.value;
  document.querySelector("#swapLanguages").disabled = sourceLanguage.value === "auto";
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

sourceText.addEventListener("input", () => {
  characterCount.textContent = `${sourceText.value.length.toLocaleString("de-DE")} / 100.000`;
  updateControls();
});

document.querySelector("#swapLanguages").addEventListener("click", () => {
  const previousSource = sourceLanguage.value;
  sourceLanguage.value = targetLanguage.value;
  targetLanguage.value = previousSource;
  updateControls();
});

sourceLanguage.addEventListener("change", updateControls);
targetLanguage.addEventListener("change", updateControls);

translateButton.addEventListener("click", async () => {
  if (!sourceText.value.trim()) return;
  translating = true;
  activeJobId = null;
  cancelRequested = false;
  cancelButton.hidden = false;
  cancelButton.disabled = false;
  updateTranslation("");
  currentPartialStart = 0;
  coveredFraction = 1;
  chunkLengths = [];
  currentChunk = 0;
  sourceCharacters = Array.from(sourceText.value.trim());
  sourceLength = sourceCharacters.length;
  currentOutputChars = 0;
  completedOutputChars = 0;
  completedSourceChars = 0;
  previewActive = true;
  sourceText.hidden = true;
  sourcePreview.hidden = false;
  editSource.hidden = false;
  editSource.disabled = true;
  sourcePreview.textContent = sourceCharacters.join("");
  sourcePreview.scrollTop = 0;
  progressWrap.hidden = false;
  translationProgress.value = 0;
  progressLabel.textContent = "Übersetzung wird vorbereitet …";
  progressPercent.textContent = "0 %";
  translateButtonText.textContent = "Übersetze …";
  setMessage("Text wird abschnittsweise verarbeitet. Das kann bei langen Texten etwas dauern.");
  updateControls();
  try {
    const response = await fetch("/api/translate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: sourceText.value,
        source_language: sourceLanguage.value,
        target_language: targetLanguage.value,
        system_prompt_id: systemPrompt.value,
        chunk_chars: Number(chunkChars.value),
      }),
    });
    if (!response.ok) {
      const payload = await response.json();
      throw new Error(typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail));
    }
    if (!response.body) throw new Error("Der Browser unterstützt keine Streaming-Antworten.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finished = false;
    let outputTokens = 0;
    let generationSeconds = 0;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "start") {
          activeJobId = event.job_id;
          chunkLengths = event.chunk_lengths;
          renderSource(0, true);
          updateProgress(false);
          if (cancelRequested) requestCancellation();
          progressLabel.textContent = `Abschnitt 1 von ${event.total} wird bearbeitet …`;
        } else if (event.type === "partial") {
          currentOutputChars += Array.from(event.text).length;
          renderSource(currentChunk, true);
          const completedLength = chunkLengths.slice(0, currentChunk).reduce((a, b) => a + b, 0);
          coveredFraction = Math.min(1, (completedLength + estimatedCurrentSourceLength()) / sourceLength);
          updateProgress(true);
          updateTranslation(translatedText.value + event.text);
          updateControls();
        } else if (event.type === "chunk") {
          completedSourceChars += chunkLengths[currentChunk] || 0;
          completedOutputChars += Array.from(event.translation).length;
          currentChunk = event.completed;
          currentOutputChars = 0;
          renderSource(currentChunk, currentChunk < chunkLengths.length);
          coveredFraction = Math.min(1, chunkLengths.slice(0, currentChunk).reduce((a, b) => a + b, 0) / sourceLength);
          updateTranslation(translatedText.value.slice(0, currentPartialStart) + event.translation);
          currentPartialStart = translatedText.value.length;
          outputTokens += event.output_tokens;
          generationSeconds += event.elapsed_seconds;
          const speed = generationSeconds > 0 ? (outputTokens / generationSeconds).toFixed(1) : "–";
          setMessage(`Durchschnitt: ${speed} Ausgabe-Tokens/s · ohne Wartezeit auf andere Anfragen`);
          updateControls();
          updateProgress(false);
          progressLabel.textContent = event.completed === event.total
            ? `${event.completed} von ${event.total} Abschnitten fertig`
            : `${event.completed} von ${event.total} Abschnitten fertig · Abschnitt ${event.completed + 1} wird bearbeitet …`;
        } else if (event.type === "error") {
          throw new Error(`${event.detail} Bereits übersetzte Abschnitte bleiben sichtbar.`);
        } else if (event.type === "truncated") {
          updateTranslation(translatedText.value.slice(0, currentPartialStart) + event.translation);
          updateControls();
          throw new Error(event.detail);
        } else if (event.type === "cancelled") {
          renderSource(currentChunk, false);
          updateProgress(false);
          updateTranslation(translatedText.value.slice(0, currentPartialStart));
          finished = true;
          progressLabel.textContent = "Übersetzung abgebrochen";
          setMessage("Abgebrochen. Bereits fertige Abschnitte bleiben erhalten.");
        } else if (event.type === "done") {
          finished = true;
          const speed = generationSeconds > 0 ? (outputTokens / generationSeconds).toFixed(1) : "–";
          setMessage(`Fertig · ${event.total} Abschnitt${event.total === 1 ? "" : "e"} · ${event.elapsed_seconds} s · ${speed} Ausgabe-Tokens/s`);
        }
      }
      if (done) break;
    }
    if (!finished || buffer.trim()) throw new Error("Die Verbindung wurde vor Abschluss der Übersetzung unterbrochen. Bereits übersetzte Abschnitte bleiben sichtbar.");
  } catch (error) {
    renderSource(currentChunk, false);
    updateProgress(false);
    setMessage(error.message, true);
  } finally {
    if (followTranslation.checked && translatedText.value) {
      followLatest();
    }
    translating = false;
    editSource.disabled = false;
    activeJobId = null;
    cancelButton.hidden = true;
    cancelButton.disabled = false;
    translateButtonText.textContent = "Übersetzen";
    updateControls();
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(translatedText.value);
    setMessage("Übersetzung in die Zwischenablage kopiert.");
  } catch (error) {
    setMessage(`Kopieren fehlgeschlagen: ${error.message}`, true);
  }
});

refreshPromptsButton.addEventListener("click", async () => {
  try {
    await refreshPrompts();
    setMessage("Systemprompts aktualisiert.");
  } catch (error) {
    setMessage(`Systemprompts konnten nicht geladen werden: ${error.message}`, true);
  }
});

async function initialize() {
  try {
    await refreshPrompts();
  } catch (error) {
    setMessage(`Systemprompts konnten nicht geladen werden: ${error.message}`, true);
  }
  await refreshStatus();
  window.setInterval(async () => {
    await refreshStatus();
    try {
      await refreshPrompts();
    } catch (error) {
      setMessage(`Systemprompts konnten nicht aktualisiert werden: ${error.message}`, true);
    }
  }, 15_000);
}

initialize();
