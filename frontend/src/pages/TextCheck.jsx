import { useEffect, useMemo, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { analyzeImage, analyzeImageUrl, analyzeText, errorMessage, explainText } from "../api.js";
import { ClaimsList, ClaimsSummary } from "../components/ClaimsReport.jsx";
import ImageReport from "../components/ImageReport.jsx";
import MarkedText, { TopWords, tokensFromText } from "../components/MarkedText.jsx";
import { EmptyReport, ErrorNote, LanguagePicker, PageHeader, ReportActions, Switch, Working } from "../components/ui.jsx";
import VerdictScale from "../components/VerdictScale.jsx";
import { SAMPLES } from "../lib/samples.js";
import { MAX_IMAGES, imagesFrom, mergeImages, releaseImages } from "../lib/pastedImages.js";
import { firstArrival, isCurrentRun, setKept, startRun, useKept } from "../lib/store.js";
import { pct, summaryVerdict, textVerdict } from "../lib/verdicts.js";

const CHECK_STEPS = [
  [0, "Reading the text and finding the factual claims"],
  [1, "The AI is writing search queries for each claim"],
  [2, "Searching Wikipedia, news, fact-checks and the web"],
  [5, "The AI is reading the evidence and deciding"],
  [9, "Writing the report"],
];

// Inline note while the word highlights are computed; the rest of the report is already readable.
function ExplainProgress() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="examine mb-5 flex items-center justify-between gap-4 rounded-[10px] border border-rule-soft bg-paper px-4 py-3" role="status">
      <span className="t-small">
        <span className="font-semibold">Highlighting the words behind the verdict</span>
        <span className="text-graphite">. The model re-reads the article with each word removed once.</span>
      </span>
      <span className="t-small flex-none text-graphite">{seconds}s</span>
    </div>
  );
}

// One pasted image in the form: thumbnail with a remove button.
function ImageChip({ item, onRemove }) {
  return (
    <li className="relative h-20 w-20 flex-none overflow-hidden rounded-lg border border-rule-soft bg-paper">
      <img src={item.src} alt={item.name} className="h-full w-full object-cover" referrerPolicy="no-referrer" />
      <button
        type="button"
        onClick={onRemove}
        className="absolute right-1 top-1 grid h-6 w-6 place-items-center rounded-full bg-ink/70 text-sm leading-none text-paper"
        aria-label={`Remove ${item.name}`}
      >
        ×
      </button>
    </li>
  );
}

// Report for one pasted image: still checking, failed, or verdict and heatmap.
function PastedImageReport({ item, state }) {
  const preview = state?.result?.thumbnail || item?.src;
  return (
    <div className="sheet p-6">
      <div className="mb-5 flex items-center gap-4">
        {preview && <img src={preview} alt="" className="h-16 w-16 flex-none rounded-lg object-cover" referrerPolicy="no-referrer" />}
        <p className="min-w-0 truncate font-medium">{state?.result?.filename || item?.name || "Image"}</p>
      </div>
      {!state || state.status === "checking" ? (
        <p className="t-small text-graphite" role="status">
          {state ? "Two AI-image detectors are looking at it…" : "Waiting for its turn…"}
        </p>
      ) : state.status === "error" ? (
        <p className="t-small text-fake">Couldn't check this image: {state.error}</p>
      ) : (
        <ImageReport result={state.result} compact />
      )}
    </div>
  );
}


export default function TextCheck() {
  const location = useLocation();
  const [text, setText] = useKept("text.input", "");
  const [language, setLanguage] = useKept("text.language", "auto");
  const [explain, setExplain] = useKept("text.explain", true);
  const [verify, setVerify] = useKept("text.verify", true);
  const [result, setResult] = useKept("text.result", null);
  const [startedAt, setStartedAt] = useKept("text.startedAt", 0);
  const [loading, setLoading] = useKept("text.loading", false);
  const [error, setError] = useKept("text.error", "");
  const [activeClaim, setActiveClaim] = useState(null);
  const [explaining, setExplaining] = useKept("text.explaining", false);
  const [explainError, setExplainError] = useKept("text.explainError", "");
  const [images, setImages] = useKept("text.images", []);
  const [imageChecks, setImageChecks] = useKept("text.imageChecks", null); // {items, states: {key: state}}
  const report = useRef(null);
  const fileInput = useRef(null);
  const textOk = text.trim().length >= 10;
  // explaining too: a second check while the highlights of the first are computed would mix them up
  const imagesRunning = imageChecks?.items.some((i) => !imageChecks.states[i.key] || imageChecks.states[i.key].status === "checking");
  const busy = loading || explaining || imagesRunning;

  function addImages(added) {
    if (added.length) setImages((cur) => mergeImages(cur || [], added));
  }

  // Images are checked one after another (the detector is heavy) while the text check runs.
  async function checkImages(items, runId) {
    setImageChecks({ items, states: {}, runId });
    const update = (key, state) =>
      setKept("text.imageChecks", (cur) =>
        cur?.runId === runId ? { ...cur, states: { ...cur.states, [key]: state } } : cur
      );
    for (const item of items) {
      if (!isCurrentRun("text", runId)) return; // a newer check, or a report opened from History
      update(item.key, { status: "checking" });
      try {
        const result = item.file ? await analyzeImage(item.file, explain) : await analyzeImageUrl(item.url, explain);
        update(item.key, { status: "done", result });
      } catch (err) {
        update(item.key, { status: "error", error: errorMessage(err) });
      }
    }
  }

  async function run(input = text) {
    const runId = startRun("text");
    const current = () => isCurrentRun("text", runId);
    setError("");
    if (images.length) checkImages(images, runId);
    else setImageChecks(null);
    if (input.trim().length < 10) {
      setResult(null); // images only
      return;
    }
    setLoading(true);
    setStartedAt(Date.now());
    setError("");
    setExplainError("");
    setResult(null);
    let data;
    try {
      // Step 1: verdict and claim evidence (fast). The word highlights need ~200 model runs, so they come after.
      data = await analyzeText({ text: input, language, explain: false, verify_claims: verify });
      if (!current()) return;
      setResult({ ...data, checkedText: input });
      if (window.innerWidth < 1024) report.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      if (current()) setError(errorMessage(err));
      return;
    } finally {
      if (current()) setLoading(false);
    }
    // Step 2: word highlights, filled into the report when ready.
    if (explain && data.classification) {
      setExplaining(true);
      try {
        const explanation = await explainText({ text: input, language: data.language, record_id: data.id });
        if (!current()) return;
        setResult((r) =>
          r && r.checkedText === input ? { ...r, classification: { ...r.classification, explanation } } : r
        );
      } catch (err) {
        if (current()) setExplainError(errorMessage(err));
      } finally {
        if (current()) setExplaining(false);
      }
    }
  }

  // Arriving from the Start page with text: check it straight away.
  useEffect(() => {
    if (location.state?.run && location.state?.text && firstArrival(location.key)) {
      setText(location.state.text);
      run(location.state.text);
      window.history.replaceState({}, "");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const c = result?.classification;
  const v = result?.verification;
  const overall = result?.overall;
  const tokens = useMemo(
    () =>
      c?.explanation?.tokens || (result?.checkedText && (v || explaining) ? tokensFromText(result.checkedText) : null),
    [c, v, result, explaining]
  );

  const reset = () => {
    setResult(null);
    setText("");
    setError("");
    releaseImages(images);
    setImages([]);
    setImageChecks(null);
  };

  return (
    <div>
      <PageHeader title="Is this news real?">
        Paste an article or headline in English or Telugu, with its images if it has any. You get a verdict, the words
        that led to it, and each claim checked against evidence.
      </PageHeader>

      <div className="print-full grid items-start gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <form
          className="no-print panel space-y-5 p-5 lg:sticky lg:top-8"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <div>
            <label htmlFor="news-text" className="t-h3 mb-2 block">
              News text
            </label>
            <textarea
              id="news-text"
              className="field field-sheet min-h-64"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && (textOk || images.length) && !busy) run();
              }}
              onPaste={(e) => {
                const found = imagesFrom(e.clipboardData);
                addImages(found);
                // Only an image on the clipboard: nothing to insert as text.
                if (found.length && !e.clipboardData.getData("text/plain")) e.preventDefault();
              }}
              onDrop={(e) => {
                const found = imagesFrom(e.dataTransfer);
                if (found.length) {
                  e.preventDefault();
                  addImages(found);
                }
              }}
              placeholder="Paste a headline or the full article, with its images…"
            />
            {images.length > 0 && (
              <ul className="mt-3 flex flex-wrap gap-2" aria-label="Pasted images">
                {images.map((item) => (
                  <ImageChip
                    key={item.key}
                    item={item}
                    onRemove={() => {
                      releaseImages([item]);
                      setImages((cur) => cur.filter((i) => i.key !== item.key));
                    }}
                  />
                ))}
              </ul>
            )}
            <p className="t-small mt-2 text-graphite">
              Images pasted or dropped with the text are checked for AI generation too (up to {MAX_IMAGES}).{" "}
              {images.length < MAX_IMAGES && (
                <button type="button" className="link" onClick={() => fileInput.current?.click()}>
                  Add images
                </button>
              )}
            </p>
            <input
              ref={fileInput}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                addImages(imagesFrom(e.target));
                e.target.value = "";
              }}
            />
            <p className="t-small mt-2 text-graphite">
              Examples:{" "}
              <button type="button" className="link" onClick={() => setText(SAMPLES.enFake)}>
                rumour
              </button>
              ,{" "}
              <button type="button" className="link" onClick={() => setText(SAMPLES.enReal)}>
                news report
              </button>
              ,{" "}
              <button type="button" className="link" onClick={() => setText(SAMPLES.te)}>
                Telugu
              </button>
            </p>
          </div>
          <div>
            <p className="mb-2 text-sm font-medium">Language</p>
            <LanguagePicker value={language} onChange={setLanguage} />
          </div>
          <div className="space-y-3">
            <Switch checked={explain} onChange={setExplain} label="Highlight the words behind the verdict" hint="Shown a little after the verdict." />
            <Switch checked={verify} onChange={setVerify} label="Check claims against evidence" />
          </div>
          <button className="btn w-full" disabled={busy || (!textOk && !images.length)}>
            {busy
              ? "Checking…"
              : textOk
                ? images.length
                  ? `Check the text and ${images.length === 1 ? "image" : `${images.length} images`}`
                  : "Check this text"
                : images.length
                  ? `Check the ${images.length === 1 ? "image" : `${images.length} images`}`
                  : "Check this text"}
          </button>
        </form>

        <section ref={report} aria-label="Report" className="min-w-0 space-y-6 scroll-mt-28">
          {loading && (
            <Working
              startedAt={startedAt}
              label="Checking the text"
              steps={verify ? CHECK_STEPS : [[0, "Reading the text with the writing-style model"]]}
            />
          )}
          <ErrorNote message={error} />

          {!loading && !error && !result && !imageChecks && (
            <EmptyReport
              title="Your report will appear here"
              points={[
                "A fake or real verdict with the model's confidence",
                "The article with influential words highlighted",
                "Each claim marked supported, contradicted or no evidence found, and underlined in the article",
              ]}
            />
          )}

          {result && (
            <>
              <div className="sheet p-6">
                {overall?.verdict === "Unverified" ? (
                  <div>
                    <p className="t-verdict text-graphite">Can't verify</p>
                    <p className="mt-3 max-w-prose">
                      We found no evidence that confirms or contradicts{" "}
                      {v.claims.length === 1 ? "the claim" : `any of the ${v.claims.length} claims`} in this text, so
                      TruthLens cannot say whether it is true or false.
                    </p>
                    {overall.style_fake_probability !== null && overall.style_fake_probability !== undefined && (
                      <p className="t-small mt-3 text-graphite">
                        Writing-style signal only: the text model rates the wording{" "}
                        {pct(overall.style_fake_probability)} like fake news. This is about how it is written, not
                        whether it is true.
                      </p>
                    )}
                  </div>
                ) : overall ? (
                  <VerdictScale
                    verdict={textVerdict(overall.verdict)}
                    fakeProbability={overall.fake_risk}
                    confidence={Math.max(overall.fake_risk, 1 - overall.fake_risk)}
                    note={
                      overall.based_on.length > 1
                        ? `Combines the text model (${textVerdict(c.label).title.toLowerCase()}, ${pct(c.confidence)}) with the claim evidence (${summaryVerdict(v.summary.verdict).title.toLowerCase()}).${v.method === "llm" ? ` Claims checked by an LLM (${v.model}) against live evidence.` : ""}`
                        : overall.based_on[0] === "classifier"
                          ? "Based on the text model only."
                          : "Based on the claim evidence only."
                    }
                  />
                ) : c ? (
                  <VerdictScale verdict={textVerdict(c.label)} fakeProbability={c.fake_probability} confidence={c.confidence} />
                ) : (
                  <div>
                    <p className="t-verdict text-graphite">Not enough evidence</p>
                    <p className="mt-2 text-graphite">
                      None of the claims could be confirmed or contradicted, and the text model is not available.
                    </p>
                  </div>
                )}
                <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
                  <p className="t-small text-graphite">Language: {result.language === "te" ? "Telugu" : "English"}</p>
                  <ReportActions onReset={reset} />
                </div>
              </div>

              {result.classifier_error && (
                <ErrorNote title="Text model not available" message={`${result.classifier_error} This report uses the claim evidence only.`} />
              )}

              {tokens && (
                <div className="sheet p-6">
                  <h2 className="t-h2">{c?.explanation || explaining ? "Why the model decided this" : "The article"}</h2>
                  <p className="t-small mt-1 mb-5 max-w-[62ch] text-graphite">
                    {c?.explanation || explaining
                      ? c?.explanation?.method === "LIME"
                        ? "Explained with LIME, which hides random groups of words and measures how the verdict changes."
                        : "Each word was removed once to see how much the verdict changes (occlusion): stronger colour, bigger change."
                      : "Claims found in the text are underlined by what the evidence says."}
                    {v?.claims.length > 0 && " Hover a claim below to find it here."}
                  </p>
                  {explaining && <ExplainProgress />}
                  {explainError && <p className="t-small mb-4 text-fake">Couldn't highlight the words: {explainError}</p>}
                  <MarkedText tokens={tokens} claims={v?.claims || []} activeClaim={activeClaim} />
                  {c?.explanation?.top_words?.length > 0 && (
                    <div className="mt-8 border-t border-rule-soft pt-5">
                      <h3 className="t-h3 mb-3">Most influential words</h3>
                      <TopWords words={c.explanation.top_words} />
                    </div>
                  )}
                </div>
              )}

              {v && (
                <div className="sheet p-6">
                  <h2 className="t-h2 mb-5">Claims checked against evidence</h2>
                  <ClaimsSummary summary={v.summary} />
                  <div className="mt-4">
                    <ClaimsList claims={v.claims} onActiveChange={setActiveClaim} />
                  </div>
                </div>
              )}
            </>
          )}

          {imageChecks?.items.length > 0 && (
            <div className="space-y-4">
              <h2 className="t-h2">{imageChecks.items.length === 1 ? "The image" : "The images"} in the post</h2>
              {imageChecks.items.map((item) => (
                <PastedImageReport key={item.key} item={item} state={imageChecks.states[item.key]} />
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
