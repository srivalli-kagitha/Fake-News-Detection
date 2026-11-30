import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { analyzeImage, errorMessage } from "../api.js";
import Dropzone from "../components/Dropzone.jsx";
import ImageReport from "../components/ImageReport.jsx";
import { EmptyReport, ErrorNote, PageHeader, ReportActions, Switch, Working } from "../components/ui.jsx";
import { firstArrival, isCurrentRun, startRun, useKept } from "../lib/store.js";

export default function ImageCheck() {
  const location = useLocation();
  const [file, setFile] = useKept("image.file", null);
  const [preview, setPreview] = useState("");
  const [explain, setExplain] = useKept("image.explain", true);
  const [result, setResult] = useKept("image.result", null);
  const [startedAt, setStartedAt] = useKept("image.startedAt", 0);
  const [loading, setLoading] = useKept("image.loading", false);
  const [error, setError] = useKept("image.error", "");
  const report = useRef(null);

  useEffect(() => {
    if (!file) return setPreview(result?.thumbnail || ""); // reopened from History or after a refresh
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file, result?.thumbnail]);

  async function run(input = file) {
    const runId = startRun("image");
    const current = () => isCurrentRun("image", runId);
    setLoading(true);
    setStartedAt(Date.now());
    setError("");
    setResult(null);
    try {
      const data = await analyzeImage(input, explain);
      if (!current()) return;
      setResult(data);
      if (window.innerWidth < 1024) report.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      if (current()) setError(errorMessage(err));
    } finally {
      if (current()) setLoading(false);
    }
  }

  useEffect(() => {
    if (location.state?.run && location.state?.file && firstArrival(location.key)) {
      setFile(location.state.file);
      run(location.state.file);
      window.history.replaceState({}, "");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div>
      <PageHeader title="Is this image real?">
        Find out whether an image is a real photo or was generated or edited by AI, and see which parts of it the model
        looked at.
      </PageHeader>

      <div className="print-full grid items-start gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <form
          className="no-print panel space-y-5 p-5 lg:sticky lg:top-8"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <Dropzone
            accept="image/*"
            onFiles={(files) => {
              const f = files.find((x) => x.type.startsWith("image/"));
              if (f && !loading) { // replacing the image mid-check would show the old image's verdict
                setFile(f);
                setResult(null);
                setError("");
              }
            }}
          >
            {preview ? (
              <div className="p-3">
                <img src={preview} alt="Selected image" className="mx-auto max-h-80 rounded-lg object-contain" />
                <p className="t-small mt-3 truncate text-center text-graphite">
                  {file?.name || result?.filename}. Click or drop to {file ? "replace" : "check another image"}.
                </p>
              </div>
            ) : (
              <div className="px-6 py-14 text-center">
                <p className="font-medium">Drop an image here</p>
                <p className="t-small mt-1 text-graphite">or click to choose a JPG, PNG or WEBP file, up to 15 MB</p>
              </div>
            )}
          </Dropzone>
          <Switch checked={explain} onChange={setExplain} label="Show where the model looked" hint="Grad-CAM heatmap." />
          <button className="btn w-full" disabled={!file || loading}>
            {loading ? "Checking…" : "Check this image"}
          </button>
        </form>

        <section ref={report} aria-label="Report" className="min-w-0 space-y-6 scroll-mt-28">
          {loading && (
            <Working
              startedAt={startedAt}
              label="Checking the image"
              steps={[
                [0, "Preparing the image"],
                [1, "Two AI-image detectors are looking at it"],
                ...(explain ? [[3, "Drawing the heatmap of where the model looked"]] : []),
              ]}
            />
          )}
          <ErrorNote message={error} />
          {!loading && !error && !result && (
            <EmptyReport
              title="Your report will appear here"
              points={[
                "Real photo or AI-generated, with the model's confidence",
                "A heatmap you can slide over the image to see where the model looked",
              ]}
            />
          )}
          {result && (
            <>
              <ImageReport
                result={result}
                actions={
                  <ReportActions
                    onReset={() => {
                      setResult(null);
                      setFile(null);
                    }}
                  />
                }
              />
              <p className="t-small max-w-[62ch] text-graphite">
                Trained on CIFAKE, which uses Stable Diffusion images. Images from other generators, or heavily compressed
                photos, can be misjudged.
              </p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
