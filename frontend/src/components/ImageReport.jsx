import CompareSlider from "./CompareSlider.jsx";
import VerdictScale from "./VerdictScale.jsx";
import { imageVerdict } from "../lib/verdicts.js";

// Verdict and Grad-CAM heatmap of one checked image (Image page, and images pasted with news text).
export default function ImageReport({ result, actions, compact = false }) {
  return (
    <>
      <div className={compact ? "" : "sheet p-6"}>
        <VerdictScale
          verdict={imageVerdict(result.label)}
          fakeProbability={result.fake_probability}
          confidence={result.confidence}
          leftLabel="Real photo"
          rightLabel="AI-generated"
        />
        {result.detectors?.modern !== undefined && (
          <p className="t-small mt-4 text-graphite">
            Average of two detectors. Chance it is AI-generated: our CLIP model{" "}
            {Math.round(result.detectors.clip_cifake * 100)}%, modern-image detector{" "}
            {Math.round(result.detectors.modern * 100)}%.
          </p>
        )}
        {actions && <div className="mt-5 flex justify-end">{actions}</div>}
      </div>
      {result.explanation && (
        <div className={compact ? "mt-5" : "sheet p-6"}>
          <h2 className={compact ? "t-h3" : "t-h2"}>Where the model looked</h2>
          <p className="t-small mt-1 mb-5 max-w-[62ch] text-graphite">
            Drag across the image. Warm areas influenced the “
            {imageVerdict(result.explanation.explained_label).title.toLowerCase()}” decision most. The image is cropped
            to the 224 × 224 square the model sees.
          </p>
          <div className="mx-auto max-w-md">
            <CompareSlider before={result.explanation.original} after={result.explanation.overlay} label="Heatmap" />
          </div>
        </div>
      )}
    </>
  );
}
