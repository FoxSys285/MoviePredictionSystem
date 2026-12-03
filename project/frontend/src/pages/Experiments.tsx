import { useCallback, useState } from "react";
import { BarChart3, ChevronDown, Layers3, Sparkles } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { PageHero } from "../components/ui";
import { ExperimentDataset } from "../components/ExperimentDataset";
import { ExperimentProtocol } from "../components/ExperimentProtocol";
import { ExperimentResults } from "../components/ExperimentResults";
import { ExperimentRunner } from "../components/ExperimentRunner";
import type { Dataset } from "../lib/api";
import { isSvdMethod, SVD_METHOD_NAMES, type SvdMethod } from "../lib/experiment-comparison";
import { usePreferences } from "../lib/preferences";
import "../experiments.css";

const sections = [
  { id: "baseline", label: "Các mô hình cơ sở", icon: Layers3 },
  { id: "improved", label: "Mô hình cải tiến", icon: Sparkles },
  { id: "evaluation", label: "So sánh và đánh giá kết quả thực nghiệm", icon: BarChart3 },
] as const;

const algorithms = [
  { id: "linear", name: "Linear Regression" },
  { id: "xgboost", name: "XGBoost" },
  { id: "svd", name: "SVD" },
  { id: "ncf", name: "NCF" },
] as const;

const svdImprovementOptions = [
  { id: "svd_plus_plus",
    description: "Bổ sung vector phản hồi ngầm từ tập phim user đã đánh giá trong Train, chuẩn hóa bằng căn bậc hai số phim. Chỉ sự xuất hiện của phim được dùng trong thành phần này; điểm rating vẫn dùng để học mô hình. User mới dùng trung bình chung và bias phim." },
  { id: "svd_plus_plus_genre",
    description: "Thêm trung bình embedding của các thể loại phim vào vector phim. Mỗi embedding được học từ sai số rating trên Train; trọng số alpha được chọn bằng Validation. Phim mới trong lịch sử rating vẫn dùng được embedding thể loại từ metadata." },
] as const;

const improvementStorageKey = "movie-experiment-improvement-method";

function savedImprovementMethod(): SvdMethod {
  try {
    const saved = localStorage.getItem(improvementStorageKey);
    if (isSvdMethod(saved)) return saved;
  } catch { /* The selector also works without browser storage. */ }
  return "svd_plus_plus";
}

type ModelSection = "baseline" | "improved";
type AlgorithmId = typeof algorithms[number]["id"];
type SampleSize = "250k" | "all";
type TestDataSource = "original_split" | "independent_csv";

function ExperimentSampleSizePicker({ id, value, disabled, onChange }: {
  id: string; value: SampleSize; disabled: boolean; onChange: (value: SampleSize) => void;
}) {
  const { t } = usePreferences();

  return <div className="experiment-sample-size">
    <label htmlFor={id}>{t("Số mẫu dữ liệu")}</label>
    <div className="experiment-sample-select">
      <select id={id} value={value} disabled={disabled}
        onChange={(event) => onChange(event.target.value as SampleSize)}>
        <option value="250k">{t("250k mẫu")}</option>
        <option value="all">{t("25m mẫu (tất cả)")}</option>
      </select>
      <ChevronDown size={19} aria-hidden="true" />
    </div>
  </div>;
}

export function Experiments({ dataset, datasetLoading }: { dataset: Dataset | null; datasetLoading: boolean }) {
  const { t } = usePreferences();
  const [searchParams] = useSearchParams();
  const selected = sections.find((section) => section.id === searchParams.get("section")) ?? sections[0];
  const [baselineAlgorithms, setBaselineAlgorithms] = useState<AlgorithmId[]>([]);
  const [improvementMethod, setImprovementMethod] = useState(savedImprovementMethod);
  const [baselineSampleSize, setBaselineSampleSize] = useState<SampleSize>("250k");
  const [improvedSampleSize, setImprovedSampleSize] = useState<SampleSize>("250k");
  const [baselineTestSource, setBaselineTestSource] = useState<TestDataSource>("original_split");
  const [baselineTestFile, setBaselineTestFile] = useState<File | null>(null);
  const modelSection = selected.id === "evaluation" ? null : selected.id;
  const [running, setRunning] = useState<Record<ModelSection, boolean>>({ baseline: false, improved: false });
  const onBusyChange = useCallback((variant: ModelSection, busy: boolean) => {
    setRunning((previous) => previous[variant] === busy ? previous : { ...previous, [variant]: busy });
  }, []);

  function toggleAlgorithm(algorithm: AlgorithmId) {
    setBaselineAlgorithms((current) => current.includes(algorithm)
      ? current.filter((id) => id !== algorithm) : [...current, algorithm]);
  }

  function chooseImprovementMethod(method: SvdMethod) {
    setImprovementMethod(method);
    try { localStorage.setItem(improvementStorageKey, method); } catch { /* Storage is optional. */ }
  }

  return <>
    <PageHero title={t("THỰC NGHIỆM")} subtitle={t("Khu vực thực nghiệm mô hình")} />
    <main id="main" className="container experiments-workspace">
      <aside className="experiments-sidebar" aria-labelledby="experiments-navigation-title">
        <h2 id="experiments-navigation-title">{t("Nội dung thực nghiệm")}</h2>
        <nav aria-label={t("Điều hướng thực nghiệm")}>
          {sections.map(({ id, label, icon: Icon }) => <Link
            key={id}
            to={`?section=${id}`}
            className={selected.id === id ? "is-active" : undefined}
            aria-current={selected.id === id ? "page" : undefined}
          >
            <Icon size={20} aria-hidden="true" />
            <span>{t(label)}</span>
          </Link>)}
        </nav>
      </aside>
      <section className="experiments-content" aria-labelledby="experiments-section-title">
        <h2 id="experiments-section-title">{t(selected.label)}</h2>
        {modelSection ? <div key={modelSection}>
        {modelSection === "improved" ? <>
          <fieldset className="experiment-algorithm-picker experiment-improvement-picker" disabled={running.improved}>
            <legend>{t("Chọn phương án cải tiến")}</legend>
            <p className="experiment-improvement-options-note">{t("Mỗi lượt chạy một phương án.")}</p>
            <div className="experiment-algorithm-grid">
              {svdImprovementOptions.map(({ id, description }) => (
                <label key={id} className={`experiment-algorithm-option${improvementMethod === id ? " is-selected" : ""}`}>
                  <input type="radio" name="improvement-method" value={id}
                    checked={improvementMethod === id} onChange={() => chooseImprovementMethod(id)}
                    aria-labelledby={`${id}-title`} aria-describedby={`${id}-description`} />
                  <span className="experiment-improvement-option-copy">
                    <strong id={`${id}-title`}>{SVD_METHOD_NAMES[id]}</strong>
                    <span id={`${id}-description`}>{t(description)}</span>
                  </span>
                </label>
              ))}
            </div>
          </fieldset>
          <ExperimentSampleSizePicker
            id="improved-sample-size"
            value={improvedSampleSize}
            disabled={running.improved}
            onChange={setImprovedSampleSize}
          />
        </> : <>
        <fieldset className="experiment-algorithm-picker" disabled={running.baseline}>
          <legend>{t("Chọn thuật toán")}</legend>
          <div className="experiment-algorithm-grid">
            {algorithms.map((algorithm) => {
              const checked = baselineAlgorithms.includes(algorithm.id);
              return <label
                key={algorithm.id}
                className={`experiment-algorithm-option ${checked ? "is-selected" : ""}`}
                title={algorithm.name}
              >
                <input
                  type="checkbox"
                  name={`${modelSection}-algorithms`}
                  value={algorithm.id}
                  checked={checked}
                  onChange={() => toggleAlgorithm(algorithm.id)}
                />
                <span>{algorithm.name}</span>
              </label>;
            })}
          </div>
        </fieldset>
        <ExperimentSampleSizePicker
          id="baseline-sample-size"
          value={baselineSampleSize}
          disabled={running.baseline}
          onChange={setBaselineSampleSize}
        />
        <div className="experiment-test-data-picker">
          <label htmlFor="baseline-test-source">{t("Nguồn dữ liệu Test")}</label>
          <div className="experiment-sample-select">
            <select id="baseline-test-source" value={baselineTestSource} disabled={running.baseline}
              onChange={(event) => {
                const source = event.target.value as TestDataSource;
                setBaselineTestSource(source);
                if (source !== "independent_csv") setBaselineTestFile(null);
              }}>
              <option value="original_split">{t("Test trên bộ dữ liệu gốc (15%)")}</option>
              <option value="independent_csv">{t("Test trên bộ dữ liệu mới (CSV độc lập)")}</option>
            </select>
            <ChevronDown size={19} aria-hidden="true" />
          </div>
          {baselineTestSource === "independent_csv" && <>
            <input type="file" accept=".csv,text/csv" disabled={running.baseline}
              aria-label={t("Chọn CSV Test độc lập")}
              onChange={(event) => setBaselineTestFile(event.target.files?.[0] || null)} />
            <p className="experiment-test-data-note">
              {t("CSV cần có userId, movieId, rating; mỗi cặp user/phim một dòng, rating từ 0,5–5. ID phải cùng hệ quy chiếu với dữ liệu gốc; ID chưa có trong Train được xem là cold-start. Không cần đúng tỷ lệ 15%; toàn bộ file chỉ dùng ở bước Test cuối.")}
            </p>
          </>}
        </div>
        </>}
        <ExperimentDataset dataset={dataset} loading={datasetLoading} />
        <ExperimentProtocol />
        <ExperimentRunner variant={modelSection}
          sampleSize={modelSection === "baseline" ? baselineSampleSize : improvedSampleSize}
          algorithms={modelSection === "baseline" ? baselineAlgorithms : ["svd"]}
          improvementMethod={modelSection === "improved" ? improvementMethod : undefined}
          testDataSource={modelSection === "baseline" ? baselineTestSource : "original_split"}
          testFile={modelSection === "baseline" ? baselineTestFile : null}
          onBusyChange={onBusyChange} />
        </div> : <ExperimentResults />}
      </section>
    </main>
  </>;
}
