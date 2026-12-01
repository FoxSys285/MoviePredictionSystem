import { useCallback, useState } from "react";
import { BarChart3, ChevronDown, Layers3, Sparkles } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { PageHero } from "../components/ui";
import { ExperimentDataset } from "../components/ExperimentDataset";
import { ExperimentProtocol } from "../components/ExperimentProtocol";
import { ExperimentResults } from "../components/ExperimentResults";
import { ExperimentRunner } from "../components/ExperimentRunner";
import type { Dataset } from "../lib/api";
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

const linearImprovementOptions = [
  { name: "Linear Regression + Ridge",
    description: "Giữ các đặc trưng lịch sử của mô hình cơ sở (trung bình rating của user và của phim, số lượng rating, cờ user/phim chưa từng thấy), nhưng thêm phạt L2 lên hệ số. Phạt này giữ hệ số ổn định khi các đặc trưng tương quan với nhau; alpha càng lớn thì hệ số càng bị kéo về 0." },
  { name: "Linear Regression with Genre Preference",
    description: "Thêm thể loại và năm phát hành của phim, cùng mức yêu thích từng thể loại của user (điểm user thường chấm cho các phim cùng thể loại). Mức yêu thích chỉ tính từ dữ liệu huấn luyện của từng fold, không dùng dữ liệu của fold kiểm tra. Nhờ đó mô hình phân biệt được user thích thể loại này với user thích thể loại khác." },
  { name: "Linear Regression with User-Item Bias",
    description: "Mã hóa one-hot thưa cho từng user và từng phim, kết hợp Ridge để học độ lệch riêng: user hay chấm cao hay thấp, phim thường được điểm cao hay thấp. Về bản chất đây là mô hình μ + b_u + b_i có regularization; user hoặc phim chưa từng thấy thì bias bằng 0." },
  { name: "Linear Regression with Ridge + Genre Preference + User-Item Bias",
    description: "Gộp cả ba thành phần trên (đặc trưng lịch sử, thể loại và sở thích thể loại, bias one-hot của user và phim) trong một mô hình Ridge duy nhất. Dùng để kiểm tra các thành phần bổ trợ nhau hay chồng lấn, so với từng phương án riêng lẻ." },
] as const;

const svdImprovementOptions = [
  { name: "SVD with Time-Aware Bias",
    description: "Học bias của user thay đổi quanh thời điểm đánh giá trung bình và bias phim theo từng khoảng thời gian. Các mốc chỉ tính từ Train trong mỗi fold. Khi dự đoán thời điểm mới, dùng khoảng thời gian cuối đã học và giữ độ lệch user tại mốc Train gần nhất; các nhân tố ẩn giữ nguyên cấu trúc SVD." },
  { name: "SVD++",
    description: "Bổ sung vector phản hồi ngầm từ tập phim user đã đánh giá trong Train, chuẩn hóa bằng căn bậc hai số phim. Chỉ sự xuất hiện của phim được dùng trong thành phần này; điểm rating vẫn dùng để học mô hình. User mới dùng trung bình chung và bias phim." },
  { name: "SVD++ + Genre Embeddings",
    description: "Thêm trung bình embedding của các thể loại phim vào vector phim. Mỗi embedding được học từ sai số rating trên Train; trọng số alpha được chọn bằng Validation. Phim mới trong lịch sử rating vẫn dùng được embedding thể loại từ metadata." },
] as const;

const svdProtocolNote = "Ba phương án dùng chung cách chia theo từng user: 70% Train, 15% Validation và 15% Test theo thời gian. Factors và regularization được chọn bằng 5-fold CV trên Train; Validation chọn epoch và alpha cho embedding thể loại. Test chỉ được chấm sau khi đã chốt mô hình.";

const xgboostImprovementOptions = [
  { name: "XGBoost + Subsampling & Regularization",
    description: "Giữ đúng 6 đặc trưng lịch sử của mô hình cơ sở, nhưng thêm subsampling (subsample = 0,8; colsample_bytree = 0,8) và điều chuẩn L1/L2 (reg_lambda = 10,0; reg_alpha = 0,1) để kiểm tra tác dụng giảm overfitting." },
  { name: "XGBoost with Genre & Release Year",
    description: "Bổ sung 19 thể loại phim, năm phát hành và sở thích thể loại theo lịch sử quá khứ trong từng fold Train (không rò rỉ), giữ nguyên điều chuẩn mặc định của bản cơ sở để tách riêng đóng góp của đặc trưng nội dung." },
  { name: "XGBoost + Content & Regularization",
    description: "Kết hợp cả đặc trưng thể loại/năm phát hành/sở thích thể loại với điều chuẩn L1/L2 và subsampling trong cùng một mô hình, đánh giá khả năng cộng hưởng giữa tăng đặc trưng và kiểm soát độ phức tạp cây." },
] as const;

const xgboostProtocolNote = "Thiết kế ablation tách yếu tố (2 thay đổi đơn lẻ + 1 bản gộp = 3 phương án) để đo riêng đóng góp của điều chuẩn và đặc trưng nội dung, tránh trộn lẫn nguyên nhân. Cả ba phương án dùng chung đúng lưới tham số (max_depth, learning_rate) như bản cơ sở để đảm bảo công bằng ngân sách tuning, chạy 5-fold CV trên Train, dùng Validation cho early stopping (trần 2.000 cây) và chấm Test sau khi chốt mô hình.";

const ncfImprovementOptions = [
  { name: "NCF + Embedding Product (NeuMF)",
    description: "Chỉ bật nhánh tích phần tử u * i nối cùng [u, i] trước tầng MLP 1 lớp ẩn, kiểm tra tác dụng của tương tác nhân tử tuyến tính mà không đổi các thành phần khác." },
  { name: "NCF with Movie Metadata",
    description: "Chỉ nối thêm vector 19 thể loại và năm phát hành chuẩn hóa (tính riêng trên Train trong từng fold) vào đầu vào MLP, giữ nguyên cơ chế fallback cold-start để đo tác động lên các phim ít lượt đánh giá." },
  { name: "NCF + Hidden Dropout",
    description: "Chỉ bật Dropout (0,2) ở tầng ẩn MLP để kiểm soát hiện tượng overfitting sớm được ghi nhận trên đường học của NCF cơ sở." },
  { name: "NCF + Bias Warm-up",
    description: "Chỉ khởi tạo trước bias người dùng và bias phim bằng 5 vòng lặp điều chuẩn (bias_epochs = 5) trước khi huấn luyện AdamW để ổn định điểm khởi đầu." },
  { name: "NCF Combined (NeuMF + Metadata + Dropout + Warm-up)",
    description: "Tổ hợp đầy đủ cả bốn cải tiến (nhánh tích u * i, metadata phim, Dropout tầng ẩn 0,2 và khởi tạo bias warm-up 5 vòng) trên cùng lưới tham số chung với bản cơ sở." },
] as const;

const ncfProtocolNote = "Thiết kế ablation tách yếu tố (4 thay đổi đơn lẻ + 1 bản tổ hợp = 5 phương án) để xác định chính xác từng thành phần đóng góp bao nhiêu và kiểm tra hiệu ứng tương tác khi gộp chung. Cả năm phương án dùng chung đúng lưới (factors, regularization) như NCF cơ sở để công bằng ngân sách tuning, chạy 5-fold CV trên Train, chọn epoch bằng early stopping trên Validation và chấm Test sau cùng.";

type ModelSection = "baseline" | "improved";
type AlgorithmId = typeof algorithms[number]["id"];
type SampleSize = "250k" | "all";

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
  const [improvedAlgorithm, setImprovedAlgorithm] = useState<AlgorithmId>("linear");
  const [baselineSampleSize, setBaselineSampleSize] = useState<SampleSize>("250k");
  const [improvedSampleSize, setImprovedSampleSize] = useState<SampleSize>("250k");
  const availableImprovementOptions = improvedAlgorithm === "linear" ? linearImprovementOptions
    : improvedAlgorithm === "xgboost" ? xgboostImprovementOptions
      : improvedAlgorithm === "svd" ? svdImprovementOptions
        : ncfImprovementOptions;
  const improvementProtocolNote = improvedAlgorithm === "svd" ? svdProtocolNote
    : improvedAlgorithm === "xgboost" ? xgboostProtocolNote
      : improvedAlgorithm === "ncf" ? ncfProtocolNote
        : "Bốn phương án chạy tự động trên cùng dữ liệu chia theo thời gian. Mỗi phương án tự chọn alpha (mức điều chuẩn) tốt nhất bằng 5-fold CV theo thời gian trên tập Train; Validation và Test không tham gia chọn alpha.";
  const modelSection = selected.id === "evaluation" ? null : selected.id;
  const [running, setRunning] = useState<Record<ModelSection, boolean>>({ baseline: false, improved: false });
  const onBusyChange = useCallback((variant: ModelSection, busy: boolean) => {
    setRunning((previous) => previous[variant] === busy ? previous : { ...previous, [variant]: busy });
  }, []);

  function toggleAlgorithm(algorithm: AlgorithmId) {
    setBaselineAlgorithms((current) => current.includes(algorithm)
      ? current.filter((id) => id !== algorithm) : [...current, algorithm]);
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
        {modelSection === "improved" ? <div className="experiment-improved-setup">
          <p className="experiment-improved-intro">{t("Lựa chọn thuật toán và thiết lập các phương án cải tiến để đánh giá hiệu quả.")}</p>
          <div className="experiment-improved-algorithm">
            <label htmlFor="improved-algorithm">{t("Thuật toán cần cải tiến")}</label>
            <div className="experiment-improved-select">
              <select id="improved-algorithm" value={improvedAlgorithm} disabled={running.improved}
                onChange={(event) => setImprovedAlgorithm(event.target.value as AlgorithmId)}>
                {algorithms.map((algorithm) => <option key={algorithm.id} value={algorithm.id}>{algorithm.name}</option>)}
              </select>
              <ChevronDown size={19} aria-hidden="true" />
            </div>
          </div>
          <ExperimentSampleSizePicker
            id="improved-sample-size"
            value={improvedSampleSize}
            disabled={running.improved}
            onChange={setImprovedSampleSize}
          />
          <section className="experiment-improvement-plans" aria-labelledby="improvement-plans-title">
            <div className="experiment-improvement-plans-heading">
              <h3 id="improvement-plans-title">{t("Các phương án cải tiến")}</h3>
              <span>{t("{count} phương án", { count: availableImprovementOptions.length })}</span>
            </div>
            {availableImprovementOptions.length > 0 ? <>
              <p className="experiment-improvement-options-note">
                {t(improvementProtocolNote)}
              </p>
              <ul className="experiment-improvement-option-list">
                {availableImprovementOptions.map((option) => <li key={option.name}>
                  <strong>{t(option.name)}</strong><span>{t(option.description)}</span>
                </li>)}
              </ul>
            </> : <div className="experiment-improvement-empty" role="status">
              <p>{t("Chưa có phương án cải tiến cho {algorithm}.", {
                algorithm: algorithms.find((algorithm) => algorithm.id === improvedAlgorithm)?.name,
              })}</p>
              <p>{t("Các phương án sẽ được bổ sung sau.")}</p>
            </div>}
          </section>
        </div> : <>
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
        </>}
        <ExperimentDataset dataset={dataset} loading={datasetLoading} />
        <ExperimentProtocol />
        <ExperimentRunner variant={modelSection}
          sampleSize={modelSection === "baseline" ? baselineSampleSize : improvedSampleSize}
          algorithms={modelSection === "baseline" ? baselineAlgorithms : [improvedAlgorithm]}
          forcePerUserTemporal={modelSection === "improved" && improvedAlgorithm === "svd"}
          disabledReason={modelSection === "improved" && !availableImprovementOptions.length
            ? "Chưa có phương án cải tiến để thực nghiệm." : undefined}
          onBusyChange={onBusyChange} />
        </div> : <ExperimentResults />}
      </section>
    </main>
  </>;
}
