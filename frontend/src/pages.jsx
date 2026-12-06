import React, { useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  BarChart3,
  BrainCircuit,
  Calculator,
  CheckCircle2,
  Cpu,
  Database,
  FileSpreadsheet,
  Layers,
  Loader2,
  RefreshCw,
  Scale,
  Shield,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Card,
  CardHeader,
  ErrorAlert,
  FieldTooltip,
  LocalShapPanel,
  PredictionResultsPanel,
  StatCard,
  WorkflowSteps,
} from './components.jsx';

const HOME_OWNERSHIP_OPTIONS = [
  { value: 'MORTGAGE', label: 'Mortgage' },
  { value: 'RENT', label: 'Rent' },
  { value: 'OWN', label: 'Own Outright' },
  { value: 'OTHER', label: 'Other' },
];

const LOAN_INTENT_OPTIONS = [
  { value: 'PERSONAL', label: 'Personal' },
  { value: 'EDUCATION', label: 'Education' },
  { value: 'MEDICAL', label: 'Medical' },
  { value: 'VENTURE', label: 'Venture / Business' },
  { value: 'HOMEIMPROVEMENT', label: 'Home Improvement' },
  { value: 'DEBTCONSOLIDATION', label: 'Debt Consolidation' },
];

const LOAN_GRADE_OPTIONS = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];

const DEFAULT_ON_FILE_OPTIONS = [
  { value: 'N', label: 'No (N) — No prior default on file' },
  { value: 'Y', label: 'Yes (Y) — Prior default on file' },
];

export const SAMPLE_PROFILES = {
  lowRisk: {
    label: 'Low-Risk Profile',
    data: {
      person_age: 34,
      person_income: 88000,
      person_home_ownership: 'MORTGAGE',
      person_emp_length: 8,
      loan_intent: 'HOMEIMPROVEMENT',
      loan_grade: 'A',
      loan_amnt: 9000,
      loan_int_rate: 7.49,
      loan_percent_income: 0.1,
      cb_person_default_on_file: 'N',
      cb_person_cred_hist_length: 9,
    },
  },
  highRisk: {
    label: 'High-Risk Profile',
    data: {
      person_age: 23,
      person_income: 24000,
      person_home_ownership: 'RENT',
      person_emp_length: 1,
      loan_intent: 'MEDICAL',
      loan_grade: 'D',
      loan_amnt: 14000,
      loan_int_rate: 16.45,
      loan_percent_income: 0.58,
      cb_person_default_on_file: 'Y',
      cb_person_cred_hist_length: 2,
    },
  },
  borderline: {
    label: 'Moderate Profile',
    data: {
      person_age: 28,
      person_income: 48000,
      person_home_ownership: 'RENT',
      person_emp_length: 3,
      loan_intent: 'DEBTCONSOLIDATION',
      loan_grade: 'C',
      loan_amnt: 12000,
      loan_int_rate: 13.11,
      loan_percent_income: 0.25,
      cb_person_default_on_file: 'N',
      cb_person_cred_hist_length: 5,
    },
  },
};

export function HomePage({ onNavigate, health, performance }) {
  const thresholdDisplay = health?.threshold
    ? `${(health.threshold * 100).toFixed(2)}%`
    : '56.66%';

  const metrics = performance?.metrics;

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="rounded-2xl bg-gradient-to-br from-[#0B162C] via-[#102242] to-[#16305D] text-white p-6 sm:p-8 shadow-md border border-slate-800">
        <div className="max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/20 border border-blue-400/30 text-blue-200 text-xs font-medium">
            <BrainCircuit className="w-3.5 h-3.5" />
            Calibrated XGBoost + TreeSHAP Explainability
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight leading-tight">
            Explainable Credit Risk Assessment System
          </h1>
          <p className="text-slate-300 text-sm sm:text-base leading-relaxed">
            An interactive machine learning workbench demonstrating calibrated probability of
            loan default (<code className="text-blue-200 font-mono text-xs">loan_status</code>),
            F1-optimized threshold classification, and instance-level SHAP risk attribution.
          </p>
          <div className="pt-2 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('assess')}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-semibold shadow-sm transition-colors cursor-pointer"
            >
              Run Credit Risk Assessment
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('explain')}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-white/10 hover:bg-white/15 text-slate-100 text-sm font-medium border border-white/15 transition-colors cursor-pointer"
            >
              Explore SHAP Explainability
            </button>
            <button
              type="button"
              onClick={() => onNavigate('performance')}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-white/10 hover:bg-white/15 text-slate-100 text-sm font-medium border border-white/15 transition-colors cursor-pointer"
            >
              View Model Evaluation
            </button>
          </div>
        </div>
      </div>

      {/* Live Model KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Model Architecture"
          value="Calibrated XGBoost"
          subtext="5-fold Sigmoid (Platt) CV"
          accent="blue"
          icon={Cpu}
        />
        <StatCard
          label="Optimized Threshold"
          value={thresholdDisplay}
          subtext="F1-maximized on PR curve"
          accent="navy"
          icon={SlidersHorizontal}
        />
        <StatCard
          label="Test ROC-AUC"
          value={metrics ? `${(metrics.roc_auc * 100).toFixed(2)}%` : '95.18%'}
          subtext="Evaluated on 6,305 holdout rows"
          accent="emerald"
          icon={Activity}
        />
        <StatCard
          label="Test F1-Score"
          value={metrics ? `${(metrics.f1_score * 100).toFixed(2)}%` : '84.53%'}
          subtext={
            metrics
              ? `Precision ${(metrics.precision * 100).toFixed(1)}% · Recall ${(metrics.recall * 100).toFixed(1)}%`
              : 'Precision 94.9% · Recall 76.2%'
          }
          accent="blue"
          icon={Scale}
        />
      </div>

      {/* Problem Statement & Model Info */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <Card className="lg:col-span-2">
          <CardHeader
            title="Problem Statement & Objective"
            subtitle="Predicting borrower default risk under class imbalance with calibrated probabilities"
          />
          <div className="p-6 space-y-3 text-sm text-slate-600 leading-relaxed">
            <p>
              Credit underwriters need accurate default risk estimates—not black-box binary labels.
              In the training dataset (32,581 loan applications across 11 applicant, loan, and
              bureau features), <strong className="text-slate-900">21.82%</strong> of borrowers
              defaulted (<code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">loan_status = 1</code>)
              while <strong className="text-slate-900">78.18%</strong> did not default
              (<code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">loan_status = 0</code>).
            </p>
            <p>
              Using class-weighted <strong className="text-slate-900">XGBoost</strong> tuned via{' '}
              <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">RandomizedSearchCV</code>{' '}
              can distort raw probability outputs. This system wraps the tuned pipeline in{' '}
              <strong className="text-slate-900">5-fold Sigmoid Probability Calibration</strong>{' '}
              and applies the empirically optimized classification threshold (
              <strong className="text-slate-900 tabular-nums">{thresholdDisplay}</strong>) to
              balance precision and recall while explaining every prediction via{' '}
              <strong className="text-slate-900">TreeSHAP</strong>.
            </p>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Saved Model Artifacts"
            subtitle="Loaded directly from disk by FastAPI"
          />
          <div className="p-5 space-y-3 text-xs">
            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div className="flex items-center gap-2.5">
                <Database className="w-4 h-4 text-blue-600" />
                <div>
                  <p className="font-semibold text-slate-900">Credit_Risk_Model.pkl</p>
                  <p className="text-slate-500">CalibratedClassifierCV (5 folds)</p>
                </div>
              </div>
              <span className="font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded">
                {health?.model_loaded ? 'Loaded' : 'Pending'}
              </span>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div className="flex items-center gap-2.5">
                <SlidersHorizontal className="w-4 h-4 text-blue-600" />
                <div>
                  <p className="font-semibold text-slate-900">Best_Threshold.pkl</p>
                  <p className="text-slate-500 tabular-nums">
                    Cutoff: {health?.threshold ? health.threshold.toFixed(6) : '0.566585'}
                  </p>
                </div>
              </div>
              <span className="font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded">
                {health?.threshold_loaded ? 'Loaded' : 'Pending'}
              </span>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-50 border border-slate-200/80">
              <div className="flex items-center gap-2.5">
                <FileSpreadsheet className="w-4 h-4 text-blue-600" />
                <div>
                  <p className="font-semibold text-slate-900">11 Raw Input Features</p>
                  <p className="text-slate-500">7 numerical · 4 categorical → 26 OHE</p>
                </div>
              </div>
              <span className="font-semibold text-blue-700 bg-blue-50 px-2 py-0.5 rounded">
                Verified
              </span>
            </div>
          </div>
        </Card>
      </div>

      {/* ML Workflow */}
      <Card>
        <CardHeader
          title="End-to-End Machine Learning Workflow"
          subtitle="Pipeline preserved identically from CREDIT_RISK.ipynb without retraining"
        />
        <div className="p-6">
          <WorkflowSteps />
        </div>
      </Card>
    </div>
  );
}

export function AssessmentPage({
  formData,
  setFormData,
  onSubmit,
  prediction,
  explanation,
  loadingPredict,
  loadingShap,
  error,
  onClearError,
}) {
  const [validationErrors, setValidationErrors] = useState({});

  const updateField = (field, value) => {
    setFormData((prev) => ({ ...prev, [field]: value }));
    if (validationErrors[field]) {
      setValidationErrors((prev) => {
        const copy = { ...prev };
        delete copy[field];
        return copy;
      });
    }
  };

  const applySample = (key) => {
    setFormData({ ...SAMPLE_PROFILES[key].data });
    setValidationErrors({});
    onClearError?.();
  };

  const autoComputeLoanPercent = () => {
    const income = Number(formData.person_income);
    const amount = Number(formData.loan_amnt);
    if (income > 0 && amount > 0) {
      const ratio = Math.min(1, Math.max(0, Number((amount / income).toFixed(2))));
      updateField('loan_percent_income', ratio);
    }
  };

  const validate = () => {
    const errs = {};
    const age = Number(formData.person_age);
    const income = Number(formData.person_income);
    const emp = formData.person_emp_length === '' ? null : Number(formData.person_emp_length);
    const amnt = Number(formData.loan_amnt);
    const rate = formData.loan_int_rate === '' ? null : Number(formData.loan_int_rate);
    const pct = Number(formData.loan_percent_income);
    const hist = Number(formData.cb_person_cred_hist_length);

    if (!Number.isInteger(age) || age < 18 || age > 100) {
      errs.person_age = 'Age must be a whole number between 18 and 100.';
    }
    if (Number.isNaN(income) || income <= 0 || income > 10_000_000) {
      errs.person_income = 'Annual income must be greater than $0.';
    }
    if (emp !== null) {
      if (Number.isNaN(emp) || emp < 0 || emp > 60) {
        errs.person_emp_length = 'Employment length must be between 0 and 60 years.';
      } else if (!Number.isNaN(age) && emp > age) {
        errs.person_emp_length = 'Employment length cannot exceed applicant age.';
      }
    }
    if (Number.isNaN(amnt) || amnt <= 0 || amnt > 1_000_000) {
      errs.loan_amnt = 'Loan amount must be greater than $0.';
    }
    if (rate !== null && (Number.isNaN(rate) || rate < 0.1 || rate > 40)) {
      errs.loan_int_rate = 'Interest rate must be between 0.1% and 40.0%.';
    }
    if (Number.isNaN(pct) || pct < 0 || pct > 1) {
      errs.loan_percent_income = 'Loan-to-income ratio must be between 0.00 and 1.00.';
    }
    if (!Number.isInteger(hist) || hist < 0 || hist > 80) {
      errs.cb_person_cred_hist_length = 'Credit history length must be between 0 and 80 years.';
    }

    setValidationErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!validate()) return;

    const payload = {
      person_age: Number(formData.person_age),
      person_income: Number(formData.person_income),
      person_home_ownership: formData.person_home_ownership,
      person_emp_length:
        formData.person_emp_length === '' || formData.person_emp_length === null
          ? null
          : Number(formData.person_emp_length),
      loan_intent: formData.loan_intent,
      loan_grade: formData.loan_grade,
      loan_amnt: Number(formData.loan_amnt),
      loan_int_rate:
        formData.loan_int_rate === '' || formData.loan_int_rate === null
          ? null
          : Number(formData.loan_int_rate),
      loan_percent_income: Number(formData.loan_percent_income),
      cb_person_default_on_file: formData.cb_person_default_on_file,
      cb_person_cred_hist_length: Number(formData.cb_person_cred_hist_length),
    };
    onSubmit(payload);
  };

  const inputBaseClass =
    'w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/20 focus:outline-none transition-colors tabular-nums';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">
            Credit Risk Assessment
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Enter the 11 applicant, loan, and credit bureau features to generate a calibrated
            default risk prediction and SHAP explanation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 mr-1">Load Preset:</span>
          {Object.entries(SAMPLE_PROFILES).map(([key, item]) => (
            <button
              key={key}
              type="button"
              onClick={() => applySample(key)}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 hover:border-blue-300 transition-colors cursor-pointer"
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <ErrorAlert message={error} onDismiss={onClearError} />

      <form onSubmit={handleSubmit} className="space-y-5" noValidate>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          {/* Section 1: Applicant Profile */}
          <Card>
            <CardHeader
              title="1. Applicant Profile"
              subtitle="Demographics, income, and employment stability"
            />
            <div className="p-5 space-y-4">
              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Age (person_age)
                  <FieldTooltip text="Applicant age in years. Dataset valid range after outlier filtering: 18 to 100." />
                </label>
                <input
                  type="number"
                  min={18}
                  max={100}
                  step={1}
                  value={formData.person_age}
                  onChange={(e) => updateField('person_age', e.target.value)}
                  className={inputBaseClass}
                  required
                />
                {validationErrors.person_age && (
                  <p className="text-xs text-rose-600 mt-1">{validationErrors.person_age}</p>
                )}
              </div>

              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Annual Income USD (person_income)
                  <FieldTooltip text="Declared annual gross income in USD. Dataset median is $55,000." />
                </label>
                <input
                  type="number"
                  min={100}
                  step={500}
                  value={formData.person_income}
                  onChange={(e) => updateField('person_income', e.target.value)}
                  className={inputBaseClass}
                  required
                />
                {validationErrors.person_income && (
                  <p className="text-xs text-rose-600 mt-1">{validationErrors.person_income}</p>
                )}
              </div>

              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Employment Length in Years (person_emp_length)
                  <FieldTooltip text="Years in current employment (0–60, must not exceed applicant age). Leave blank to impute training median (4.0)." />
                </label>
                <input
                  type="number"
                  min={0}
                  max={60}
                  step={0.5}
                  value={formData.person_emp_length}
                  onChange={(e) => updateField('person_emp_length', e.target.value)}
                  placeholder="Optional (median imputed if blank)"
                  className={inputBaseClass}
                />
                {validationErrors.person_emp_length && (
                  <p className="text-xs text-rose-600 mt-1">
                    {validationErrors.person_emp_length}
                  </p>
                )}
              </div>

              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Home Ownership (person_home_ownership)
                  <FieldTooltip text="Applicant housing status from dataset categories: MORTGAGE, RENT, OWN, or OTHER." />
                </label>
                <select
                  value={formData.person_home_ownership}
                  onChange={(e) => updateField('person_home_ownership', e.target.value)}
                  className={inputBaseClass}
                >
                  {HOME_OWNERSHIP_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </Card>

          {/* Section 2: Loan Details */}
          <Card>
            <CardHeader
              title="2. Loan Details"
              subtitle="Principal, pricing, grade, and purpose"
            />
            <div className="p-5 space-y-4">
              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Loan Amount USD (loan_amnt)
                  <FieldTooltip text="Requested loan principal in USD. Dataset range: $500 to $35,000." />
                </label>
                <input
                  type="number"
                  min={100}
                  step={250}
                  value={formData.loan_amnt}
                  onChange={(e) => updateField('loan_amnt', e.target.value)}
                  className={inputBaseClass}
                  required
                />
                {validationErrors.loan_amnt && (
                  <p className="text-xs text-rose-600 mt-1">{validationErrors.loan_amnt}</p>
                )}
              </div>

              <div>
                <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                  Interest Rate % (loan_int_rate)
                  <FieldTooltip text="Annual loan interest rate (%). Dataset range: 5.42%–23.22%. Leave blank to impute training median (11.09%)." />
                </label>
                <input
                  type="number"
                  min={0.1}
                  max={40}
                  step={0.01}
                  value={formData.loan_int_rate}
                  onChange={(e) => updateField('loan_int_rate', e.target.value)}
                  placeholder="Optional (median imputed if blank)"
                  className={inputBaseClass}
                />
                {validationErrors.loan_int_rate && (
                  <p className="text-xs text-rose-600 mt-1">{validationErrors.loan_int_rate}</p>
                )}
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="flex items-center text-xs font-semibold text-slate-700">
                    Loan-to-Income Ratio (loan_percent_income)
                    <FieldTooltip text="Ratio of loan amount to annual income (0.00 to 1.00). E.g., $10,000 loan on $50,000 income = 0.20." />
                  </label>
                  <button
                    type="button"
                    onClick={autoComputeLoanPercent}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-600 hover:text-blue-700 cursor-pointer"
                  >
                    <Calculator className="w-3 h-3" />
                    Auto-calc
                  </button>
                </div>
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  value={formData.loan_percent_income}
                  onChange={(e) => updateField('loan_percent_income', e.target.value)}
                  className={inputBaseClass}
                  required
                />
                {validationErrors.loan_percent_income && (
                  <p className="text-xs text-rose-600 mt-1">
                    {validationErrors.loan_percent_income}
                  </p>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                    Intent (loan_intent)
                    <FieldTooltip text="Primary stated purpose for the loan." />
                  </label>
                  <select
                    value={formData.loan_intent}
                    onChange={(e) => updateField('loan_intent', e.target.value)}
                    className={inputBaseClass}
                  >
                    {LOAN_INTENT_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                    Grade (loan_grade)
                    <FieldTooltip text="Assigned credit risk grade from A (highest quality) to G (highest risk)." />
                  </label>
                  <select
                    value={formData.loan_grade}
                    onChange={(e) => updateField('loan_grade', e.target.value)}
                    className={inputBaseClass}
                  >
                    {LOAN_GRADE_OPTIONS.map((g) => (
                      <option key={g} value={g}>
                        Grade {g}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          </Card>

          {/* Section 3: Credit Bureau History & Submit */}
          <Card className="flex flex-col justify-between">
            <div>
              <CardHeader
                title="3. Credit History"
                subtitle="Credit bureau track record"
              />
              <div className="p-5 space-y-4">
                <div>
                  <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                    Historical Default on File (cb_person_default_on_file)
                    <FieldTooltip text="Whether the applicant has a previously recorded default in credit bureau files (Y or N)." />
                  </label>
                  <select
                    value={formData.cb_person_default_on_file}
                    onChange={(e) => updateField('cb_person_default_on_file', e.target.value)}
                    className={inputBaseClass}
                  >
                    {DEFAULT_ON_FILE_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="flex items-center text-xs font-semibold text-slate-700 mb-1.5">
                    Credit History Length in Years (cb_person_cred_hist_length)
                    <FieldTooltip text="Length of applicant's credit history in years. Dataset range: 2 to 30 years." />
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={80}
                    step={1}
                    value={formData.cb_person_cred_hist_length}
                    onChange={(e) => updateField('cb_person_cred_hist_length', e.target.value)}
                    className={inputBaseClass}
                    required
                  />
                  {validationErrors.cb_person_cred_hist_length && (
                    <p className="text-xs text-rose-600 mt-1">
                      {validationErrors.cb_person_cred_hist_length}
                    </p>
                  )}
                </div>
              </div>
            </div>

            <div className="p-5 border-t border-slate-100 bg-slate-50/70 rounded-b-xl space-y-3">
              <button
                type="submit"
                disabled={loadingPredict}
                className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded-lg bg-[#0B162C] hover:bg-[#162B52] disabled:opacity-60 text-white text-sm font-semibold shadow-sm transition-colors cursor-pointer"
              >
                {loadingPredict ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Scoring & Explaining...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4 text-blue-300" />
                    Predict Default Risk & Explain
                  </>
                )}
              </button>
              <p className="text-[11px] text-slate-500 text-center">
                Uses saved <code className="font-mono">Credit_Risk_Model.pkl</code> &amp;{' '}
                <code className="font-mono">Best_Threshold.pkl</code>
              </p>
            </div>
          </Card>
        </div>
      </form>

      {/* Prediction Results & Local SHAP */}
      {prediction && <PredictionResultsPanel result={prediction} />}
      {(loadingShap || explanation) && (
        <LocalShapPanel explanation={explanation} loading={loadingShap} />
      )}
    </div>
  );
}

export function ExplainabilityPage({
  globalShap,
  loadingGlobal,
  errorGlobal,
  onRetryGlobal,
  localExplanation,
  loadingLocal,
  onNavigate,
}) {
  const [viewMode, setViewMode] = useState('grouped');

  const globalChartData = useMemo(() => {
    if (!globalShap) return [];
    if (viewMode === 'grouped') {
      return globalShap.grouped_importance.map((d) => ({
        name: d.label.replace(' ($)', '').replace(' (years)', '').replace(' (%)', ''),
        importance: d.mean_abs_shap,
        rawName: d.feature,
      }));
    }
    return globalShap.transformed_importance.slice(0, 15).map((d) => ({
      name: d.feature.replace('num__', '').replace('cat__', ''),
      importance: d.mean_abs_shap,
      rawName: d.feature,
    }));
  }, [globalShap, viewMode]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">
            SHAP Model Explainability
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Global feature importance across the holdout test set and local applicant-level
            TreeSHAP risk attribution.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1">
          <button
            type="button"
            onClick={() => setViewMode('grouped')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer ${
              viewMode === 'grouped'
                ? 'bg-[#0B162C] text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            11 Input Features
          </button>
          <button
            type="button"
            onClick={() => setViewMode('transformed')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer ${
              viewMode === 'transformed'
                ? 'bg-[#0B162C] text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Top 15 Encoded Features
          </button>
        </div>
      </div>

      <ErrorAlert message={errorGlobal} />

      <Card>
        <CardHeader
          title="Global Feature Importance (Mean |SHAP Value|)"
          subtitle={
            globalShap
              ? `${globalShap.method} (${globalShap.sample_count.toLocaleString()} test samples)`
              : 'Computing global TreeSHAP across the test split...'
          }
          action={
            errorGlobal && (
              <button
                type="button"
                onClick={onRetryGlobal}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-blue-600 hover:text-blue-700 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Retry
              </button>
            )
          }
        />

        <div className="p-6">
          {loadingGlobal ? (
            <div className="h-80 flex flex-col items-center justify-center gap-3 text-slate-500 text-sm">
              <Loader2 className="w-6 h-6 animate-spin text-blue-600" />
              <span>Computing 5-fold TreeSHAP importances on the test dataset...</span>
            </div>
          ) : globalShap ? (
            <div className="h-96 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={globalChartData}
                  layout="vertical"
                  margin={{ top: 8, right: 30, left: 20, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis
                    type="number"
                    tick={{ fontSize: 11, fill: '#475569' }}
                    tickFormatter={(v) => v.toFixed(2)}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={180}
                    tick={{ fontSize: 11, fill: '#0f172a', fontWeight: 500 }}
                  />
                  <Tooltip
                    formatter={(v) => [`${Number(v).toFixed(4)}`, 'Mean |SHAP| (log-odds)']}
                    contentStyle={{
                      borderRadius: '0.5rem',
                      border: '1px solid #cbd5e1',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="importance" radius={[0, 6, 6, 0]}>
                    {globalChartData.map((_, idx) => (
                      <Cell
                        key={`g-${idx}`}
                        fill={idx < 3 ? '#1d4ed8' : idx < 7 ? '#3b82f6' : '#64748b'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : null}
        </div>
      </Card>

      {/* Local Explanation Section */}
      {localExplanation || loadingLocal ? (
        <LocalShapPanel explanation={localExplanation} loading={loadingLocal} />
      ) : (
        <Card className="p-6 flex flex-wrap items-center justify-between gap-4 bg-slate-50/70">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-lg bg-blue-100 text-blue-700">
              <Layers className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                No Applicant Selected for Local Explanation Yet
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Submit an applicant profile on the Credit Risk Assessment page to inspect
                individual risk-increasing and risk-decreasing SHAP drivers here.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('assess')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0B162C] hover:bg-[#162B52] text-white text-xs font-semibold cursor-pointer"
          >
            Go to Assessment
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </Card>
      )}
    </div>
  );
}

export function PerformancePage({ performance, loading, error, onRetry }) {
  if (loading) {
    return (
      <Card className="p-12 flex flex-col items-center justify-center gap-3 text-slate-500 text-sm">
        <Loader2 className="w-6 h-6 animate-spin text-blue-600" />
        <span>Reproducing test-set metrics and curves from Credit_Risk_Model.pkl...</span>
      </Card>
    );
  }

  if (error) {
    return (
      <div className="space-y-4">
        <ErrorAlert message={error} />
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0B162C] text-white text-xs font-semibold cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry Evaluation
        </button>
      </div>
    );
  }

  if (!performance) return null;

  const { metrics, confusion_matrix: cm, curves, model_summary: summary, model_comparison } =
    performance;

  const totalSamples = cm.tn + cm.fp + cm.fn + cm.tp;
  const calibrationWithRef = curves.calibration.map((pt) => ({
    ...pt,
    perfect: pt.mean_predicted_probability,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">
            Model Performance &amp; Validation
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            {summary.algorithm} ({summary.calibration}) evaluated on{' '}
            {summary.test_samples.toLocaleString()} stratified holdout samples at threshold{' '}
            <span className="font-semibold text-slate-800 tabular-nums">
              {summary.threshold.toFixed(4)}
            </span>
            .
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-blue-50 text-blue-800 border border-blue-200">
          <CheckCircle2 className="w-3.5 h-3.5" />
          Live PKL Evaluation
        </span>
      </div>

      {/* 5 Metric KPI Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        <StatCard
          label="Accuracy"
          value={`${(metrics.accuracy * 100).toFixed(2)}%`}
          subtext={`${(cm.tn + cm.tp).toLocaleString()} / ${totalSamples.toLocaleString()} correct`}
          accent="blue"
          icon={Shield}
        />
        <StatCard
          label="Precision"
          value={`${(metrics.precision * 100).toFixed(2)}%`}
          subtext="Low false-alarm rate"
          accent="emerald"
          icon={CheckCircle2}
        />
        <StatCard
          label="Recall"
          value={`${(metrics.recall * 100).toFixed(2)}%`}
          subtext="Default capture rate"
          accent="amber"
          icon={Activity}
        />
        <StatCard
          label="F1-Score"
          value={`${(metrics.f1_score * 100).toFixed(2)}%`}
          subtext="Optimized metric"
          accent="navy"
          icon={Scale}
        />
        <StatCard
          label="ROC-AUC"
          value={`${(metrics.roc_auc * 100).toFixed(2)}%`}
          subtext="Discrimination power"
          accent="blue"
          icon={BarChart3}
        />
      </div>

      {/* Confusion Matrix + Calibration Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <Card>
          <CardHeader
            title="Confusion Matrix (Test Set)"
            subtitle={`Threshold = ${summary.threshold.toFixed(4)} · Support: ${cm.tn + cm.fp} No Default, ${cm.fn + cm.tp} Loan Default`}
          />
          <div className="p-6">
            <div className="overflow-x-auto">
              <table className="w-full text-center border-collapse">
                <thead>
                  <tr>
                    <th className="p-2" />
                    <th
                      colSpan={2}
                      className="p-2 text-xs font-semibold uppercase tracking-wider text-slate-500 border-b border-slate-200"
                    >
                      Predicted Class
                    </th>
                  </tr>
                  <tr className="text-xs font-semibold text-slate-700">
                    <th className="p-2 text-left text-slate-500">Actual Class</th>
                    <th className="p-3 bg-slate-50 border border-slate-200">
                      0 (No Default)
                    </th>
                    <th className="p-3 bg-slate-50 border border-slate-200">
                      1 (Loan Default)
                    </th>
                  </tr>
                </thead>
                <tbody className="text-sm tabular-nums">
                  <tr>
                    <td className="p-3 text-left text-xs font-semibold text-slate-700 bg-slate-50 border border-slate-200">
                      0 (No Default)
                    </td>
                    <td className="p-5 border border-slate-200 bg-emerald-50/80">
                      <div className="text-2xl font-extrabold text-emerald-800">
                        {cm.tn.toLocaleString()}
                      </div>
                      <div className="text-[11px] font-medium text-emerald-700 mt-0.5">
                        True Negative ({((cm.tn / totalSamples) * 100).toFixed(1)}%)
                      </div>
                    </td>
                    <td className="p-5 border border-slate-200 bg-amber-50/60">
                      <div className="text-2xl font-extrabold text-amber-800">
                        {cm.fp.toLocaleString()}
                      </div>
                      <div className="text-[11px] font-medium text-amber-700 mt-0.5">
                        False Positive ({((cm.fp / totalSamples) * 100).toFixed(1)}%)
                      </div>
                    </td>
                  </tr>
                  <tr>
                    <td className="p-3 text-left text-xs font-semibold text-slate-700 bg-slate-50 border border-slate-200">
                      1 (Loan Default)
                    </td>
                    <td className="p-5 border border-slate-200 bg-rose-50/60">
                      <div className="text-2xl font-extrabold text-rose-800">
                        {cm.fn.toLocaleString()}
                      </div>
                      <div className="text-[11px] font-medium text-rose-700 mt-0.5">
                        False Negative ({((cm.fn / totalSamples) * 100).toFixed(1)}%)
                      </div>
                    </td>
                    <td className="p-5 border border-slate-200 bg-blue-50/80">
                      <div className="text-2xl font-extrabold text-blue-900">
                        {cm.tp.toLocaleString()}
                      </div>
                      <div className="text-[11px] font-medium text-blue-700 mt-0.5">
                        True Positive ({((cm.tp / totalSamples) * 100).toFixed(1)}%)
                      </div>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Probability Calibration Curve"
            subtitle="Predicted probability vs. observed default frequency (10 bins)"
          />
          <div className="p-6 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationWithRef} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="mean_predicted_probability"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                />
                <Tooltip
                  formatter={(v, name) => [
                    `${(Number(v) * 100).toFixed(2)}%`,
                    name === 'fraction_of_positives' ? 'Observed Default Rate' : 'Ideal Calibration',
                  ]}
                  labelFormatter={(l) => `Mean Predicted Prob: ${(Number(l) * 100).toFixed(1)}%`}
                />
                <Line
                  type="monotone"
                  dataKey="perfect"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={1.5}
                />
                <Line
                  type="monotone"
                  dataKey="fraction_of_positives"
                  stroke="#2563eb"
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: '#1d4ed8' }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* ROC Curve & Precision-Recall Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <Card>
          <CardHeader
            title={`ROC Curve (AUC = ${(metrics.roc_auc * 100).toFixed(2)}%)`}
            subtitle="True Positive Rate vs. False Positive Rate across all thresholds"
          />
          <div className="p-6 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={curves.roc} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -4, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <Tooltip
                  formatter={(v) => [Number(v).toFixed(4), 'True Positive Rate']}
                  labelFormatter={(l) => `False Positive Rate: ${Number(l).toFixed(4)}`}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: 1, y: 1 },
                  ]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <Area
                  type="monotone"
                  dataKey="tpr"
                  stroke="#1d4ed8"
                  fill="#dbeafe"
                  strokeWidth={2.5}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Precision-Recall Curve"
            subtitle="Precision vs. Recall tradeoff used to optimize classification threshold"
          />
          <div className="p-6 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={curves.precision_recall}
                margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="recall"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'Recall', position: 'insideBottom', offset: -4, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <Tooltip
                  formatter={(v) => [Number(v).toFixed(4), 'Precision']}
                  labelFormatter={(l) => `Recall: ${Number(l).toFixed(4)}`}
                />
                <Area
                  type="monotone"
                  dataKey="precision"
                  stroke="#0f766e"
                  fill="#ccfbf1"
                  strokeWidth={2.5}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Notebook Model Selection Comparison Table */}
      <Card>
        <CardHeader
          title="Model Progression & Comparison (CREDIT_RISK.ipynb)"
          subtitle="Verified progression from baseline Logistic Regression to Calibrated Tuned XGBoost"
        />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <th className="px-6 py-3">Model / Stage</th>
                <th className="px-4 py-3 text-right">Accuracy</th>
                <th className="px-4 py-3 text-right">Precision</th>
                <th className="px-4 py-3 text-right">Recall</th>
                <th className="px-4 py-3 text-right">F1-Score</th>
                <th className="px-6 py-3 text-right">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {model_comparison.map((row, idx) => {
                const isFinal = idx === model_comparison.length - 1;
                return (
                  <tr
                    key={row.stage}
                    className={isFinal ? 'bg-blue-50/60 font-semibold text-slate-900' : 'text-slate-700'}
                  >
                    <td className="px-6 py-3.5">
                      <div className="flex items-center gap-2">
                        {isFinal && (
                          <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase bg-blue-600 text-white">
                            Final
                          </span>
                        )}
                        <span>{row.stage}</span>
                      </div>
                    </td>
                    <td className="px-4 py-3.5 text-right">{(row.accuracy * 100).toFixed(2)}%</td>
                    <td className="px-4 py-3.5 text-right">{(row.precision * 100).toFixed(2)}%</td>
                    <td className="px-4 py-3.5 text-right">{(row.recall * 100).toFixed(2)}%</td>
                    <td className="px-4 py-3.5 text-right">{(row.f1_score * 100).toFixed(2)}%</td>
                    <td className="px-6 py-3.5 text-right">
                      {row.roc_auc !== null ? `${(row.roc_auc * 100).toFixed(2)}%` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
