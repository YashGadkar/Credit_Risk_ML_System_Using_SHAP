import React, { useState } from 'react';
import {
  AlertCircle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  HelpCircle,
  Info,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export function Card({ children, className = '' }) {
  return (
    <div
      className={`bg-white rounded-xl border border-slate-200/90 shadow-xs transition-shadow duration-200 ${className}`}
    >
      {children}
    </div>
  );
}

export function CardHeader({ title, subtitle, action }) {
  return (
    <div className="px-6 py-4 border-b border-slate-100 flex flex-wrap items-center justify-between gap-3">
      <div>
        <h3 className="text-base font-semibold text-slate-900 tracking-tight">{title}</h3>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
      </div>
      {action && <div>{action}</div>}
    </div>
  );
}

export function StatCard({ label, value, subtext, accent = 'blue', icon: Icon }) {
  const accentMap = {
    navy: 'bg-slate-900 text-white border-slate-800',
    blue: 'bg-blue-50 text-blue-700 border-blue-100',
    emerald: 'bg-emerald-50 text-emerald-700 border-emerald-100',
    amber: 'bg-amber-50 text-amber-700 border-amber-100',
    rose: 'bg-rose-50 text-rose-700 border-rose-100',
  };

  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
          <p className="text-2xl font-bold text-slate-900 mt-1.5 tabular-nums">{value}</p>
          {subtext && <p className="text-xs text-slate-500 mt-1">{subtext}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-lg border ${accentMap[accent] || accentMap.blue}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
    </Card>
  );
}

export function FieldTooltip({ text }) {
  const [open, setOpen] = useState(false);

  return (
    <span className="relative inline-flex items-center ml-1.5">
      <button
        type="button"
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((v) => !v)}
        aria-label="Feature information"
        className="text-slate-400 hover:text-blue-600 focus:outline-none transition-colors"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute z-30 bottom-full left-1/2 -translate-x-1/2 mb-2 w-60 rounded-lg bg-[#0B162C] text-slate-100 text-xs leading-relaxed p-2.5 shadow-lg border border-slate-700 pointer-events-none"
        >
          {text}
        </span>
      )}
    </span>
  );
}

export function StatusPill({ healthy, loading }) {
  if (loading) {
    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-slate-800 text-slate-300 border border-slate-700">
        <span className="w-2 h-2 rounded-full bg-amber-400 animate-pulse" />
        Checking API...
      </span>
    );
  }
  return healthy ? (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-950/60 text-emerald-300 border border-emerald-700/60">
      <span className="w-2 h-2 rounded-full bg-emerald-400" />
      Model Ready
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-rose-950/60 text-rose-300 border border-rose-700/60">
      <span className="w-2 h-2 rounded-full bg-rose-400" />
      Backend Offline
    </span>
  );
}

export function ErrorAlert({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="rounded-xl bg-rose-50 border border-rose-200 p-4 flex items-start gap-3 text-rose-900">
      <AlertCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
      <div className="flex-1 text-sm">
        <p className="font-semibold">Request Error</p>
        <p className="text-rose-800 mt-0.5">{message}</p>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-medium text-rose-700 hover:text-rose-900"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}

export function PredictionResultsPanel({ result }) {
  if (!result) return null;

  const isHighRisk = result.predicted_class === 1;
  const probPct = Number(result.default_probability_percent);
  const threshPct = Number(result.threshold_percent);
  const clampedProb = Math.min(100, Math.max(0, probPct));
  const clampedThresh = Math.min(100, Math.max(0, threshPct));

  return (
    <Card className="overflow-hidden">
      <div
        className={`px-6 py-4 border-b flex flex-wrap items-center justify-between gap-3 ${
          isHighRisk
            ? 'bg-rose-50/90 border-rose-200'
            : 'bg-emerald-50/90 border-emerald-200'
        }`}
      >
        <div className="flex items-center gap-3">
          {isHighRisk ? (
            <div className="p-2 rounded-lg bg-rose-100 text-rose-700">
              <ShieldAlert className="w-6 h-6" />
            </div>
          ) : (
            <div className="p-2 rounded-lg bg-emerald-100 text-emerald-700">
              <ShieldCheck className="w-6 h-6" />
            </div>
          )}
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Risk Classification Result
            </p>
            <h3
              className={`text-xl font-bold ${
                isHighRisk ? 'text-rose-800' : 'text-emerald-800'
              }`}
            >
              {result.risk_classification} — {result.predicted_label}
            </h3>
          </div>
        </div>
        <span
          className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border ${
            isHighRisk
              ? 'bg-rose-600 text-white border-rose-700'
              : 'bg-emerald-600 text-white border-emerald-700'
          }`}
        >
          Class {result.predicted_class}
        </span>
      </div>

      <div className="p-6 space-y-6">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/80">
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">
              Calibrated Default Prob.
            </p>
            <p
              className={`text-3xl font-extrabold mt-1 tabular-nums ${
                isHighRisk ? 'text-rose-600' : 'text-emerald-600'
              }`}
            >
              {probPct.toFixed(2)}%
            </p>
            <p className="text-xs text-slate-500 mt-1 tabular-nums">
              Raw probability: {result.default_probability.toFixed(4)}
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/80">
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">
              Optimized Threshold
            </p>
            <p className="text-3xl font-extrabold text-[#0B162C] mt-1 tabular-nums">
              {threshPct.toFixed(2)}%
            </p>
            <p className="text-xs text-slate-500 mt-1 tabular-nums">
              Saved cutoff: {result.threshold.toFixed(4)}
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200/80">
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">
              Predicted Target
            </p>
            <p className="text-lg font-bold text-slate-900 mt-2">{result.predicted_label}</p>
            <p className="text-xs text-slate-500 mt-1">
              {isHighRisk
                ? `Exceeds threshold (+${(probPct - threshPct).toFixed(2)} pp)`
                : `Below threshold (-${(threshPct - probPct).toFixed(2)} pp)`}
            </p>
          </div>
        </div>

        {/* Threshold Probability Spectrum Visualization */}
        <div className="p-4 rounded-xl border border-slate-200 bg-white">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600 mb-3">
            <span>Probability Scale vs. Optimized Classification Threshold</span>
            <span className="tabular-nums font-semibold text-slate-900">
              {probPct.toFixed(2)}% vs {threshPct.toFixed(2)}% cutoff
            </span>
          </div>

          <div className="relative h-7 rounded-lg bg-slate-100 overflow-visible border border-slate-200">
            {/* Low Risk Zone */}
            <div
              className="absolute inset-y-0 left-0 bg-emerald-100/70 rounded-l-lg"
              style={{ width: `${clampedThresh}%` }}
            />
            {/* High Risk Zone */}
            <div
              className="absolute inset-y-0 right-0 bg-rose-100/70 rounded-r-lg"
              style={{ width: `${100 - clampedThresh}%` }}
            />
            {/* Filled Probability Bar */}
            <div
              className={`absolute inset-y-1 left-1 rounded-md transition-all duration-500 ${
                isHighRisk ? 'bg-rose-600' : 'bg-emerald-600'
              }`}
              style={{ width: `calc(${clampedProb}% - 4px)`, minWidth: '6px' }}
            />
            {/* Threshold Marker Line */}
            <div
              className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-[#0B162C] z-10"
              style={{ left: `${clampedThresh}%` }}
            >
              <span className="absolute -top-5 -translate-x-1/2 px-1.5 py-0.5 rounded bg-[#0B162C] text-white text-[10px] font-semibold whitespace-nowrap tabular-nums">
                Cutoff {threshPct.toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="flex justify-between text-[11px] text-slate-500 mt-2 tabular-nums">
            <span>0% (No Default)</span>
            <span>Low Risk (&lt; {threshPct.toFixed(2)}%)</span>
            <span>High Risk (&ge; {threshPct.toFixed(2)}%)</span>
            <span>100%</span>
          </div>
        </div>

        {/* Mandatory Disclaimer */}
        <div className="rounded-lg bg-blue-50/70 border border-blue-200/80 p-3.5 flex items-start gap-2.5 text-xs text-slate-700 leading-relaxed">
          <Info className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
          <p>
            <strong className="text-slate-900">Analytical Disclaimer:</strong> {result.disclaimer}
          </p>
        </div>
      </div>
    </Card>
  );
}

export function LocalShapPanel({ explanation, loading }) {
  if (loading) {
    return (
      <Card className="p-6">
        <div className="flex items-center gap-3 text-sm text-slate-600">
          <div className="w-4 h-4 border-2 border-blue-600 border-t-transparent rounded-full animate-spin" />
          Computing TreeSHAP feature attributions across all 5 calibrated XGBoost folds...
        </div>
      </Card>
    );
  }

  if (!explanation) return null;

  const chartData = [...explanation.grouped_contributions]
    .sort((a, b) => b.abs_shap - a.abs_shap)
    .map((item) => ({
      name: item.label.replace(' ($)', '').replace(' (years)', '').replace(' (%)', ''),
      shap: item.shap_value,
      inputValue: item.input_value,
      fullLabel: item.label,
    }));

  return (
    <Card className="overflow-hidden">
      <CardHeader
        title="Local SHAP Explanation (Applicant Attribution)"
        subtitle={`${explanation.method} • Base log-odds: ${explanation.base_value.toFixed(3)} → Model margin: ${explanation.model_margin.toFixed(3)}`}
      />

      <div className="p-6 space-y-6">
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 6, right: 28, left: 16, bottom: 6 }}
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
                width={150}
                tick={{ fontSize: 11, fill: '#1e293b', fontWeight: 500 }}
              />
              <ReferenceLine x={0} stroke="#0f172a" strokeWidth={1.5} />
              <Tooltip
                formatter={(value) => [
                  `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(4)} log-odds`,
                  'SHAP Impact',
                ]}
                labelFormatter={(label, payload) => {
                  const row = payload?.[0]?.payload;
                  return row ? `${row.fullLabel}: ${row.inputValue}` : label;
                }}
                contentStyle={{
                  borderRadius: '0.5rem',
                  border: '1px solid #cbd5e1',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="shap" radius={[4, 4, 4, 4]}>
                {chartData.map((entry, idx) => (
                  <Cell
                    key={`cell-${idx}`}
                    fill={entry.shap >= 0 ? '#dc2626' : '#059669'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-xl border border-rose-200 bg-rose-50/40 p-4">
            <div className="flex items-center gap-2 text-rose-800 font-semibold text-sm mb-3">
              <ArrowUpRight className="w-4 h-4" />
              Factors Increasing Default Risk
            </div>
            {explanation.risk_increasing_factors.length === 0 ? (
              <p className="text-xs text-slate-500">No features increased default risk.</p>
            ) : (
              <ul className="space-y-2">
                {explanation.risk_increasing_factors.slice(0, 5).map((item) => (
                  <li
                    key={item.feature}
                    className="flex items-center justify-between text-xs bg-white px-3 py-2 rounded-lg border border-rose-100"
                  >
                    <div>
                      <span className="font-medium text-slate-800">{item.label}</span>
                      <span className="text-slate-500 ml-1.5">({item.input_value})</span>
                    </div>
                    <span className="font-bold text-rose-600 tabular-nums">
                      +{item.shap_value.toFixed(4)}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4">
            <div className="flex items-center gap-2 text-emerald-800 font-semibold text-sm mb-3">
              <ArrowDownRight className="w-4 h-4" />
              Factors Decreasing Default Risk
            </div>
            {explanation.risk_decreasing_factors.length === 0 ? (
              <p className="text-xs text-slate-500">No features decreased default risk.</p>
            ) : (
              <ul className="space-y-2">
                {explanation.risk_decreasing_factors.slice(0, 5).map((item) => (
                  <li
                    key={item.feature}
                    className="flex items-center justify-between text-xs bg-white px-3 py-2 rounded-lg border border-emerald-100"
                  >
                    <div>
                      <span className="font-medium text-slate-800">{item.label}</span>
                      <span className="text-slate-500 ml-1.5">({item.input_value})</span>
                    </div>
                    <span className="font-bold text-emerald-600 tabular-nums">
                      {item.shap_value.toFixed(4)}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
}

export function WorkflowSteps() {
  const steps = [
    {
      num: '01',
      title: 'Data Validation & Cleaning',
      desc: 'Removed duplicates and extreme outliers from 32,581 records (age 18–100, employment length ≤ age & ≤ 60), leaving 31,525 valid rows.',
    },
    {
      num: '02',
      title: 'Preprocessing Pipeline',
      desc: 'Stratified 80/20 split with median numeric imputation and constant + One-Hot categorical encoding (26 model features).',
    },
    {
      num: '03',
      title: 'Model Selection & Tuning',
      desc: 'Compared Logistic Regression vs. XGBoost via 5-fold Stratified CV, then tuned XGBClassifier using 150-iteration RandomizedSearchCV.',
    },
    {
      num: '04',
      title: 'Calibration & Thresholding',
      desc: 'Applied 5-fold Sigmoid (Platt) calibration and maximized F1 on the Precision-Recall curve to select threshold 0.5666.',
    },
    {
      num: '05',
      title: 'SHAP Explainability',
      desc: 'Integrated TreeSHAP global feature importance and local applicant-level log-odds attributions for transparent risk review.',
    },
  ];

  return (
    <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
      {steps.map((step) => (
        <div
          key={step.num}
          className="p-4 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col justify-between"
        >
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-bold text-blue-600 bg-blue-50 px-2 py-0.5 rounded">
                Step {step.num}
              </span>
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
            </div>
            <h4 className="text-sm font-semibold text-slate-900">{step.title}</h4>
            <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{step.desc}</p>
          </div>
        </div>
      ))}
    </div>
  );
}
