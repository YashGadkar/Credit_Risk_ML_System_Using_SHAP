import React, { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  ClipboardCheck,
  Home,
  Menu,
  ShieldCheck,
  X,
} from 'lucide-react';
import './index.css';
import { StatusPill } from './components.jsx';
import {
  AssessmentPage,
  ExplainabilityPage,
  HomePage,
  PerformancePage,
  SAMPLE_PROFILES,
} from './pages.jsx';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

const NAV_ITEMS = [
  { id: 'home', label: 'Dashboard', icon: Home },
  { id: 'assess', label: 'Risk Assessment', icon: ClipboardCheck },
  { id: 'explain', label: 'SHAP Explainability', icon: BrainCircuit },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
];

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    if (Array.isArray(detail)) {
      throw new Error(detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; '));
    }
    throw new Error(
      typeof detail === 'string'
        ? detail
        : detail?.error || `API request failed (${response.status})`
    );
  }
  return data;
}

export function App() {
  const [activeTab, setActiveTab] = useState('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [loadingHealth, setLoadingHealth] = useState(true);

  const [formData, setFormData] = useState({ ...SAMPLE_PROFILES.lowRisk.data });
  const [prediction, setPrediction] = useState(null);
  const [localExplanation, setLocalExplanation] = useState(null);
  const [loadingPredict, setLoadingPredict] = useState(false);
  const [loadingLocalShap, setLoadingLocalShap] = useState(false);
  const [assessError, setAssessError] = useState(null);

  const [performance, setPerformance] = useState(null);
  const [loadingPerf, setLoadingPerf] = useState(false);
  const [perfError, setPerfError] = useState(null);

  const [globalShap, setGlobalShap] = useState(null);
  const [loadingGlobalShap, setLoadingGlobalShap] = useState(false);
  const [globalShapError, setGlobalShapError] = useState(null);

  const fetchHealth = useCallback(async () => {
    setLoadingHealth(true);
    try {
      const data = await apiRequest('/health');
      setHealth(data);
    } catch {
      setHealth(null);
    } finally {
      setLoadingHealth(false);
    }
  }, []);

  const fetchPerformance = useCallback(async () => {
    setLoadingPerf(true);
    setPerfError(null);
    try {
      const data = await apiRequest('/model-performance');
      setPerformance(data);
    } catch (err) {
      setPerfError(err.message || 'Unable to load model evaluation metrics.');
    } finally {
      setLoadingPerf(false);
    }
  }, []);

  const fetchGlobalShap = useCallback(async () => {
    setLoadingGlobalShap(true);
    setGlobalShapError(null);
    try {
      const data = await apiRequest('/explain/global');
      setGlobalShap(data);
    } catch (err) {
      setGlobalShapError(err.message || 'Unable to load global SHAP feature importances.');
    } finally {
      setLoadingGlobalShap(false);
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    fetchPerformance();
  }, [fetchHealth, fetchPerformance]);

  useEffect(() => {
    if (activeTab === 'explain' && !globalShap && !loadingGlobalShap) {
      fetchGlobalShap();
    }
  }, [activeTab, globalShap, loadingGlobalShap, fetchGlobalShap]);

  const handlePredictSubmit = async (payload) => {
    setAssessError(null);
    setLoadingPredict(true);
    setLoadingLocalShap(true);
    setPrediction(null);
    setLocalExplanation(null);

    try {
      const predResult = await apiRequest('/predict', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      setPrediction(predResult);
      setLoadingPredict(false);

      const shapResult = await apiRequest('/explain', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      setLocalExplanation(shapResult);
    } catch (err) {
      setAssessError(err.message || 'Failed to score applicant. Please verify the API server.');
    } finally {
      setLoadingPredict(false);
      setLoadingLocalShap(false);
    }
  };

  const navigate = (tab) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#f4f7fb]">
      {/* Top Navigation */}
      <header className="sticky top-0 z-40 bg-[#0B162C] text-white border-b border-slate-800 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => navigate('home')}
            className="flex items-center gap-2.5 text-left cursor-pointer"
          >
            <div className="w-9 h-9 rounded-lg bg-blue-600 flex items-center justify-center shadow-inner">
              <ShieldCheck className="w-5 h-5 text-white" />
            </div>
            <div>
              <span className="font-bold text-sm sm:text-base tracking-tight block leading-none">
                CreditRisk ML
              </span>
              <span className="text-[11px] text-slate-400 hidden sm:block mt-0.5">
                Explainable Default Assessment
              </span>
            </div>
          </button>

          {/* Desktop Nav */}
          <nav className="hidden md:flex items-center gap-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => navigate(id)}
                  className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                    active
                      ? 'bg-blue-600 text-white shadow-xs'
                      : 'text-slate-300 hover:text-white hover:bg-white/10'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-3">
            <StatusPill healthy={Boolean(health?.model_loaded)} loading={loadingHealth} />
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Toggle navigation menu"
              className="md:hidden p-2 rounded-lg text-slate-300 hover:text-white hover:bg-white/10"
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Drawer */}
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-slate-800 bg-[#0F1E3A] px-4 py-3 space-y-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => navigate(id)}
                  className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-sm font-medium ${
                    active
                      ? 'bg-blue-600 text-white'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {label}
                </button>
              );
            })}
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-7">
        {activeTab === 'home' && (
          <HomePage onNavigate={navigate} health={health} performance={performance} />
        )}
        {activeTab === 'assess' && (
          <AssessmentPage
            formData={formData}
            setFormData={setFormData}
            onSubmit={handlePredictSubmit}
            prediction={prediction}
            explanation={localExplanation}
            loadingPredict={loadingPredict}
            loadingShap={loadingLocalShap}
            error={assessError}
            onClearError={() => setAssessError(null)}
          />
        )}
        {activeTab === 'explain' && (
          <ExplainabilityPage
            globalShap={globalShap}
            loadingGlobal={loadingGlobalShap}
            errorGlobal={globalShapError}
            onRetryGlobal={fetchGlobalShap}
            localExplanation={localExplanation}
            loadingLocal={loadingLocalShap}
            onNavigate={navigate}
          />
        )}
        {activeTab === 'performance' && (
          <PerformancePage
            performance={performance}
            loading={loadingPerf}
            error={perfError}
            onRetry={fetchPerformance}
          />
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            <Activity className="w-3.5 h-3.5 text-blue-600" />
            <span>
              Explainable Credit Risk Assessment System · Target:{' '}
              <code className="font-mono text-slate-700">loan_status</code> (0 = No Default, 1 =
              Loan Default)
            </span>
          </div>
          <span>ML Demonstration Only — Not Automated Credit Decisioning</span>
        </div>
      </footer>
    </div>
  );
}

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
