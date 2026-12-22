import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  Compass,
  FlaskConical,
  Moon,
  ShieldAlert,
  Sun,
} from 'lucide-react';
import { BUNDLED_DATASETS } from './data/bundledDatasets';
import { DEFAULT_BACKTEST_CONFIG, runFullBacktest } from './engine/backtest';
import type { BacktestConfig, MarketDataset } from './types/finance';
import { BrandLogo } from './components/BrandLogo';
import { OverviewTab } from './components/OverviewTab';
import { RegimeTab } from './components/RegimeTab';
import { ResearchTab } from './components/ResearchTab';
import { FailureModesTab } from './components/FailureModesTab';
import { DiagnosticTab } from './components/DiagnosticTab';

type TabId = 'overview' | 'regimes' | 'research' | 'failures' | 'diagnostic';

function getInitialUrlState(): { tab: TabId; theme: 'light' | 'dark' } {
  if (typeof window === 'undefined') return { tab: 'overview', theme: 'light' };
  const params = new URLSearchParams(window.location.search);
  const rawTab = params.get('tab');
  const validTabs: TabId[] = ['overview', 'regimes', 'research', 'failures', 'diagnostic'];
  const tab = validTabs.includes(rawTab as TabId) ? (rawTab as TabId) : 'overview';
  const theme = params.get('theme') === 'dark' ? 'dark' : 'light';
  return { tab, theme };
}

export default function App() {
  const init = useMemo(() => getInitialUrlState(), []);
  const [theme, setTheme] = useState<'light' | 'dark'>(init.theme);
  const [audienceMode, setAudienceMode] = useState<'plain' | 'quant'>('plain');
  const [activeTab, setActiveTab] = useState<TabId>(init.tab);
  const [datasetKey, setDatasetKey] = useState<'benchmark_10y' | 'stress_ood_2026' | 'custom'>(
    'benchmark_10y',
  );
  const [customDataset, setCustomDataset] = useState<MarketDataset | null>(null);
  const [config, setConfig] = useState<BacktestConfig>(DEFAULT_BACKTEST_CONFIG);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const activeDataset: MarketDataset = useMemo(() => {
    if (datasetKey === 'custom' && customDataset) return customDataset;
    if (datasetKey === 'stress_ood_2026') return BUNDLED_DATASETS.stressOod;
    return BUNDLED_DATASETS.primary10y;
  }, [datasetKey, customDataset]);

  const report = useMemo(
    () => runFullBacktest(activeDataset, config),
    [activeDataset, config],
  );

  const handleTriggerScenario = (
    scenario: 'ood_stress' | 'high_friction' | 'no_regime' | 'reset',
  ) => {
    if (scenario === 'ood_stress') {
      setDatasetKey('stress_ood_2026');
      setConfig(DEFAULT_BACKTEST_CONFIG);
    } else if (scenario === 'high_friction') {
      setDatasetKey('benchmark_10y');
      setConfig({ ...DEFAULT_BACKTEST_CONFIG, commissionBps: 50, slippageScale: 2.0 });
    } else if (scenario === 'no_regime') {
      setDatasetKey('benchmark_10y');
      setConfig({ ...DEFAULT_BACKTEST_CONFIG, useRegimeConditioning: false });
    } else {
      setDatasetKey('benchmark_10y');
      setConfig(DEFAULT_BACKTEST_CONFIG);
    }
    setActiveTab('overview');
  };

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Backtest Lab', icon: <BarChart3 size={15} /> },
    { id: 'regimes', label: 'Regime Intelligence', icon: <Activity size={15} /> },
    { id: 'research', label: 'Research & Benchmarks', icon: <FlaskConical size={15} /> },
    { id: 'failures', label: 'Failure Modes & Limits', icon: <ShieldAlert size={15} /> },
    { id: 'diagnostic', label: 'Portfolio Diagnostic', icon: <Compass size={15} /> },
  ];

  return (
    <div className="app-shell">
      {/* Mandatory Honest Educational Banner */}
      <div className="edu-banner">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className="edu-pill">
            <AlertTriangle size={12} /> EDUCATIONAL SIMULATION ONLY
          </span>
          <span>
            <strong>Not personalized investment advice.</strong> Open calibrated datasets or local public CSVs — simulated performance never guarantees future returns.
          </span>
        </div>
        <span className="mono" style={{ fontSize: 11, color: '#94A3B8' }}>
          Zero Look-Ahead Verified · Local-Only Execution
        </span>
      </div>

      {/* Sticky Header */}
      <header className="top-header">
        <div className="header-inner">
          <BrandLogo size={40} showTagline />

          <div className="header-controls">
            {/* Plain English vs Quant Mode Toggle */}
            <div className="seg-group" role="group" aria-label="Explanation mode">
              <button
                type="button"
                className={`seg-btn ${audienceMode === 'plain' ? 'active' : ''}`}
                onClick={() => setAudienceMode('plain')}
              >
                <BookOpen size={13} /> Plain English
              </button>
              <button
                type="button"
                className={`seg-btn ${audienceMode === 'quant' ? 'active' : ''}`}
                onClick={() => setAudienceMode('quant')}
              >
                <FlaskConical size={13} /> Quant Detail
              </button>
            </div>

            {/* Light / Dark Theme Toggle */}
            <button
              type="button"
              className="btn"
              aria-label="Toggle color theme"
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            >
              {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
              {theme === 'light' ? 'Dark' : 'Light'}
            </button>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav className="tab-bar" aria-label="Primary navigation">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`tab-btn ${activeTab === t.id ? 'active' : ''}`}
              onClick={() => setActiveTab(t.id)}
            >
              {t.icon}
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      {/* Active Workspace View */}
      <main className="main-content">
        {activeTab === 'overview' && (
          <OverviewTab
            report={report}
            config={config}
            setConfig={setConfig}
            datasetKey={datasetKey}
            onSelectPresetDataset={(k) => setDatasetKey(k)}
            onLoadCustomDataset={(ds) => {
              setCustomDataset(ds);
              setDatasetKey('custom');
            }}
            audienceMode={audienceMode}
          />
        )}

        {activeTab === 'regimes' && (
          <RegimeTab report={report} audienceMode={audienceMode} />
        )}

        {activeTab === 'research' && (
          <ResearchTab
            dataset={activeDataset}
            config={config}
            report={report}
            audienceMode={audienceMode}
          />
        )}

        {activeTab === 'failures' && (
          <FailureModesTab report={report} onTriggerScenario={handleTriggerScenario} />
        )}

        {activeTab === 'diagnostic' && (
          <DiagnosticTab
            dataset={activeDataset}
            report={report}
            commissionBps={config.commissionBps}
          />
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <div>
            <strong>VeriFolio</strong> · Open-Source MIT Educational AI Finance Research Lab · Built for{' '}
            <em>AI in Finance: Investing &amp; Financial Decisions</em>
          </div>
          <div className="mono">
            Engine: Causal 3-State Gaussian HMM + Ledoit-Wolf + ERC Risk Parity + DSR/Block Bootstrap
          </div>
        </div>
      </footer>
    </div>
  );
}
