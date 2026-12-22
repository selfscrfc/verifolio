export interface AssetMeta {
  symbol: string;
  name: string;
  assetClass: 'Equity' | 'Bond' | 'Commodity' | 'Cash' | string;
  halfSpreadBps: number;
  impactCoeff: number;
  color: string;
}

export interface EmpiricalMoment {
  cagr: number;
  annVol: number;
  skewness: number;
  excessKurtosis: number;
  sqRetAutocorr1: number;
}

export interface MarketDataset {
  id: string;
  name: string;
  description: string;
  seed?: number;
  dates: string[];
  prices: number[][]; // [dayIndex][assetIndex]
  trueRegimes?: string[];
  empiricalMoments?: Record<string, EmpiricalMoment>;
  assets?: AssetMeta[];
}

export interface BundledDatasetsPayload {
  assets: AssetMeta[];
  primary10y: MarketDataset;
  stressOod: MarketDataset;
}

export interface BacktestConfig {
  warmupDays: number;          // minimum causal history before first OOS day (default 252)
  rebalanceEveryDays: number;  // trading days between rebalances (default 21 = monthly)
  targetVolatility: number;    // annualized target portfolio vol (default 0.095 = 9.5%)
  commissionBps: number;       // explicit extra commission/brokerage fee in bps (default 5)
  slippageScale: number;       // multiplier on volatility-impact slippage (default 1.0)
  useLedoitWolf: boolean;      // ablation toggle: analytical Ledoit-Wolf shrinkage
  useRegimeConditioning: boolean; // ablation toggle: causal HMM posterior mixture covariance
  useUncertaintyDamping: boolean; // ablation toggle: Shannon entropy damping of active tilts
  useTurnoverPenalty: boolean; // ablation toggle: L1 friction-aware rebalance blending
  maxAssetWeight: number;      // cap per single asset (default 0.45)
  momentumTiltStrength: number; // active momentum tilt weight (default 0.25)
  turnoverPenaltyLambda: number; // turnover damping strength (default 0.35)
  numTrialsTested: number;     // for Deflated Sharpe Ratio multiple-testing adjustment (default 12)
  bootstrapSamples: number;    // stationary block bootstrap resamples (default 400)
  bootstrapSeed: number;       // deterministic seed for bootstrap CIs
}

export interface BootstrapCI {
  point: number;
  lower95: number;
  upper95: number;
}

export interface StrategyMetrics {
  name: string;
  key: string;
  isCausal: boolean;
  cagrNet: number;
  cagrGross: number;
  annVolNet: number;
  sharpeNet: number;
  sharpeGross: number;
  sortinoNet: number;
  calmarNet: number;
  maxDrawdownNet: number;
  maxDrawdownDurationDays: number;
  var95Daily: number;
  cvar95Daily: number;
  annualizedTurnover: number;
  totalCostDragBpsPerYear: number;
  hitRateMonthly: number;
  upsideCaptureVsBench: number;
  downsideCaptureVsBench: number;
  deflatedSharpeProb: number;
  sharpeCI: BootstrapCI;
  cagrCI: BootstrapCI;
  deltaSharpeVs6040CI?: BootstrapCI;
  deltaSharpeVsEqWeightCI?: BootstrapCI;
}

export interface RegimeObservation {
  date: string;
  dayIndex: number;
  probs: [number, number, number]; // [Calm, Inflation/Dispersion, Stress/Crisis]
  dominantRegime: 0 | 1 | 2;
  entropyNormalized: number; // 0..1
  rollingVol21: number;
  rollingAvgCorr63: number;
  stockBondCorr63: number;
  marketDrawdown63: number;
  trueRegime?: string;
}

export interface RebalanceDecision {
  date: string;
  dayIndex: number;
  regimeProbs: [number, number, number];
  entropyNormalized: number;
  forecastVol: number;
  volScaleFactor: number;
  turnoverOneWay: number;
  transactionCostBps: number;
  weights: number[];
  shrinkageAlpha: number;
  explanationPlain: string;
  explanationQuant: string;
}

export interface StrategySeries {
  key: string;
  name: string;
  isCausal: boolean;
  equityNet: number[];
  equityGross: number[];
  drawdownNet: number[];
  dailyReturnsNet: number[];
  dailyReturnsGross: number[];
  weightsHistory: number[][]; // per OOS day
  metrics: StrategyMetrics;
}

export interface RegimeStratifiedRow {
  regime: string;
  days: number;
  verifolioAnnRet: number;
  verifolioAnnVol: number;
  verifolioSharpe: number;
  bench6040AnnRet: number;
  bench6040Sharpe: number;
  eqWeightAnnRet: number;
  spyAnnRet: number;
  verifolioOutperforms6040: boolean;
}

export interface AblationRow {
  variant: string;
  description: string;
  cagrNet: number;
  annVolNet: number;
  sharpeNet: number;
  maxDrawdownNet: number;
  annualizedTurnover: number;
  deltaSharpeVsFull: number;
}

export interface CostSensitivityPoint {
  commissionBps: number;
  verifolioSharpe: number;
  verifolioCagr: number;
  markowitzSharpe: number;
  eqWeightSharpe: number;
  bench6040Sharpe: number;
}

export interface BacktestReport {
  datasetId: string;
  datasetName: string;
  oosStartDate: string;
  oosEndDate: string;
  oosTradingDays: number;
  warmupDays: number;
  config: BacktestConfig;
  assets: AssetMeta[];
  oosDates: string[];
  strategies: Record<string, StrategySeries>;
  regimeTimeline: RegimeObservation[];
  decisions: RebalanceDecision[];
  regimeStratified: RegimeStratifiedRow[];
  regimeDetectionAudit: {
    crisisRecall: number;
    stressPrecision: number;
    brierScoreStress: number;
    meanDetectionLagDays: number;
  };
  leakageAudit: {
    causalSharpe: number;
    leakyOracleSharpe: number;
    phantomSharpeInflation: number;
    causalMaxDD: number;
    leakyOracleMaxDD: number;
  };
}

export interface PortfolioDiagnosticResult {
  weights: number[];
  cagrNet: number;
  annVolNet: number;
  sharpeNet: number;
  maxDrawdownNet: number;
  cvar95Daily: number;
  effectiveAssetCount: number; // 1 / sum(w_i^2)
  diversificationRatio: number;
  equityWeight: number;
  inflationShockReturn: number;
  crisisShockReturn: number;
  annualFeeDragBps: number;
  equityCurve: number[];
  drawdownCurve: number[];
  warnings: { severity: 'high' | 'medium' | 'info'; title: string; detail: string }[];
}
