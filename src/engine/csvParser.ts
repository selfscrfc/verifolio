import type { AssetMeta, MarketDataset } from '../types/finance';

const PALETTE = [
  '#0F766E',
  '#0284C7',
  '#7C3AED',
  '#2563EB',
  '#D97706',
  '#EA580C',
  '#CA8A04',
  '#475569',
  '#059669',
  '#BE123C',
];

function inferAssetClass(symbol: string): AssetMeta['assetClass'] {
  const s = symbol.toUpperCase();
  if (/^(SHY|BIL|SGOV|CASH|TBILL|MMF|UST1)/.test(s)) return 'Cash';
  if (/^(TLT|IEF|AGG|BND|LQD|TIP|GOVT|BOND|UST)/.test(s)) return 'Bond';
  if (/^(GLD|IAU|SLV|DBC|GSG|GOLD|USO|COM)/.test(s)) return 'Commodity';
  return 'Equity';
}

/**
 * Parse a user-supplied public daily price CSV:
 *   Date,SPY,TLT,GLD,SHY
 *   2020-01-02,324.87,137.01,143.95,84.62
 * Validates minimum rows (>= 320 trading days for causal warmup + OOS), positive finite prices,
 * and rejects any malformed rows cleanly.
 */
export function parseCustomPricesCsv(csvText: string, fileName = 'custom_prices.csv'): MarketDataset {
  const lines = csvText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 321) {
    throw new Error(
      `CSV needs at least 320 daily rows (252-day causal warm-up + out-of-sample window); found ${Math.max(0, lines.length - 1)}.`,
    );
  }

  const header = lines[0].split(',').map((h) => h.trim());
  if (header.length < 3) {
    throw new Error('CSV must include a Date column plus at least 2 asset price columns.');
  }
  const symbols = header.slice(1).map((s) => s.replace(/[^A-Za-z0-9._-]/g, '') || 'ASSET');

  const dates: string[] = [];
  const prices: number[][] = [];

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(',').map((p) => p.trim());
    if (parts.length !== header.length) continue;
    const dateStr = parts[0];
    const rowVals: number[] = [];
    let valid = Boolean(dateStr);
    for (let j = 1; j < parts.length; j++) {
      const v = Number(parts[j]);
      if (!Number.isFinite(v) || v <= 0) {
        valid = false;
        break;
      }
      rowVals.push(v);
    }
    if (valid) {
      dates.push(dateStr);
      prices.push(rowVals);
    }
  }

  if (dates.length < 320) {
    throw new Error(
      `Only ${dates.length} valid positive-price rows parsed; need at least 320 rows.`,
    );
  }

  const assets: AssetMeta[] = symbols.map((symbol, idx) => {
    const assetClass = inferAssetClass(symbol);
    return {
      symbol,
      name: `${symbol} (Custom CSV)`,
      assetClass,
      halfSpreadBps: assetClass === 'Cash' ? 1.0 : 2.5,
      impactCoeff: assetClass === 'Cash' ? 0.04 : 0.12,
      color: PALETTE[idx % PALETTE.length],
    };
  });

  return {
    id: `custom_${fileName.replace(/[^a-zA-Z0-9]/g, '_')}`,
    name: `Custom CSV: ${fileName} (${dates.length - 1}d, ${symbols.length} assets)`,
    description: `User-uploaded public daily price series (${dates[0]} to ${dates[dates.length - 1]}). Processed strictly locally in your browser — never uploaded to any server.`,
    dates,
    prices,
    assets,
  };
}
