import React from 'react';

interface BrandLogoProps {
  size?: number;
  showTagline?: boolean;
}

export const BrandLogo: React.FC<BrandLogoProps> = ({ size = 40, showTagline = true }) => {
  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 11 }}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 128 128"
        fill="none"
        aria-label="VeriFolio Logo"
        style={{ flexShrink: 0, filter: 'drop-shadow(0 2px 6px rgba(5,150,105,0.2))' }}
      >
        <defs>
          <linearGradient id="vfl-bg" x1="8" y1="6" x2="120" y2="122" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#111E35" />
            <stop offset="100%" stopColor="#070D19" />
          </linearGradient>
          <linearGradient id="vfl-left" x1="26" y1="30" x2="64" y2="98" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38BDF8" />
            <stop offset="100%" stopColor="#0D9488" />
          </linearGradient>
          <linearGradient id="vfl-right" x1="56" y1="98" x2="104" y2="26" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#059669" />
            <stop offset="55%" stopColor="#10B981" />
            <stop offset="100%" stopColor="#6EE7B7" />
          </linearGradient>
          <linearGradient id="vfl-gold" x1="54" y1="22" x2="74" y2="46" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FEF08A" />
            <stop offset="55%" stopColor="#EAB308" />
            <stop offset="100%" stopColor="#CA8A04" />
          </linearGradient>
          <linearGradient id="vfl-border" x1="0" y1="0" x2="128" y2="128" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#34D399" stopOpacity="0.55" />
            <stop offset="50%" stopColor="#EAB308" stopOpacity="0.4" />
            <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.4" />
          </linearGradient>
        </defs>
        <rect
          x="4"
          y="4"
          width="120"
          height="120"
          rx="28"
          fill="url(#vfl-bg)"
          stroke="url(#vfl-border)"
          strokeWidth="2.8"
        />
        <path
          d="M24 66 Q64 56 104 66"
          stroke="#334155"
          strokeWidth="1.6"
          strokeDasharray="3 4"
          strokeLinecap="round"
        />
        <path d="M26 36 L44 36 L64 81 L55 97 L26 36 Z" fill="url(#vfl-left)" />
        <path
          d="M55 97 L64 81 L88 30 L105 30 L68 102 C65.5 106.5 58.5 106.5 55 97 Z"
          fill="url(#vfl-right)"
        />
        <path d="M55 97 L64 81 L70 93 Z" fill="#064E3B" fillOpacity="0.55" />
        <path d="M64 21 L73 33 L64 45 L55 33 Z" fill="url(#vfl-gold)" />
        <path d="M64 21 L73 33 L64 33 Z" fill="#FEF9C3" fillOpacity="0.45" />
      </svg>
      <div style={{ display: 'flex', flexDirection: 'column', lineHeight: 1.1 }}>
        <div style={{ fontSize: 21, fontWeight: 800, letterSpacing: '-0.03em' }}>
          <span style={{ color: 'var(--ink)' }}>Veri</span>
          <span style={{ color: 'var(--brand)' }}>Folio</span>
        </div>
        {showTagline && (
          <span
            className="mono"
            style={{
              fontSize: 9.8,
              letterSpacing: '0.11em',
              color: 'var(--ink-muted)',
              fontWeight: 600,
              marginTop: 2,
            }}
          >
            VERIFY BEFORE YOU ALLOCATE
          </span>
        )}
      </div>
    </div>
  );
};
