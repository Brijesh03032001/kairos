import React from "react";

/**
 * The Kairos mark: a K whose arms meet at one bright point. Kairos is the Greek word for the right,
 * opportune moment, which is what the product finds: the exact second inside a video.
 */
export function LogoMark({ size = 28, className }: { size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true" className={className}>
      <defs>
        <linearGradient id="kairos-gold" x1="4" y1="2" x2="28" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#FDE68A" />
          <stop offset="1" stopColor="#F59E0B" />
        </linearGradient>
      </defs>
      <rect x="1.5" y="1.5" width="29" height="29" rx="9.5" fill="#111113" stroke="url(#kairos-gold)" strokeWidth="1.4" />
      <path d="M10.5 8.5v15" stroke="url(#kairos-gold)" strokeWidth="2.8" strokeLinecap="round" />
      <path d="M22 8.5 14 16l8 7.5" stroke="url(#kairos-gold)" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="14" cy="16" r="2.1" fill="#FFFBEB" />
    </svg>
  );
}

export function Wordmark({ compact = false }: { compact?: boolean }) {
  return (
    <span className="flex items-center gap-2.5">
      <LogoMark />
      <span className="text-left leading-none">
        <span className="block text-[17px] font-semibold tracking-tight text-zinc-50">Kairos</span>
        {!compact && <span className="mt-0.5 hidden text-[10px] font-medium uppercase tracking-[0.18em] text-amber-300/70 sm:block">the right moment</span>}
      </span>
    </span>
  );
}
