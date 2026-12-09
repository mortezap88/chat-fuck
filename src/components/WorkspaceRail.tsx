import { useEffect, useRef, useState } from 'react';
import {
  Brain,
  ChevronDown,
  Gauge,
  Globe,
  History,
  Settings,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type { GeminiModel, ThinkingLevel } from '../types/talk';
import type { TokenBudgetMetrics } from '../hooks/useTokenBudgetMetrics';

interface WorkspaceRailProps {
  showSessionButton: boolean;
  onOpenSessionDrawer: () => void;
  webSearchArmed: boolean;
  onToggleWebSearch: () => void;
  ttsEnabled: boolean;
  onToggleTts: () => void;
  geminiModel?: GeminiModel;
  thinkingLevel: ThinkingLevel;
  onSelectThinkingLevel: (level: ThinkingLevel) => void;
  tokenMetrics: TokenBudgetMetrics;
  onOpenSettings: () => void;
}

export function WorkspaceRail({
  showSessionButton,
  onOpenSessionDrawer,
  webSearchArmed,
  onToggleWebSearch,
  ttsEnabled,
  onToggleTts,
  thinkingLevel,
  onSelectThinkingLevel,
  tokenMetrics,
  onOpenSettings,
}: WorkspaceRailProps) {
  const [isTokensOpen, setIsTokensOpen] = useState(false);
  const [isTokenBreakdownOpen, setIsTokenBreakdownOpen] = useState(false);
  const tokensContainerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isTokensOpen) return;

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (
        tokensContainerRef.current &&
        !tokensContainerRef.current.contains(target)
      ) {
        setIsTokensOpen(false);
        setIsTokenBreakdownOpen(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setIsTokensOpen(false);
        setIsTokenBreakdownOpen(false);
      }
    };

    window.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isTokensOpen]);

  const isThinkingOn = thinkingLevel === 'high' || thinkingLevel === 'xhigh';

  const {
    displayTotalTokens,
    maxTokens,
    usagePct,
    isSyncingTokens,
    isExactCount,
    effectiveDraftTokens,
    tokenBreakdown,
    lastReplyUsage,
    webSearchArmed: metricsWebSearchArmed,
  } = tokenMetrics;

  const isHighUsage = usagePct >= 85;
  const isMediumUsage = usagePct >= 60 && usagePct < 85;

  const tokenExpanderBorderClass = isHighUsage
    ? 'border-rose-300 dark:border-rose-700 bg-rose-50/95 dark:bg-rose-950/85 text-rose-700 dark:text-rose-300'
    : isMediumUsage
    ? 'border-amber-300 dark:border-amber-700 bg-amber-50/95 dark:bg-amber-950/85 text-amber-800 dark:text-amber-300'
    : isTokensOpen
    ? 'border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 text-slate-800 dark:text-slate-100'
    : 'border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 text-slate-600 dark:text-slate-300';

  return (
    <div className="absolute top-3 inset-x-3 z-30 flex items-center justify-between gap-2 pointer-events-none select-none">
      <div className="flex items-center gap-1.5 pointer-events-auto">
        {showSessionButton ? (
          <button
            type="button"
            onClick={onOpenSessionDrawer}
            aria-label="Open Chat Manager"
            aria-expanded={false}
            title="Chat Manager"
            className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 backdrop-blur-xs shadow-xs text-slate-600 dark:text-slate-300 opacity-40 hover:opacity-100 focus-visible:opacity-100 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white transition-all duration-200 shrink-0 focus-visible:outline-2 focus-visible:outline-sky-600"
          >
            <History className="w-4 h-4" />
          </button>
        ) : null}

        <button
          type="button"
          onClick={onOpenSettings}
          aria-label="Open Settings"
          title="Settings"
          className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 backdrop-blur-xs shadow-xs text-slate-600 dark:text-slate-300 opacity-40 hover:opacity-100 focus-visible:opacity-100 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white transition-all duration-200 shrink-0 focus-visible:outline-2 focus-visible:outline-sky-600"
        >
          <Settings className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onToggleWebSearch}
          aria-label="Web search"
          aria-pressed={webSearchArmed}
          title="Toggle Tavily web search for next message"
          className={`h-9 w-9 inline-flex items-center justify-center rounded-lg border backdrop-blur-xs shadow-xs opacity-40 hover:opacity-100 focus-visible:opacity-100 transition-all duration-200 shrink-0 focus-visible:outline-2 focus-visible:outline-sky-600 ${
            webSearchArmed
              ? 'bg-sky-50 dark:bg-sky-950/80 border-sky-300 dark:border-sky-700 text-sky-700 dark:text-sky-300'
              : 'border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white'
          }`}
        >
          <Globe className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onToggleTts}
          aria-label={ttsEnabled ? 'Disable spoken TTS replies' : 'Enable spoken TTS replies'}
          aria-pressed={!ttsEnabled}
          title={
            ttsEnabled
              ? 'Spoken replies (TTS): On — click to disable (Listen & Think only)'
              : 'Spoken replies (TTS): Off (Listen & Think only) — click to enable'
          }
          className={`h-9 w-9 inline-flex items-center justify-center rounded-lg border backdrop-blur-xs shadow-xs opacity-40 hover:opacity-100 focus-visible:opacity-100 transition-all duration-200 shrink-0 focus-visible:outline-2 focus-visible:outline-sky-600 ${
            ttsEnabled
              ? 'border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white'
              : 'bg-amber-50/90 dark:bg-amber-950/75 border-amber-300 dark:border-amber-700 text-amber-700 dark:text-amber-300 hover:bg-amber-100/80 dark:hover:bg-amber-900/60'
          }`}
        >
          {ttsEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
        </button>

        <button
          type="button"
          onClick={() => onSelectThinkingLevel(isThinkingOn ? 'low' : 'high')}
          aria-label={isThinkingOn ? 'Thinking: On (High)' : 'Thinking: Off (Low)'}
          aria-pressed={isThinkingOn}
          title={
            isThinkingOn
              ? 'Thinking: On (High) — click to turn off (Low)'
              : 'Thinking: Off (Low) — click to turn on (High)'
          }
          className={`h-9 w-9 inline-flex items-center justify-center rounded-lg border backdrop-blur-xs shadow-xs opacity-40 hover:opacity-100 focus-visible:opacity-100 transition-all duration-200 shrink-0 focus-visible:outline-2 focus-visible:outline-sky-600 ${
            isThinkingOn
              ? 'bg-sky-50 dark:bg-sky-950/80 border-sky-300 dark:border-sky-700 text-sky-700 dark:text-sky-300'
              : 'border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white'
          }`}
        >
          <Brain className="w-4 h-4" />
        </button>
      </div>

      {/* Tokens Expander anchored on the far right, expanding smoothly leftward */}
      <div className="ml-auto flex items-center pointer-events-auto">
        <div ref={tokensContainerRef} className="relative h-9 w-9 shrink-0">
          <div
            data-testid="tokens-expander"
            data-expanded={isTokensOpen ? 'true' : 'false'}
            className={`absolute right-0 top-0 h-9 w-max inline-flex items-center rounded-lg border backdrop-blur-xs overflow-hidden transition-all duration-200 ease-out origin-right ${tokenExpanderBorderClass} ${
              isTokensOpen
                ? 'z-50 opacity-100 shadow-md pl-1.5'
                : 'z-40 opacity-40 hover:opacity-100 focus-within:opacity-100 shadow-xs'
            }`}
          >
            <div
              aria-hidden={!isTokensOpen}
              className={`grid transition-[grid-template-columns,opacity,visibility] duration-200 ease-out ${
                isTokensOpen
                  ? 'grid-cols-[1fr] opacity-100 visible'
                  : 'grid-cols-[0fr] opacity-0 invisible pointer-events-none'
              }`}
            >
              <div className="min-w-0 overflow-hidden flex items-center gap-1.5 whitespace-nowrap">
                <button
                  type="button"
                  tabIndex={isTokensOpen ? 0 : -1}
                  onClick={() => setIsTokenBreakdownOpen((v) => !v)}
                  aria-expanded={isTokenBreakdownOpen}
                  title="Show detailed token breakdown"
                  className="h-7 px-2 rounded-md inline-flex items-center gap-1.5 text-xs font-medium tabular-nums hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors focus-visible:outline-2 focus-visible:outline-sky-600"
                >
                  <span>
                    {displayTotalTokens.toLocaleString()} / {maxTokens.toLocaleString()}
                  </span>
                  <ChevronDown
                    className={`w-3.5 h-3.5 text-slate-400 transition-transform duration-150 ${
                      isTokenBreakdownOpen ? 'rotate-180 text-sky-500' : ''
                    }`}
                  />
                </button>
                <span className="h-4 w-px bg-slate-200 dark:bg-slate-700 shrink-0" />
              </div>
            </div>

            <button
              type="button"
              onClick={() => {
                setIsTokensOpen((prev) => {
                  const next = !prev;
                  if (!next) setIsTokenBreakdownOpen(false);
                  return next;
                });
              }}
              aria-label={`Tokens: ${displayTotalTokens.toLocaleString()} / ${maxTokens.toLocaleString()}`}
              aria-expanded={isTokensOpen}
              title={`Token budget: ${displayTotalTokens.toLocaleString()} / ${maxTokens.toLocaleString()}`}
              className={`h-full w-[34px] inline-flex items-center justify-center shrink-0 transition-colors focus-visible:outline-2 focus-visible:outline-sky-600 ${
                isHighUsage
                  ? 'text-rose-700 dark:text-rose-300 hover:bg-rose-100/70 dark:hover:bg-rose-900/50'
                  : isMediumUsage
                  ? 'text-amber-700 dark:text-amber-300 hover:bg-amber-100/70 dark:hover:bg-amber-900/50'
                  : 'hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <Gauge className="w-4 h-4" />
            </button>
          </div>

          {isTokensOpen && isTokenBreakdownOpen ? (
            <div
              role="dialog"
              aria-label="Next request token breakdown"
              className="absolute right-0 top-full mt-2 w-80 max-w-[calc(100vw-2rem)] rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-xl p-3.5 text-xs space-y-2.5 z-50"
            >
              <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-200 dark:border-slate-800">
                <span className="font-semibold text-slate-900 dark:text-slate-100">
                  Next Message Token Load
                </span>
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  {isSyncingTokens
                    ? 'Syncing…'
                    : isExactCount
                    ? 'Exact Gemini count'
                    : 'Live estimate'}
                </span>
              </div>

              <div className="space-y-1.5 text-slate-600 dark:text-slate-300 tabular-nums">
                <div className="flex items-center justify-between gap-2">
                  <span>System Prompt</span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {tokenBreakdown.systemAndLearnerTokens.toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Memory Packs ({tokenBreakdown.packCount})</span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {tokenBreakdown.memoryPacksTokens.toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>
                    Active Chat ({tokenBreakdown.historyMessageCount} msgs
                    {tokenBreakdown.historyImageCount > 0
                      ? `, ${tokenBreakdown.historyImageCount} img`
                      : ''}
                    )
                  </span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {tokenBreakdown.historyMessagesTokens.toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Notes</span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {tokenBreakdown.notesTokens.toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>
                    Textbook (text
                    {tokenBreakdown.textbookImageCount > 0
                      ? ` + ${tokenBreakdown.textbookImageCount} img`
                      : ''}
                    )
                  </span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {(
                      tokenBreakdown.textbookTextTokens +
                      tokenBreakdown.textbookImagesTokens
                    ).toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Saved Questions ({tokenBreakdown.questionCount})</span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {tokenBreakdown.questionsTokens.toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>
                    Current Draft
                    {tokenBreakdown.draftImageCount > 0
                      ? ` (+ ${tokenBreakdown.draftImageCount} img)`
                      : ''}
                  </span>
                  <span className="font-medium text-slate-900 dark:text-slate-100">
                    {effectiveDraftTokens.toLocaleString()}
                  </span>
                </div>
                {lastReplyUsage ? (
                  <div className="pt-1.5 border-t border-slate-100 dark:border-slate-800/80 flex items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                    <span>Last Reply Actual</span>
                    <span>
                      Output {lastReplyUsage.outputTokens.toLocaleString()} · Thinking{' '}
                      {lastReplyUsage.thinkingTokens.toLocaleString()}
                    </span>
                  </div>
                ) : null}
                {metricsWebSearchArmed ? (
                  <div className="text-[11px] text-sky-700 dark:text-sky-300">
                    + Live Tavily web search results will be added on send
                  </div>
                ) : null}
              </div>

              <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-1.5">
                <div className="flex items-center justify-between gap-2 font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                  <span>Total Pressure</span>
                  <span>
                    {displayTotalTokens.toLocaleString()} / {maxTokens.toLocaleString()} (
                    {usagePct.toFixed(1)}%)
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      isHighUsage
                        ? 'bg-rose-600'
                        : isMediumUsage
                        ? 'bg-amber-500'
                        : 'bg-sky-600'
                    }`}
                    style={{ width: `${Math.max(1, usagePct)}%` }}
                  />
                </div>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
