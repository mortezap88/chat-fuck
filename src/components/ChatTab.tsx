import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type DragEvent,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import { createPortal } from 'react-dom';
import {
  ArrowDown,
  Copy,
  FileText,
  Image as ImageIcon,
  Loader2,
  Mic,
  RotateCw,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import type {
  ChatAttachment,
  ChatMessage,
  StoredQuestion,
  TtsVoice,
} from '../types/talk';
import { classifyFileForIngestion } from '../utils/docExtractor';
import {
  splitAssistantMessageByQa,
  type ParsedQaSuggestion,
} from '../utils/qaParser';
import { computeComposerLayout } from '../utils/formatters';
import {
  formatVoiceDurationShort,
  pendingVoiceStore,
  type PendingVoiceRecording,
} from '../utils/pendingVoiceStore';
import { isRedoShortcut, isUndoShortcut } from '../utils/undoHistory';
import { RichInlineText, RichMessage, type WebImageSlotState } from './RichMessage';
import { ChatWaitingHero } from './ChatWaitingStage';
import { detectDominantDirection } from '../utils/pathwayLayout';
import {
  computeRmsLevel,
  downsampleFloat32,
  float32ToPcm16Bytes,
  uint8ArrayToBase64,
} from '../utils/audioMath';
import { appendTranscriptSegment } from '../utils/turnParser';
import { encodeMonoWav } from '../utils/voiceChunker';
import {
  computeMaxComposerHeight,
  computeSyntheticFallbackEnergy,
  concatFloat32Chunks,
  createInitialEqualizerState,
  DEFAULT_HTTP_FALLBACK_READY_TIMEOUT_MS,
  EQ_REST_HEIGHT,
  getVocalEnergy,
  mergeDictationTranscript,
  pickSupportedAudioMimeType,
  shouldTriggerHttpSttFallback,
  stepEqualizerFrame,
  type EqualizerState,
  type MergedDictationView,
} from '../utils/liveDictation';
import { clampContextMenuPosition } from '../utils/chatDeletion';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionErrorEventLike {
  error?: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort?: () => void;
}

type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

type ChatContextTarget =
  | { kind: 'message'; messageId: string; selectedText: string }
  | {
      kind: 'messageAttachment';
      messageId: string;
      attachmentId: string;
      attachmentKind: 'image' | 'file';
      canDeleteOnlyAttachment: boolean;
    }
  | { kind: 'pendingAttachment'; attachmentId: string; attachmentKind: 'image' | 'file' }
  | { kind: 'failedVoice'; voiceId: string };

interface ChatContextMenuState {
  clientX: number;
  clientY: number;
  target: ChatContextTarget;
}

export interface SendMessageOutcome {
  replyText?: string;
  cancelled?: boolean;
}

interface ChatTabProps {
  chatId: string;
  chatTitle: string;
  messages: ChatMessage[];
  savedQuestions: StoredQuestion[];
  streamingText: string | null;
  isStreaming: boolean;
  isSearchingWeb: boolean;
  fileProcessingStatus?: string | null;
  errorBanner: string | null;
  onDismissError: () => void;
  input: string;
  onChangeInput: (value: string) => void;
  attachments: ChatAttachment[];
  onRemoveAttachment: (id: string) => void;
  onClearAttachments: () => void;
  onProcessFiles: (files: FileList | File[]) => Promise<void>;
  webSearchArmed: boolean;
  onClearWebSearch: () => void;
  onSendMessage: (
    text: string,
    attachments: ChatAttachment[],
    useWebSearch: boolean,
    onDispatched?: () => void
  ) => Promise<SendMessageOutcome | void>;
  onCancelStream: () => void;
  onDeleteMessage: (messageId: string) => void | Promise<void>;
  onDeleteMessageAttachment: (
    messageId: string,
    attachmentId: string
  ) => void | Promise<void>;
  onToggleSuggestedQa: (suggestion: ParsedQaSuggestion, checked: boolean) => void;
  onTranscribeAudio: (blob: Blob, previousTranscript?: string) => Promise<string>;
  ttsVoice?: TtsVoice;
  ttsEnabled?: boolean;
  webImagesByKey?: Record<string, WebImageSlotState>;
  onScrollContainerChange?: (el: HTMLDivElement | null) => void;
}

export function ChatTab({
  chatId,
  chatTitle,
  messages,
  savedQuestions,
  streamingText,
  isStreaming,
  isSearchingWeb,
  fileProcessingStatus,
  errorBanner,
  onDismissError,
  input,
  onChangeInput,
  attachments,
  onRemoveAttachment,
  onClearAttachments,
  onProcessFiles,
  webSearchArmed,
  onClearWebSearch,
  onSendMessage,
  onCancelStream,
  onDeleteMessage,
  onDeleteMessageAttachment,
  onToggleSuggestedQa,
  onTranscribeAudio,
  ttsVoice: _ttsVoice = 'Zephyr',
  ttsEnabled: _ttsEnabled = true,
  webImagesByKey,
  onScrollContainerChange,
}: ChatTabProps) {
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [lightboxImage, setLightboxImage] = useState<{ src: string; name: string } | null>(null);
  const [previewTextDoc, setPreviewTextDoc] = useState<{ name: string; content: string } | null>(null);
  const [contextMenu, setContextMenu] = useState<ChatContextMenuState | null>(null);
  const [contextMenuCoords, setContextMenuCoords] = useState<{ left: number; top: number } | null>(null);
  const contextMenuRef = useRef<HTMLDivElement | null>(null);
  const [brokenImageIds, setBrokenImageIds] = useState<Record<string, boolean>>({});
  const [showJumpBottom, setShowJumpBottom] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isFinalizingDictation, setIsFinalizingDictation] = useState(false);
  const [dictationView, setDictationView] = useState<MergedDictationView>(() =>
    mergeDictationTranscript({ baseText: '', confirmedTranscript: '', interimTranscript: '' })
  );
  const [micError, setMicError] = useState<string | null>(null);
  const [failedVoices, setFailedVoices] = useState<PendingVoiceRecording[]>([]);
  const [retryingVoiceId, setRetryingVoiceId] = useState<string | null>(null);
  const [retryingProgress, setRetryingProgress] = useState<{
    voiceId: string;
    current: number;
    total: number;
  } | null>(null);
  const [isComposerFocused, setIsComposerFocused] = useState(false);
  const [botExitDir, setBotExitDir] = useState<1 | -1>(() =>
    Math.random() < 0.5 ? 1 : -1
  );

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const liveDictationRef = useRef<HTMLDivElement | null>(null);
  const eqBarsRef = useRef<Array<HTMLSpanElement | null>>([null, null, null, null, null]);

  const isListeningRef = useRef(false);
  const isFinalizingDictationRef = useRef(false);
  const dictationBaseTextRef = useRef('');
  const dictationFinalRef = useRef('');
  const dictationInterimRef = useRef('');
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  const micStreamRef = useRef<MediaStream | null>(null);
  const micAudioCtxRef = useRef<AudioContext | null>(null);
  const micSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const micProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const micGainRef = useRef<GainNode | null>(null);
  const meterRafRef = useRef<number | null>(null);
  const equalizerStateRef = useRef<EqualizerState>(createInitialEqualizerState());

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recordedMimeTypeRef = useRef<string>('audio/webm');
  const pcmBackupChunksRef = useRef<Float32Array[]>([]);
  const pcmBackupSampleCountRef = useRef(0);
  const hadSpeechEnergyRef = useRef(false);
  const speechActiveMsRef = useRef(0);
  const lastSpeechTickMsRef = useRef(0);
  const listeningStartedAtMsRef = useRef(0);

  const wsRef = useRef<WebSocket | null>(null);
  const wsReconnectTimerRef = useRef<number | null>(null);
  const wsReadyWatchdogTimerRef = useRef<number | null>(null);
  const wsShouldRunRef = useRef(false);
  const wsBecameReadyRef = useRef(false);
  const wsReceivedTranscriptRef = useRef(false);

  const httpFallbackActiveRef = useRef(false);
  const httpPollTimerRef = useRef<number | null>(null);
  const httpInFlightRef = useRef(false);
  const httpCoveredMetricRef = useRef(0);

  const dictationSessionCounterRef = useRef(0);
  const activeRecordingIdsRef = useRef<Set<string>>(new Set());
  const isSubmittingRef = useRef(false);
  const chatIdRef = useRef(chatId);
  chatIdRef.current = chatId;
  const latestInputRef = useRef(input);
  latestInputRef.current = input;
  const onChangeInputRef = useRef(onChangeInput);
  onChangeInputRef.current = onChangeInput;
  const isStreamingRef = useRef(isStreaming);
  isStreamingRef.current = isStreaming;
  const hasMessagesRef = useRef(messages.length > 0 || streamingText !== null);
  hasMessagesRef.current = messages.length > 0 || streamingText !== null;
  const attachmentsRef = useRef(attachments);
  attachmentsRef.current = attachments;
  const webSearchArmedRef = useRef(webSearchArmed);
  webSearchArmedRef.current = webSearchArmed;
  const onSendMessageRef = useRef(onSendMessage);
  onSendMessageRef.current = onSendMessage;
  const onClearAttachmentsRef = useRef(onClearAttachments);
  onClearAttachmentsRef.current = onClearAttachments;
  const onClearWebSearchRef = useRef(onClearWebSearch);
  onClearWebSearchRef.current = onClearWebSearch;
  const onTranscribeAudioRef = useRef(onTranscribeAudio);
  onTranscribeAudioRef.current = onTranscribeAudio;
  const onScrollContainerChangeRef = useRef(onScrollContainerChange);
  onScrollContainerChangeRef.current = onScrollContainerChange;

  const setScrollContainerRef = (el: HTMLDivElement | null) => {
    if (scrollRef.current === el) return;
    scrollRef.current = el;
    onScrollContainerChangeRef.current?.(el);
  };

  const stopListeningRef = useRef<(saveResult?: boolean) => void>(() => {});

  const refreshFailedVoicesForChat = async (targetChatId: string) => {
    try {
      const recovered = await pendingVoiceStore.loadRecoverableForChat(
        targetChatId,
        activeRecordingIdsRef.current
      );
      if (chatIdRef.current === targetChatId) {
        setFailedVoices(recovered);
      }
    } catch {
      // ignore IndexedDB read errors in restricted environments
    }
  };

  // On switching chats: leave empty chats unfocused so the bot greets first until user activates the box
  useEffect(() => {
    if (hasMessagesRef.current) {
      textareaRef.current?.focus({ preventScroll: true });
    } else {
      textareaRef.current?.blur();
      setIsComposerFocused(false);
    }
    setShowJumpBottom(false);
    setMicError(null);
    setFailedVoices([]);
    setRetryingVoiceId(null);
    void refreshFailedVoicesForChat(chatId);
    return () => {
      dictationSessionCounterRef.current += 1;
      isFinalizingDictationRef.current = false;
      setIsFinalizingDictation(false);
      stopListeningRef.current(false);
    };
  }, [chatId]);

  useEffect(() => {
    if (!micError) return;
    const timer = window.setTimeout(() => {
      setMicError(null);
    }, 3200);
    return () => window.clearTimeout(timer);
  }, [micError]);

  // Auto-grow composer vertically upward across the full message while hiding scrollbars until viewport ceiling;
  // lock to single-line height when empty or while dictating so transition stays seamless.
  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    const syncHeight = () => {
      if (isListening || isFinalizingDictation || !el.value) {
        el.style.height = '40px';
        el.style.overflowY = 'hidden';
        return;
      }
      const borderHeight = el.offsetHeight - el.clientHeight;
      const maxComposerHeight = computeMaxComposerHeight(
        typeof window !== 'undefined' ? window.innerHeight : 900,
        messages.length === 0 && streamingText === null
      );
      el.style.height = '40px';
      const { heightPx, overflowY } = computeComposerLayout(
        el.scrollHeight,
        borderHeight,
        40,
        maxComposerHeight
      );
      el.style.height = `${heightPx}px`;
      el.style.overflowY = overflowY;
    };
    syncHeight();
    window.addEventListener('resize', syncHeight);
    if (typeof ResizeObserver === 'undefined') {
      return () => window.removeEventListener('resize', syncHeight);
    }
    const ro = new ResizeObserver(syncHeight);
    ro.observe(el);
    return () => {
      window.removeEventListener('resize', syncHeight);
      ro.disconnect();
    };
  }, [input, chatId, isListening, isFinalizingDictation, messages.length, streamingText]);

  // Keep multi-line live dictation scrolled to the bottom when text exceeds viewport height
  useLayoutEffect(() => {
    if (!isListening && !isFinalizingDictation) return;
    const stripEl = liveDictationRef.current;
    if (!stripEl) return;
    stripEl.scrollTop = stripEl.scrollHeight;
  }, [isListening, isFinalizingDictation, dictationView]);

  // Close lightbox or text preview on Escape, and handle Escape/Enter during live dictation
  useEffect(() => {
    setContextMenu(null);
    setContextMenuCoords(null);
  }, [chatId]);

  useEffect(() => {
    if (!lightboxImage && !previewTextDoc && !isListening && !isFinalizingDictation && !contextMenu) {
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (isListening) {
        if (e.key === 'Escape') {
          e.preventDefault();
          stopListeningRef.current(false);
          return;
        }
        if (e.key === 'Enter') {
          e.preventDefault();
          stopListeningRef.current(true);
          return;
        }
      }
      if (isFinalizingDictation && e.key === 'Escape') {
        e.preventDefault();
        dictationSessionCounterRef.current += 1;
        isFinalizingDictationRef.current = false;
        setIsFinalizingDictation(false);
        dictationFinalRef.current = '';
        dictationInterimRef.current = '';
        onChangeInputRef.current(dictationBaseTextRef.current);
        return;
      }
      if (e.key === 'Escape') {
        if (contextMenu) {
          setContextMenu(null);
          return;
        }
        setLightboxImage(null);
        setPreviewTextDoc(null);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightboxImage, previewTextDoc, isListening, isFinalizingDictation, contextMenu]);

  useEffect(() => {
    if (!contextMenu) {
      setContextMenuCoords(null);
      return;
    }
    const handleDismiss = (e: Event) => {
      if (
        e.target instanceof Node &&
        contextMenuRef.current?.contains(e.target)
      ) {
        return;
      }
      setContextMenu(null);
    };
    const handleViewportChange = () => setContextMenu(null);
    window.addEventListener('pointerdown', handleDismiss, true);
    window.addEventListener('resize', handleViewportChange);
    return () => {
      window.removeEventListener('pointerdown', handleDismiss, true);
      window.removeEventListener('resize', handleViewportChange);
    };
  }, [contextMenu]);

  useLayoutEffect(() => {
    if (!contextMenu || typeof window === 'undefined') return;
    const el = contextMenuRef.current;
    const width = el ? el.offsetWidth : 156;
    const height = el ? el.offsetHeight : 44;
    setContextMenuCoords(
      clampContextMenuPosition(
        contextMenu.clientX,
        contextMenu.clientY,
        width,
        height,
        window.innerWidth,
        window.innerHeight
      )
    );
  }, [contextMenu]);

  const openChatContextMenu = (
    e: ReactMouseEvent<HTMLElement>,
    target: ChatContextTarget
  ) => {
    e.preventDefault();
    e.stopPropagation();
    setContextMenu({
      clientX: e.clientX,
      clientY: e.clientY,
      target,
    });
  };

  const scrollToBottom = (behavior: ScrollBehavior = 'smooth') => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior });
  };

  const syncJumpBottom = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowJumpBottom(distance > 140);
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom < 180) {
      el.scrollTop = el.scrollHeight;
    }
    syncJumpBottom();
  }, [messages.length, streamingText]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onResize = () => syncJumpBottom();
    window.addEventListener('resize', onResize);
    window.visualViewport?.addEventListener('resize', onResize);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(onResize);
      ro.observe(el);
    }
    return () => {
      window.removeEventListener('resize', onResize);
      window.visualViewport?.removeEventListener('resize', onResize);
      ro?.disconnect();
    };
  }, [chatId]);

  const handleScroll = () => {
    if (contextMenu) setContextMenu(null);
    syncJumpBottom();
  };

  const handlePaste = async (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const dt = e.clipboardData;
    if (!dt) return;
    const pastedFiles: File[] = [];
    const seen = new Set<string>();
    const addIfSupported = (file: File | null, forceImage = false) => {
      if (!file) return;
      const isSupported = forceImage || classifyFileForIngestion(file) !== 'unsupported';
      if (!isSupported) return;
      const key = `${file.name}:${file.size}:${file.type}`;
      if (seen.has(key)) return;
      seen.add(key);
      pastedFiles.push(file);
    };
    for (const item of Array.from(dt.items || [])) {
      if (item.kind === 'file') {
        addIfSupported(item.getAsFile(), item.type.startsWith('image/'));
      }
    }
    for (const file of Array.from(dt.files || [])) {
      addIfSupported(file, false);
    }
    if (pastedFiles.length > 0) {
      e.preventDefault();
      await onProcessFiles(pastedFiles);
    }
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingOver(false);
    if (e.dataTransfer?.files?.length) {
      await onProcessFiles(e.dataTransfer.files);
    }
  };

  const syncDictationView = () => {
    setDictationView(
      mergeDictationTranscript({
        baseText: dictationBaseTextRef.current,
        confirmedTranscript: dictationFinalRef.current,
        interimTranscript: dictationInterimRef.current,
      })
    );
  };

  const applyEqualizerHeights = (heights: readonly number[]) => {
    for (let i = 0; i < heights.length; i++) {
      const bar = eqBarsRef.current[i];
      if (bar) {
        bar.style.height = `${heights[i].toFixed(1)}px`;
      }
    }
  };

  const buildSnapshotAudioBlob = (
    chunks: readonly Blob[],
    mimeType: string,
    pcmChunks: readonly Float32Array[]
  ): { blob: Blob | null; metric: number } => {
    let chunkBytes = 0;
    for (let i = 0; i < chunks.length; i++) {
      chunkBytes += chunks[i].size;
    }
    if (chunks.length > 0 && chunkBytes > 0) {
      return {
        blob: new Blob(chunks as BlobPart[], { type: mimeType || 'audio/webm' }),
        metric: chunkBytes,
      };
    }
    if (pcmChunks.length > 0) {
      const merged = concatFloat32Chunks(pcmChunks);
      if (merged.length >= 4800) {
        return {
          blob: encodeMonoWav(merged, 16000),
          metric: merged.length,
        };
      }
    }
    return { blob: null, metric: 0 };
  };

  const teardownLiveCapture = (options?: {
    preserveRecordedAudio?: boolean;
  }): {
    recorder: MediaRecorder | null;
    stream: MediaStream | null;
  } => {
    const preserve = Boolean(options?.preserveRecordedAudio);
    wsShouldRunRef.current = false;
    httpFallbackActiveRef.current = false;

    if (wsReconnectTimerRef.current !== null) {
      window.clearTimeout(wsReconnectTimerRef.current);
      wsReconnectTimerRef.current = null;
    }
    if (wsReadyWatchdogTimerRef.current !== null) {
      window.clearTimeout(wsReadyWatchdogTimerRef.current);
      wsReadyWatchdogTimerRef.current = null;
    }
    if (httpPollTimerRef.current !== null) {
      window.clearInterval(httpPollTimerRef.current);
      httpPollTimerRef.current = null;
    }

    if (wsRef.current) {
      try {
        wsRef.current.onopen = null;
        wsRef.current.onmessage = null;
        wsRef.current.onerror = null;
        wsRef.current.onclose = null;
        wsRef.current.close();
      } catch {
        // ignore close errors
      }
      wsRef.current = null;
    }

    if (meterRafRef.current !== null) {
      window.cancelAnimationFrame(meterRafRef.current);
      meterRafRef.current = null;
    }

    if (micProcessorRef.current) {
      micProcessorRef.current.onaudioprocess = null;
      try {
        micProcessorRef.current.disconnect();
      } catch {
        // ignore
      }
      micProcessorRef.current = null;
    }
    if (micSourceRef.current) {
      try {
        micSourceRef.current.disconnect();
      } catch {
        // ignore
      }
      micSourceRef.current = null;
    }
    if (micGainRef.current) {
      try {
        micGainRef.current.disconnect();
      } catch {
        // ignore
      }
      micGainRef.current = null;
    }
    micAnalyserRef.current = null;

    if (micAudioCtxRef.current && micAudioCtxRef.current.state !== 'closed') {
      void micAudioCtxRef.current.close().catch(() => {});
    }
    micAudioCtxRef.current = null;

    const capturedRecorder = mediaRecorderRef.current;
    mediaRecorderRef.current = null;
    const capturedStream = micStreamRef.current;
    micStreamRef.current = null;

    if (!preserve) {
      if (capturedRecorder) {
        capturedRecorder.ondataavailable = null;
        if (capturedRecorder.state !== 'inactive') {
          try {
            capturedRecorder.stop();
          } catch {
            // ignore stop errors
          }
        }
      }
      if (capturedStream) {
        capturedStream.getTracks().forEach((track) => track.stop());
      }
      recordedChunksRef.current = [];
      pcmBackupChunksRef.current = [];
      pcmBackupSampleCountRef.current = 0;
    }

    equalizerStateRef.current = createInitialEqualizerState();
    applyEqualizerHeights(Array.from({ length: 5 }, () => EQ_REST_HEIGHT));

    return {
      recorder: preserve ? capturedRecorder : null,
      stream: preserve ? capturedStream : null,
    };
  };

  const stopAudioMeterAndSttWs = () => {
    teardownLiveCapture({ preserveRecordedAudio: false });
  };

  const pollHttpTranscription = async (expectedSessionId: number) => {
    if (
      !isListeningRef.current ||
      !httpFallbackActiveRef.current ||
      expectedSessionId !== dictationSessionCounterRef.current ||
      wsReceivedTranscriptRef.current ||
      httpInFlightRef.current
    ) {
      return;
    }

    if (mediaRecorderRef.current?.state === 'recording') {
      try {
        mediaRecorderRef.current.requestData();
      } catch {
        // ignore requestData errors on unsupported implementations
      }
    }

    const { blob, metric } = buildSnapshotAudioBlob(
      recordedChunksRef.current,
      recordedMimeTypeRef.current,
      pcmBackupChunksRef.current
    );
    if (!blob || blob.size < 400 || metric <= httpCoveredMetricRef.current) {
      return;
    }

    httpInFlightRef.current = true;
    try {
      const text = await onTranscribeAudioRef.current(blob);
      const clean = (text || '').trim();
      if (
        clean &&
        isListeningRef.current &&
        expectedSessionId === dictationSessionCounterRef.current &&
        !wsReceivedTranscriptRef.current
      ) {
        dictationInterimRef.current = clean;
        syncDictationView();
      }
      httpCoveredMetricRef.current = metric;
    } catch {
      // Keep polling; final flush on stop will surface a clear error if needed
    } finally {
      httpInFlightRef.current = false;
    }
  };

  const activateHttpTranscriptionFallback = (expectedSessionId: number) => {
    if (
      httpFallbackActiveRef.current ||
      !isListeningRef.current ||
      expectedSessionId !== dictationSessionCounterRef.current
    ) {
      return;
    }
    httpFallbackActiveRef.current = true;
    void pollHttpTranscription(expectedSessionId);
    if (httpPollTimerRef.current === null) {
      httpPollTimerRef.current = window.setInterval(() => {
        void pollHttpTranscription(expectedSessionId);
      }, 2400);
    }
  };

  const startFallbackMeterLoop = (sessionId: number) => {
    equalizerStateRef.current = createInitialEqualizerState();
    const renderFallbackMeter = (t: number) => {
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
      const energy = computeSyntheticFallbackEnergy(t);
      const nextHeights = stepEqualizerFrame(
        equalizerStateRef.current.heights,
        energy,
        t
      );
      equalizerStateRef.current = {
        heights: nextHeights,
        peakTracker: equalizerStateRef.current.peakTracker,
      };
      applyEqualizerHeights(nextHeights);
      meterRafRef.current = window.requestAnimationFrame(renderFallbackMeter);
    };
    meterRafRef.current = window.requestAnimationFrame(renderFallbackMeter);
  };

  const getSpeechRecognitionCtor = (): SpeechRecognitionConstructor | undefined => {
    if (typeof window === 'undefined') return undefined;
    return (
      (
        window as unknown as {
          SpeechRecognition?: SpeechRecognitionConstructor;
          webkitSpeechRecognition?: SpeechRecognitionConstructor;
        }
      ).SpeechRecognition ||
      (
        window as unknown as {
          webkitSpeechRecognition?: SpeechRecognitionConstructor;
        }
      ).webkitSpeechRecognition
    );
  };

  const startBrowserSpeechRecognition = (sessionId: number): boolean => {
    if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return false;
    if (recognitionRef.current) return true;

    const SpeechRecCtor = getSpeechRecognitionCtor();
    if (!SpeechRecCtor) return false;

    const recognition = new SpeechRecCtor();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = navigator.language || 'en-US';
    recognitionRef.current = recognition;

    recognition.onresult = (event) => {
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
      let finalTranscript = '';
      let interimTranscript = '';

      for (let i = 0; i < event.results.length; i++) {
        const result = event.results[i];
        const transcript = result[0]?.transcript ?? '';
        if (result.isFinal) {
          finalTranscript += transcript;
        } else {
          interimTranscript += transcript;
        }
      }

      dictationFinalRef.current = finalTranscript;
      dictationInterimRef.current = interimTranscript;
      syncDictationView();
    };

    recognition.onerror = (event) => {
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
      const errCode = event?.error || '';
      if (errCode && errCode !== 'aborted' && errCode !== 'no-speech') {
        if (
          mediaRecorderRef.current ||
          recordedChunksRef.current.length > 0 ||
          pcmBackupChunksRef.current.length > 0
        ) {
          activateHttpTranscriptionFallback(sessionId);
        } else {
          stopListeningRef.current(true);
        }
      }
    };

    recognition.onend = () => {
      if (
        isListeningRef.current &&
        sessionId === dictationSessionCounterRef.current &&
        recognitionRef.current === recognition &&
        !wsShouldRunRef.current &&
        !httpFallbackActiveRef.current
      ) {
        stopListeningRef.current(true);
      }
    };

    try {
      recognition.start();
      return true;
    } catch {
      if (recognitionRef.current === recognition) {
        recognitionRef.current = null;
      }
      return false;
    }
  };

  const openBilingualSttWebSocket = (
    expectedSessionId: number,
    pendingAudioFrames: string[],
    attemptCount = 0
  ) => {
    if (!wsShouldRunRef.current || expectedSessionId !== dictationSessionCounterRef.current) return;
    if (wsReconnectTimerRef.current !== null) {
      window.clearTimeout(wsReconnectTimerRef.current);
      wsReconnectTimerRef.current = null;
    }
    if (wsRef.current) {
      try {
        wsRef.current.onopen = null;
        wsRef.current.onmessage = null;
        wsRef.current.onerror = null;
        wsRef.current.onclose = null;
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/stt?lang=en-fa`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    let wsBecameReady = false;
    let fatalHandled = false;
    let socketDisconnected = false;

    const fallbackOrError = (errorMessage?: string) => {
      if (fatalHandled) return;
      fatalHandled = true;
      wsShouldRunRef.current = false;
      pendingAudioFrames.length = 0;
      if (wsReadyWatchdogTimerRef.current !== null) {
        window.clearTimeout(wsReadyWatchdogTimerRef.current);
        wsReadyWatchdogTimerRef.current = null;
      }
      if (wsRef.current === ws) {
        wsRef.current = null;
      }
      if (!isListeningRef.current || expectedSessionId !== dictationSessionCounterRef.current) {
        return;
      }
      // Always prefer bilingual HTTP transcription over raw mic audio instead of English-only browser SpeechRecognition
      if (
        micStreamRef.current ||
        mediaRecorderRef.current ||
        recordedChunksRef.current.length > 0 ||
        pcmBackupChunksRef.current.length > 0
      ) {
        activateHttpTranscriptionFallback(expectedSessionId);
      } else if (getSpeechRecognitionCtor()) {
        startBrowserSpeechRecognition(expectedSessionId);
      } else if (errorMessage) {
        setMicError(errorMessage);
        stopListeningRef.current(false);
      }
    };

    ws.onopen = () => {
      if (!wsShouldRunRef.current || expectedSessionId !== dictationSessionCounterRef.current) return;
      while (pendingAudioFrames.length > 0 && ws.readyState === WebSocket.OPEN) {
        const frame = pendingAudioFrames.shift();
        if (frame) {
          ws.send(JSON.stringify({ type: 'audio', data: frame }));
        }
      }
    };

    ws.onmessage = (event) => {
      if (!wsShouldRunRef.current || expectedSessionId !== dictationSessionCounterRef.current) return;
      try {
        const msg = JSON.parse(String(event.data)) as {
          type?: string;
          text?: string;
          message?: string;
        };
        if (msg.type === 'ready') {
          wsBecameReady = true;
          wsBecameReadyRef.current = true;
          if (wsReadyWatchdogTimerRef.current !== null) {
            window.clearTimeout(wsReadyWatchdogTimerRef.current);
            wsReadyWatchdogTimerRef.current = null;
          }
        } else if (msg.type === 'interim' && typeof msg.text === 'string') {
          wsBecameReady = true;
          wsBecameReadyRef.current = true;
          if (msg.text.trim()) {
            wsReceivedTranscriptRef.current = true;
          }
          dictationInterimRef.current = msg.text;
          syncDictationView();
        } else if (msg.type === 'final' && typeof msg.text === 'string') {
          wsBecameReady = true;
          wsBecameReadyRef.current = true;
          if (msg.text.trim()) {
            wsReceivedTranscriptRef.current = true;
          }
          dictationFinalRef.current = appendTranscriptSegment(dictationFinalRef.current, msg.text);
          dictationInterimRef.current = '';
          syncDictationView();
        } else if (msg.type === 'error' && msg.message) {
          if (!wsBecameReady) {
            try {
              ws.close();
            } catch {
              // ignore
            }
            fallbackOrError(msg.message);
          } else {
            setMicError(msg.message);
          }
        }
      } catch {
        // ignore malformed WS messages
      }
    };

    const scheduleWsReconnect = () => {
      if (
        socketDisconnected ||
        fatalHandled ||
        !wsShouldRunRef.current ||
        expectedSessionId !== dictationSessionCounterRef.current
      ) {
        return;
      }
      socketDisconnected = true;
      if (!wsBecameReady && attemptCount >= 1) {
        fallbackOrError('Live bilingual speech service is currently unavailable.');
        return;
      }
      if (wsReconnectTimerRef.current === null) {
        wsReconnectTimerRef.current = window.setTimeout(() => {
          wsReconnectTimerRef.current = null;
          openBilingualSttWebSocket(expectedSessionId, pendingAudioFrames, attemptCount + 1);
        }, wsBecameReady ? 900 : 400);
      }
    };

    ws.onerror = scheduleWsReconnect;
    ws.onclose = scheduleWsReconnect;
  };

  const startWsSttBridgeOnActiveStream = (sessionId: number) => {
    if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
    if (wsShouldRunRef.current) return;
    const stream = micStreamRef.current;
    const audioCtx = micAudioCtxRef.current;
    const source = micSourceRef.current;
    if (!stream || !audioCtx || !source) return;

    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      if (getSpeechRecognitionCtor()) {
        startBrowserSpeechRecognition(sessionId);
      } else {
        setMicError(
          'No internet connection detected. Connect to the internet before using voice dictation.'
        );
        stopListeningRef.current(false);
      }
      return;
    }

    wsShouldRunRef.current = true;
    const pendingAudioFrames: string[] = [];
    const processor = audioCtx.createScriptProcessor(2048, 1, 1);
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    processor.onaudioprocess = (ev) => {
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
      const rawSamples = ev.inputBuffer.getChannelData(0);
      const downsampled = downsampleFloat32(rawSamples, audioCtx.sampleRate, 16000);

      // Retain bounded 16kHz PCM backup (~90s max) for WAV fallback if MediaRecorder yields no chunks
      if (pcmBackupSampleCountRef.current < 16000 * 90 && downsampled.length > 0) {
        pcmBackupChunksRef.current.push(new Float32Array(downsampled));
        pcmBackupSampleCountRef.current += downsampled.length;
      }

      const nowMs = Date.now();
      const rmsLevel = computeRmsLevel(downsampled);
      if (rmsLevel > 0.02) {
        hadSpeechEnergyRef.current = true;
        const deltaMs =
          lastSpeechTickMsRef.current > 0
            ? Math.min(250, nowMs - lastSpeechTickMsRef.current)
            : 120;
        speechActiveMsRef.current += deltaMs;
        lastSpeechTickMsRef.current = nowMs;
      } else {
        lastSpeechTickMsRef.current = 0;
      }

      if (
        !httpFallbackActiveRef.current &&
        shouldTriggerHttpSttFallback({
          hasWsTranscript: wsReceivedTranscriptRef.current,
          wsReadyTimeoutElapsed: false,
          speechDurationMs: speechActiveMsRef.current,
          msSinceListeningStart: nowMs - listeningStartedAtMsRef.current,
        })
      ) {
        activateHttpTranscriptionFallback(sessionId);
      }

      if (!wsShouldRunRef.current) return;

      const pcmBytes = float32ToPcm16Bytes(downsampled);
      const encoded = uint8ArrayToBase64(pcmBytes);

      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'audio', data: encoded }));
      } else if (pendingAudioFrames.length < 30) {
        pendingAudioFrames.push(encoded);
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioCtx.destination);
    micProcessorRef.current = processor;
    micGainRef.current = silentGain;

    if (wsReadyWatchdogTimerRef.current !== null) {
      window.clearTimeout(wsReadyWatchdogTimerRef.current);
    }
    wsReadyWatchdogTimerRef.current = window.setTimeout(() => {
      wsReadyWatchdogTimerRef.current = null;
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
      if (
        shouldTriggerHttpSttFallback({
          hasWsTranscript: wsReceivedTranscriptRef.current,
          wsReadyTimeoutElapsed: !wsBecameReadyRef.current,
          speechDurationMs: speechActiveMsRef.current,
          msSinceListeningStart: Date.now() - listeningStartedAtMsRef.current,
        })
      ) {
        activateHttpTranscriptionFallback(sessionId);
      }
    }, DEFAULT_HTTP_FALLBACK_READY_TIMEOUT_MS);

    openBilingualSttWebSocket(sessionId, pendingAudioFrames);
  };

  const startAudioMeter = async (
    sessionId: number,
    prewarmedAudioCtx: AudioContext | null
  ) => {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;

    const closePrewarmed = () => {
      if (prewarmedAudioCtx && prewarmedAudioCtx.state !== 'closed') {
        void prewarmedAudioCtx.close().catch(() => {});
      }
    };

    if (!navigator.mediaDevices?.getUserMedia || (!prewarmedAudioCtx && !AudioCtx)) {
      closePrewarmed();
      if (startBrowserSpeechRecognition(sessionId)) {
        startFallbackMeterLoop(sessionId);
      } else {
        setMicError('Microphone access is unavailable in this browser.');
        stopListeningRef.current(false);
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        closePrewarmed();
        return;
      }

      const audioCtx = prewarmedAudioCtx ?? new AudioCtx!();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume().catch(() => {});
      }
      if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        if (audioCtx.state !== 'closed') {
          void audioCtx.close().catch(() => {});
        }
        return;
      }

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.6;
      source.connect(analyser);

      micStreamRef.current = stream;
      micAudioCtxRef.current = audioCtx;
      micSourceRef.current = source;
      micAnalyserRef.current = analyser;
      equalizerStateRef.current = createInitialEqualizerState();

      // Start passive compressed MediaRecorder backup alongside live WS streaming
      if (typeof MediaRecorder !== 'undefined') {
        const preferredMime = pickSupportedAudioMimeType();
        recordedMimeTypeRef.current = preferredMime || 'audio/webm';
        try {
          const recorder = preferredMime
            ? new MediaRecorder(stream, { mimeType: preferredMime })
            : new MediaRecorder(stream);
          recordedMimeTypeRef.current = recorder.mimeType || recordedMimeTypeRef.current;
          recorder.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) {
              recordedChunksRef.current.push(ev.data);
            }
          };
          recorder.start(1000);
          mediaRecorderRef.current = recorder;
        } catch {
          mediaRecorderRef.current = null;
        }
      }

      const dataArray = new Uint8Array(analyser.frequencyBinCount);

      const renderRealMeter = (t: number) => {
        if (!isListeningRef.current || sessionId !== dictationSessionCounterRef.current) return;
        analyser.getByteFrequencyData(dataArray);
        const { energy, peakTracker } = getVocalEnergy(
          dataArray,
          equalizerStateRef.current.peakTracker
        );
        if (energy > 0.05) {
          hadSpeechEnergyRef.current = true;
        }
        const nextHeights = stepEqualizerFrame(
          equalizerStateRef.current.heights,
          energy,
          t
        );
        equalizerStateRef.current = {
          heights: nextHeights,
          peakTracker,
        };
        applyEqualizerHeights(nextHeights);
        meterRafRef.current = window.requestAnimationFrame(renderRealMeter);
      };
      meterRafRef.current = window.requestAnimationFrame(renderRealMeter);

      // Use Talk's bilingual /ws/stt?lang=en-fa engine as primary with HTTP fallback backup
      void startWsSttBridgeOnActiveStream(sessionId);
    } catch {
      closePrewarmed();
      if (isListeningRef.current && sessionId === dictationSessionCounterRef.current) {
        if (startBrowserSpeechRecognition(sessionId)) {
          startFallbackMeterLoop(sessionId);
        } else {
          setMicError('Could not access microphone. Please check browser permissions.');
          stopListeningRef.current(false);
        }
      }
    }
  };

  const stopListening = (saveResult = true) => {
    if (!isListeningRef.current) return;
    isListeningRef.current = false;
    const stopSessionId = ++dictationSessionCounterRef.current;

    const base = dictationBaseTextRef.current;
    const confirmed = dictationFinalRef.current;
    const interim = dictationInterimRef.current;
    const wsHadText = wsReceivedTranscriptRef.current;
    const hadBrowserSr = Boolean(recognitionRef.current);
    const hadSpeechEnergy = hadSpeechEnergyRef.current || speechActiveMsRef.current >= 250;
    const elapsedMs = Date.now() - listeningStartedAtMsRef.current;
    const httpWasActive = httpFallbackActiveRef.current;

    if (recognitionRef.current) {
      const rec = recognitionRef.current;
      recognitionRef.current = null;
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      try {
        rec.stop();
      } catch {
        // ignore stop errors
      }
    }

    const merged = mergeDictationTranscript({
      baseText: base,
      confirmedTranscript: confirmed,
      interimTranscript: interim,
    });
    const hasLiveTranscript = Boolean(confirmed.trim() || interim.trim());

    if (!saveResult) {
      stopAudioMeterAndSttWs();
      dictationFinalRef.current = '';
      dictationInterimRef.current = '';
      isFinalizingDictationRef.current = false;
      setIsFinalizingDictation(false);
      setIsListening(false);
      onChangeInputRef.current(base);
      window.requestAnimationFrame(() => {
        textareaRef.current?.focus();
      });
      return;
    }

    // Fast path: live WS or browser SpeechRecognition already delivered text -> commit immediately
    if (wsHadText || (hadBrowserSr && hasLiveTranscript)) {
      stopAudioMeterAndSttWs();
      dictationFinalRef.current = '';
      dictationInterimRef.current = '';
      setIsListening(false);
      if (merged.fullCommitted !== base && merged.fullCommitted.trim().length > 0) {
        onChangeInputRef.current(merged.fullCommitted);
      }
      window.requestAnimationFrame(() => {
        textareaRef.current?.focus();
      });
      return;
    }

    const canFlushCapturedAudio =
      Boolean(mediaRecorderRef.current) ||
      recordedChunksRef.current.length > 0 ||
      pcmBackupSampleCountRef.current >= 4800;
    const shouldFlushHttp =
      canFlushCapturedAudio &&
      (hadSpeechEnergy || httpWasActive || hasLiveTranscript || elapsedMs >= 600);

    if (!shouldFlushHttp) {
      stopAudioMeterAndSttWs();
      dictationFinalRef.current = '';
      dictationInterimRef.current = '';
      setIsListening(false);
      if (merged.fullCommitted !== base && merged.fullCommitted.trim().length > 0) {
        onChangeInputRef.current(merged.fullCommitted);
      }
      window.requestAnimationFrame(() => {
        textareaRef.current?.focus();
      });
      return;
    }

    // Preserve captured audio stream cleanly until MediaRecorder flushes its tail chunk
    const { recorder, stream } = teardownLiveCapture({ preserveRecordedAudio: true });
    const capturedMime = recordedMimeTypeRef.current;
    const capturedPcm = pcmBackupChunksRef.current.slice();
    pcmBackupChunksRef.current = [];
    pcmBackupSampleCountRef.current = 0;

    setIsListening(false);
    isFinalizingDictationRef.current = true;
    setIsFinalizingDictation(true);
    setDictationView(
      mergeDictationTranscript({
        baseText: base,
        confirmedTranscript: confirmed,
        interimTranscript: interim,
        placeholder: 'Transcribing...',
      })
    );

    void (async () => {
      try {
        if (recorder && recorder.state !== 'inactive') {
          await new Promise<void>((resolve) => {
            let done = false;
            const finish = () => {
              if (done) return;
              done = true;
              window.clearTimeout(timeoutId);
              resolve();
            };
            const timeoutId = window.setTimeout(finish, 600);
            const prevOnStop = recorder.onstop;
            recorder.onstop = (ev) => {
              try {
                prevOnStop?.call(recorder, ev);
              } catch {
                // ignore
              }
              finish();
            };
            try {
              recorder.stop();
            } catch {
              finish();
            }
          });
        }
        if (recorder) {
          recorder.ondataavailable = null;
          recorder.onstop = null;
        }
        if (stream) {
          stream.getTracks().forEach((track) => track.stop());
        }

        const localChunks = recordedChunksRef.current.slice();
        recordedChunksRef.current = [];

        if (stopSessionId !== dictationSessionCounterRef.current) {
          return;
        }

        const { blob } = buildSnapshotAudioBlob(localChunks, capturedMime, capturedPcm);
        let finalSpoken = '';
        if (blob && blob.size >= 300) {
          finalSpoken = ((await onTranscribeAudioRef.current(blob)) || '').trim();
        }

        if (stopSessionId !== dictationSessionCounterRef.current) {
          return;
        }

        const resolvedText = finalSpoken || interim.trim();
        const committedView = mergeDictationTranscript({
          baseText: base,
          confirmedTranscript: confirmed,
          interimTranscript: resolvedText,
        });

        dictationFinalRef.current = '';
        dictationInterimRef.current = '';
        isFinalizingDictationRef.current = false;
        setIsFinalizingDictation(false);

        if (committedView.fullCommitted !== base && committedView.fullCommitted.trim().length > 0) {
          onChangeInputRef.current(committedView.fullCommitted);
        } else if (hadSpeechEnergy) {
          setMicError('No speech detected. Please check your microphone and try again.');
        }

        window.requestAnimationFrame(() => {
          textareaRef.current?.focus();
        });
      } catch (err) {
        if (stream) {
          stream.getTracks().forEach((track) => track.stop());
        }
        recordedChunksRef.current = [];
        if (stopSessionId !== dictationSessionCounterRef.current) {
          return;
        }
        const fallbackView = mergeDictationTranscript({
          baseText: base,
          confirmedTranscript: confirmed,
          interimTranscript: interim,
        });
        dictationFinalRef.current = '';
        dictationInterimRef.current = '';
        isFinalizingDictationRef.current = false;
        setIsFinalizingDictation(false);
        if (fallbackView.fullCommitted !== base && fallbackView.fullCommitted.trim().length > 0) {
          onChangeInputRef.current(fallbackView.fullCommitted);
        } else {
          setMicError(
            (err as Error)?.message || 'Voice transcription failed. Please try again.'
          );
        }
      }
    })();
  };
  stopListeningRef.current = stopListening;

  const handleStartListening = () => {
    if (isListeningRef.current || isFinalizingDictationRef.current) return;
    setMicError(null);
    isListeningRef.current = true;
    const sessionId = ++dictationSessionCounterRef.current;

    // Prewarm and resume AudioContext synchronously inside user click gesture
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    let prewarmedAudioCtx: AudioContext | null = null;
    if (AudioCtx) {
      try {
        prewarmedAudioCtx = new AudioCtx();
        if (prewarmedAudioCtx.state === 'suspended') {
          void prewarmedAudioCtx.resume().catch(() => {});
        }
      } catch {
        prewarmedAudioCtx = null;
      }
    }

    recordedChunksRef.current = [];
    pcmBackupChunksRef.current = [];
    pcmBackupSampleCountRef.current = 0;
    hadSpeechEnergyRef.current = false;
    speechActiveMsRef.current = 0;
    lastSpeechTickMsRef.current = 0;
    listeningStartedAtMsRef.current = Date.now();
    wsBecameReadyRef.current = false;
    wsReceivedTranscriptRef.current = false;
    httpFallbackActiveRef.current = false;
    httpInFlightRef.current = false;
    httpCoveredMetricRef.current = 0;

    const currentText = latestInputRef.current;
    dictationBaseTextRef.current = currentText;
    dictationFinalRef.current = '';
    dictationInterimRef.current = '';
    setDictationView(
      mergeDictationTranscript({
        baseText: currentText,
        confirmedTranscript: '',
        interimTranscript: '',
      })
    );
    setIsComposerFocused(true);
    setIsListening(true);

    void startAudioMeter(sessionId, prewarmedAudioCtx);
  };

  const handleDiscardFailedVoice = async (voiceId: string) => {
    setFailedVoices((prev) => prev.filter((v) => v.id !== voiceId));
    await pendingVoiceStore.delete(voiceId).catch(() => {});
  };

  const handleResendVoice = async (voice: PendingVoiceRecording) => {
    if (retryingVoiceId || isListening || isStreamingRef.current) {
      return;
    }
    setMicError(null);
    setRetryingVoiceId(voice.id);
    await pendingVoiceStore.setStatus(voice.id, 'transcribing').catch(() => {});

    const latestSource =
      (await pendingVoiceStore.getRecording(voice.id).catch(() => null)) || voice;
    const orderedChunks = [...latestSource.chunks].sort((a, b) => a.seq - b.seq);
    const pendingTotal = orderedChunks.filter(
      (chunk) =>
        Boolean(chunk.blob && chunk.blob.size > 0) &&
        !(chunk.transcript !== undefined && chunk.transcript.trim().length > 0)
    ).length;
    setRetryingProgress(
      pendingTotal > 0 ? { voiceId: voice.id, current: 1, total: pendingTotal } : null
    );

    let runningTranscript = '';
    const savedPrefix = latestSource.preExistingDraft.trim();
    let pendingCompleted = 0;

    try {
      for (const chunk of orderedChunks) {
        const existingText = chunk.transcript?.trim() ?? '';
        if (
          chunk.transcript !== undefined &&
          (existingText.length > 0 || !chunk.blob || chunk.blob.size === 0)
        ) {
          if (existingText) {
            runningTranscript = runningTranscript
              ? `${runningTranscript} ${existingText}`
              : existingText;
          }
          continue;
        }
        if (!chunk.blob || chunk.blob.size === 0) continue;

        setRetryingProgress(
          pendingTotal > 0
            ? {
                voiceId: voice.id,
                current: Math.min(pendingTotal, pendingCompleted + 1),
                total: pendingTotal,
              }
            : null
        );
        const priorContext = [savedPrefix, runningTranscript].filter(Boolean).join(' ');
        try {
          const transcript = await onTranscribeAudio(
            chunk.blob,
            priorContext || undefined
          );
          const text = (transcript || '').trim();
          await pendingVoiceStore
            .markChunkTranscribed(voice.id, chunk.seq, text)
            .catch(() => {});
          pendingCompleted++;
          if (text) {
            runningTranscript = runningTranscript ? `${runningTranscript} ${text}` : text;
          }
        } catch (err) {
          const errMsg = (err as Error)?.message || 'Voice transcription failed.';
          const updated = await pendingVoiceStore
            .markChunkFailed(voice.id, chunk.seq, errMsg)
            .catch(() => null);
          if (chatIdRef.current === latestSource.chatId) {
            if (updated) {
              setFailedVoices((prev) =>
                prev.map((v) => (v.id === voice.id ? updated : v))
              );
            } else {
              await refreshFailedVoicesForChat(latestSource.chatId);
            }
          }
          return;
        }
      }

      const spoken = runningTranscript.trim();
      if (!spoken) {
        const latestRecord = await pendingVoiceStore.getRecording(voice.id).catch(() => null);
        const hasRetainedAudio = (latestRecord?.chunks || voice.chunks).some(
          (c) => Boolean(c.blob && c.blob.size > 0)
        );
        if (hasRetainedAudio) {
          const updated = await pendingVoiceStore
            .setStatus(
              voice.id,
              'failed',
              'Transcription returned empty text. Tap Resend voice to try again.'
            )
            .catch(() => null);
          if (chatIdRef.current === voice.chatId) {
            if (updated) {
              setFailedVoices((prev) =>
                prev.map((v) => (v.id === voice.id ? updated : v))
              );
            } else {
              await refreshFailedVoicesForChat(voice.chatId);
            }
          }
          return;
        }
        await pendingVoiceStore.delete(voice.id).catch(() => {});
        if (chatIdRef.current === voice.chatId) {
          setFailedVoices((prev) => prev.filter((v) => v.id !== voice.id));
          setMicError('No speech was detected in the recording.');
        }
        return;
      }

      if (isStreamingRef.current) {
        const updated = await pendingVoiceStore
          .setStatus(
            voice.id,
            'failed',
            'Wait for the current reply to finish, then tap Resend voice.'
          )
          .catch(() => null);
        if (chatIdRef.current === voice.chatId && updated) {
          setFailedVoices((prev) =>
            prev.map((v) => (v.id === voice.id ? updated : v))
          );
        }
        return;
      }

      const curDraft = latestInputRef.current.trim();
      const prefix = curDraft || savedPrefix;
      const finalText = prefix ? `${prefix} ${spoken}` : spoken;
      const atts = [...attachmentsRef.current];
      const useSearch = webSearchArmedRef.current;

      let dispatched = false;
      try {
        await onSendMessageRef.current(finalText, atts, useSearch, () => {
          dispatched = true;
          void pendingVoiceStore.delete(voice.id).catch(() => {});
          if (chatIdRef.current === voice.chatId) {
            setFailedVoices((prev) => prev.filter((v) => v.id !== voice.id));
            if (curDraft && curDraft === prefix) {
              latestInputRef.current = '';
              onChangeInputRef.current('');
            }
            onClearAttachmentsRef.current();
            onClearWebSearchRef.current();
          }
        });
        if (!dispatched) {
          await pendingVoiceStore.delete(voice.id).catch(() => {});
          if (chatIdRef.current === voice.chatId) {
            setFailedVoices((prev) => prev.filter((v) => v.id !== voice.id));
          }
        }
      } catch (sendErr) {
        if (!dispatched) {
          const errMsg = (sendErr as Error)?.message || 'Failed to send voice message.';
          const updated = await pendingVoiceStore
            .setStatus(voice.id, 'failed', errMsg)
            .catch(() => null);
          if (chatIdRef.current === voice.chatId) {
            if (updated) {
              setFailedVoices((prev) =>
                prev.map((v) => (v.id === voice.id ? updated : v))
              );
            } else {
              await refreshFailedVoicesForChat(voice.chatId);
            }
          }
        }
      }
    } finally {
      setRetryingVoiceId((curr) => (curr === voice.id ? null : curr));
      setRetryingProgress((curr) => (curr?.voiceId === voice.id ? null : curr));
    }
  };

  const submitMessage = async () => {
    if (isStreaming || isListening || isSubmittingRef.current) return;
    const text = input.trim();
    if (!text && attachments.length === 0) return;
    isSubmittingRef.current = true;
    setMicError(null);
    const submitChatId = chatId;
    const useSearch = webSearchArmed;
    const atts = [...attachments];
    let dispatched = false;
    onChangeInput('');
    try {
      await onSendMessage(text, atts, useSearch, () => {
        dispatched = true;
        isSubmittingRef.current = false;
        if (chatIdRef.current === submitChatId) {
          onClearAttachmentsRef.current();
          onClearWebSearchRef.current();
        }
      });
    } catch {
      if (!dispatched && chatIdRef.current === submitChatId) {
        onChangeInputRef.current(input);
      }
    } finally {
      isSubmittingRef.current = false;
    }
  };

  const savedQuestionNormalized = useMemo(
    () => new Set(savedQuestions.map((q) => q.question.trim().toLowerCase())),
    [savedQuestions]
  );

  const isFirstMessageMode = messages.length === 0 && streamingText === null;

  useEffect(() => {
    if (isFirstMessageMode) {
      setBotExitDir(Math.random() < 0.5 ? 1 : -1);
    }
  }, [isFirstMessageMode, chatId]);

  const waitingExitCustom = {
    dir: botExitDir,
    dist: Math.max(320, (scrollRef.current?.clientWidth || 720) * 0.62),
  };

  return (
    <MotionConfig reducedMotion="user">
      <div
        className="relative flex-1 min-h-0 flex flex-col bg-slate-50 dark:bg-slate-950 overflow-hidden"
        onDragOver={(e) => {
          e.preventDefault();
          setIsDraggingOver(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) {
            setIsDraggingOver(false);
          }
        }}
        onDrop={handleDrop}
      >
        {/* Top dismissible error banner */}
        {errorBanner ? (
          <div
            role="alert"
            className="relative z-20 shrink-0 pt-14 px-4 pb-2.5 bg-red-50 dark:bg-red-950/70 border-b border-red-200 dark:border-red-900 flex items-center justify-between gap-3 text-sm text-red-800 dark:text-red-200"
          >
            <span className="truncate">{errorBanner}</span>
            <button
              type="button"
              onClick={onDismissError}
              aria-label="Dismiss error"
              className="h-7 w-7 inline-flex items-center justify-center rounded hover:bg-red-100 dark:hover:bg-red-900/60 shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        ) : null}

        {/* Top Area: Centered Cute Bot Buddy on empty chat -> Scrollable Message Feed once started */}
        <div
          ref={setScrollContainerRef}
          onScroll={handleScroll}
          className={
            isFirstMessageMode
              ? 'relative z-10 chat-scroll chat-scroll-split-hidden flex-1 min-h-0 overflow-y-auto overflow-x-hidden px-4 sm:px-8 pt-14 pb-3 flex flex-col items-center justify-end'
              : 'relative z-10 chat-scroll chat-scroll-split-hidden flex-1 min-h-0 overflow-y-auto overflow-x-hidden px-4 sm:px-6 lg:px-8 pt-16 pb-28'
          }
        >
          <AnimatePresence mode="popLayout" custom={waitingExitCustom}>
            {isFirstMessageMode ? (
              <motion.div
                key="waiting-bot-stage"
                custom={waitingExitCustom}
                variants={{
                  initial: { opacity: 0, scale: 0.96 },
                  animate: {
                    opacity: 1,
                    scale: 1,
                    transition: { duration: 0.32, ease: [0.22, 1, 0.36, 1] as const },
                  },
                  exit: (custom: { dir: 1 | -1; dist: number }) => ({
                    x: custom.dir * custom.dist,
                    rotate: custom.dir * 8,
                    opacity: [1, 1, 0],
                    transition: {
                      x: { duration: 0.84, ease: [0.22, 1, 0.36, 1] as const },
                      rotate: { duration: 0.84, ease: [0.22, 1, 0.36, 1] as const },
                      opacity: { duration: 0.84, times: [0, 0.68, 1], ease: 'linear' as const },
                    },
                  }),
                }}
                initial="initial"
                animate="animate"
                exit="exit"
                className="w-full flex justify-center pointer-events-auto"
              >
                <ChatWaitingHero
                  chatId={chatId}
                  inputValue={input}
                  isComposerFocused={isComposerFocused}
                  isRecording={isListening}
                  textareaRef={textareaRef}
                  onFocusComposer={() => {
                    textareaRef.current?.focus();
                  }}
                  onStopRecording={() => {
                    stopListening(true);
                  }}
                />
              </motion.div>
            ) : (
              <motion.div
                key="active-chat-feed"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.48, delay: 0.12, ease: [0.22, 1, 0.36, 1] }}
                className="max-w-[78rem] mx-auto"
              >

          {messages.map((msg, idx) => {
            const prevMsg = idx > 0 ? messages[idx - 1] : null;
            const isSameSender =
              Boolean(prevMsg) &&
              !prevMsg?.memoryStage &&
              !msg.memoryStage &&
              prevMsg?.role === msg.role;
            const topGapClass = idx === 0 ? '' : isSameSender ? 'mt-1.5' : 'mt-3.5';

            if (msg.memoryStage) {
              const isMemoryTarget =
                contextMenu?.target.kind === 'message' &&
                contextMenu.target.messageId === msg.id;
              return (
                <div
                  key={msg.id}
                  onContextMenu={(e) =>
                    openChatContextMenu(e, {
                      kind: 'message',
                      messageId: msg.id,
                      selectedText: (window.getSelection()?.toString() || '').trim(),
                    })
                  }
                  className={`${topGapClass} max-w-[68rem] mx-auto p-3.5 rounded-xl border bg-white/80 dark:bg-slate-900/60 text-xs text-slate-600 dark:text-slate-300 space-y-1 transition-shadow ${
                    isMemoryTarget
                      ? 'border-red-300 dark:border-red-700 ring-2 ring-red-400/35'
                      : 'border-slate-200 dark:border-slate-800'
                  }`}
                >
                  <div className="flex items-center justify-between text-slate-500 dark:text-slate-400 font-medium">
                    <span>Legacy Embedded Memory · Stage {msg.memoryStage}</span>
                  </div>
                  <p className="leading-relaxed text-slate-700 dark:text-slate-300">{msg.content}</p>
                </div>
              );
            }

            const isUser = msg.role === 'user';
            const assistantSegments = !isUser ? splitAssistantMessageByQa(msg.content) : null;
            const hasInlineQa = Boolean(assistantSegments?.some((s) => s.type === 'qa'));
            const isMessageContextTarget =
              contextMenu?.target.kind === 'message' &&
              contextMenu.target.messageId === msg.id;
            const displayAttachments = (msg.attachments || []).filter(
              (a) => a.textbookCode !== 'web_image'
            );
            const canDeleteSingleAtt = Boolean(
              msg.content.trim() || (msg.attachments?.length ?? 0) > 1
            );

            return (
              <div key={msg.id} className={`${topGapClass} flex flex-col ${isUser ? 'items-end' : 'items-start'}`}>
                <div
                  onContextMenu={(e) =>
                    openChatContextMenu(e, {
                      kind: 'message',
                      messageId: msg.id,
                      selectedText: (window.getSelection()?.toString() || '').trim(),
                    })
                  }
                  className={`${
                    isUser
                      ? 'max-w-[85%] px-1 py-0.5 text-slate-900 dark:text-slate-100 rounded-xl'
                      : 'max-w-[68rem] w-full rounded-xl px-4 py-2.5 border bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 border-slate-200 dark:border-slate-800'
                  } ${
                    isMessageContextTarget
                      ? 'ring-2 ring-red-400/45 dark:ring-red-500/45 transition-shadow'
                      : ''
                  }`}
                >
                  {hasInlineQa && assistantSegments ? (
                    <div className="space-y-3">
                      {assistantSegments.map((seg, sIdx) => {
                        if (seg.type === 'markdown') {
                          return (
                            <RichMessage
                              key={`${msg.id}_md_${sIdx}`}
                              content={seg.content}
                              variant="assistant"
                              webImages={webImagesByKey}
                              attachments={msg.attachments}
                              onZoomImage={setLightboxImage}
                            />
                          );
                        }
                        const item = seg.suggestion;
                        const isChecked = savedQuestionNormalized.has(
                          item.question.trim().toLowerCase()
                        );
                        const qaSample = `${item.question} ${item.answer}`;
                        const qaDir = detectDominantDirection(qaSample, 'ltr');
                        const isPersianQa = /[\u0600-\u06FF]/.test(qaSample);
                        return (
                          <div
                            key={`${msg.id}_qa_${sIdx}`}
                            dir={qaDir}
                            className={`rounded-xl border p-3.5 transition-colors space-y-2 ${
                              isChecked
                                ? 'bg-sky-50/75 dark:bg-sky-950/40 border-sky-300 dark:border-sky-700'
                                : 'bg-slate-50/80 dark:bg-slate-950/55 border-slate-200 dark:border-slate-800'
                            }`}
                          >
                            <div className="flex items-start justify-between gap-3">
                              <div className="min-w-0 flex-1 flex items-start gap-2.5 text-[15px] leading-relaxed">
                                {item.marker ? (
                                  <span className="shrink-0 min-w-[1.45rem] h-[1.45rem] px-1 mt-0.5 rounded-md bg-sky-50 dark:bg-sky-950/60 border border-sky-200/85 dark:border-sky-800/75 text-xs font-semibold tabular-nums text-sky-700 dark:text-sky-300 inline-flex items-center justify-center">
                                    {item.marker}
                                  </span>
                                ) : null}
                                <div
                                  dir="auto"
                                  className="bidi-plaintext flex-1 min-w-0 font-medium text-slate-900 dark:text-slate-100"
                                >
                                  <RichInlineText
                                    text={item.question}
                                    variant="assistant"
                                    parentDir={qaDir}
                                  />
                                </div>
                              </div>
                              <label
                                title="Check to add to your Questions list & EXAM flashcards"
                                className={`shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium cursor-pointer select-none transition-colors ${
                                  isChecked
                                    ? 'bg-sky-100/85 dark:bg-sky-900/55 border-sky-300 dark:border-sky-700 text-sky-800 dark:text-sky-200'
                                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-sky-300 dark:hover:border-sky-700'
                                }`}
                              >
                                <input
                                  type="checkbox"
                                  checked={isChecked}
                                  aria-label={`Save question to list: ${item.question}`}
                                  onChange={(e) => onToggleSuggestedQa(item, e.target.checked)}
                                  className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500 cursor-pointer"
                                />
                                <span>{isChecked ? 'Saved' : 'Save to list'}</span>
                              </label>
                            </div>

                            <div className="text-xs sm:text-[13.5px] text-slate-700 dark:text-slate-300 leading-relaxed ps-0.5">
                              <span className="font-semibold text-slate-700 dark:text-slate-300">
                                {isPersianQa ? 'پاسخ:' : 'Answer:'}{' '}
                              </span>
                              <div className="mt-1">
                                <RichMessage
                                  content={item.answer}
                                  variant="assistant"
                                  webImages={webImagesByKey}
                                  attachments={msg.attachments}
                                  onZoomImage={setLightboxImage}
                                />
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <RichMessage
                      content={msg.content}
                      variant={isUser ? 'user' : 'assistant'}
                      webImages={webImagesByKey}
                      attachments={msg.attachments}
                      onZoomImage={setLightboxImage}
                    />
                  )}

                  {/* Image & document attachments */}
                  {displayAttachments.length > 0 ? (
                    <div className="mt-2.5 flex flex-wrap gap-2">
                      {displayAttachments
                        .filter((a) => a.kind === 'image' && a.dataUrl)
                        .map((img) => {
                          const isAttTarget =
                            contextMenu?.target.kind === 'messageAttachment' &&
                            contextMenu.target.messageId === msg.id &&
                            contextMenu.target.attachmentId === img.id;
                          return brokenImageIds[img.id] ? (
                            <div
                              key={img.id}
                              onContextMenu={(e) =>
                                openChatContextMenu(e, {
                                  kind: 'messageAttachment',
                                  messageId: msg.id,
                                  attachmentId: img.id,
                                  attachmentKind: 'image',
                                  canDeleteOnlyAttachment: canDeleteSingleAtt,
                                })
                              }
                              className={`inline-flex items-center gap-2 px-3 py-2 rounded-lg border bg-white dark:bg-slate-900 text-xs text-slate-700 dark:text-slate-200 ${
                                isAttTarget
                                  ? 'border-red-400 ring-2 ring-red-400/45'
                                  : 'border-slate-200 dark:border-slate-700'
                              }`}
                            >
                              <ImageIcon className="w-4 h-4 text-sky-600 dark:text-sky-400 shrink-0" />
                              <span className="max-w-[14rem] truncate">{img.name}</span>
                            </div>
                          ) : (
                            <button
                              key={img.id}
                              type="button"
                              onClick={() =>
                                setLightboxImage({ src: img.dataUrl!, name: img.name })
                              }
                              onContextMenu={(e) =>
                                openChatContextMenu(e, {
                                  kind: 'messageAttachment',
                                  messageId: msg.id,
                                  attachmentId: img.id,
                                  attachmentKind: 'image',
                                  canDeleteOnlyAttachment: canDeleteSingleAtt,
                                })
                              }
                              aria-label={`Zoom image ${img.name}`}
                              className={`group relative rounded-lg overflow-hidden border bg-white dark:bg-slate-950 focus-visible:outline-2 focus-visible:outline-sky-500 ${
                                isAttTarget
                                  ? 'border-red-400 ring-2 ring-red-400/45'
                                  : 'border-slate-200 dark:border-slate-700'
                              }`}
                            >
                              <img
                                src={img.dataUrl}
                                alt={img.name}
                                referrerPolicy="no-referrer"
                                onError={() =>
                                  setBrokenImageIds((prev) => ({ ...prev, [img.id]: true }))
                                }
                                className="h-32 w-48 object-cover transition-transform duration-150 group-hover:scale-105"
                              />
                            </button>
                          );
                        })}
                      {displayAttachments
                        .filter((a) => a.kind === 'text' && a.textContent)
                        .map((docAtt) => {
                          const isDocTarget =
                            contextMenu?.target.kind === 'messageAttachment' &&
                            contextMenu.target.messageId === msg.id &&
                            contextMenu.target.attachmentId === docAtt.id;
                          return (
                            <button
                              key={docAtt.id}
                              type="button"
                              onClick={() =>
                                setPreviewTextDoc({
                                  name: docAtt.name,
                                  content: docAtt.textContent || '',
                                })
                              }
                              onContextMenu={(e) =>
                                openChatContextMenu(e, {
                                  kind: 'messageAttachment',
                                  messageId: msg.id,
                                  attachmentId: docAtt.id,
                                  attachmentKind: 'file',
                                  canDeleteOnlyAttachment: canDeleteSingleAtt,
                                })
                              }
                              aria-label={`Preview attached file ${docAtt.name}`}
                              className={`inline-flex items-center gap-2 px-3 py-2 rounded-lg border bg-white dark:bg-slate-900 hover:border-sky-300 dark:hover:border-sky-700 text-xs font-medium text-slate-700 dark:text-slate-200 transition-colors focus-visible:outline-2 focus-visible:outline-sky-500 ${
                                isDocTarget
                                  ? 'border-red-400 ring-2 ring-red-400/45'
                                  : 'border-slate-200 dark:border-slate-700'
                              }`}
                            >
                              <FileText className="w-4 h-4 text-sky-600 dark:text-sky-400 shrink-0" />
                              <span className="max-w-[15rem] truncate">{docAtt.name}</span>
                            </button>
                          );
                        })}
                    </div>
                  ) : null}

                </div>
              </div>
            );
          })}

          {/* Live streaming assistant reply */}
          {streamingText !== null ? (
            <div
              className={`${
                messages.length === 0
                  ? ''
                  : !messages[messages.length - 1]?.memoryStage &&
                    messages[messages.length - 1]?.role === 'assistant'
                  ? 'mt-1.5'
                  : 'mt-3.5'
              } flex flex-col items-start`}
            >
              <div className="max-w-[68rem] w-full rounded-xl px-4 py-2.5 border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100">
                {streamingText ? (
                  <RichMessage
                    content={streamingText}
                    variant="assistant"
                    webImages={webImagesByKey}
                    onZoomImage={setLightboxImage}
                  />
                ) : (
                  <div className="inline-flex items-center gap-2 text-sm text-slate-500 dark:text-slate-400">
                    <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
                    <span>Thinking…</span>
                  </div>
                )}
              </div>
            </div>
          ) : null}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Drag-over indicator */}
        {isDraggingOver ? (
          <div className="absolute inset-4 z-30 rounded-xl border-2 border-dashed border-sky-500 bg-sky-50/90 dark:bg-sky-950/85 flex items-center justify-center pointer-events-none">
            <p className="font-display text-base font-semibold text-sky-800 dark:text-sky-200">
              Drop images, PDFs, Word (.docx), or text files to attach
            </p>
          </div>
        ) : null}

        {/* Persistent Prompt Bar: centered on first message, floats directly over the scroll feed once active */}
        <motion.footer
          layout="position"
          layoutDependency={isFirstMessageMode}
          transition={{
            layout: {
              duration: messages.length <= 1 ? 0.78 : 0.22,
              ease: [0.22, 1, 0.36, 1],
            },
          }}
          className={
            isFirstMessageMode
              ? 'pointer-events-none relative z-20 shrink-0 w-full max-w-[44rem] mx-auto px-4 sm:px-8 pt-0 pb-[max(8px,env(safe-area-inset-bottom))] flex flex-col gap-2 select-none transition-[max-width,padding] duration-[780ms] ease-[cubic-bezier(0.22,1,0.36,1)]'
              : 'pointer-events-none absolute bottom-0 inset-x-0 z-20 w-full max-w-[120rem] mx-auto px-3 sm:px-4 pb-[max(14px,env(safe-area-inset-bottom))] flex flex-col gap-2 select-none transition-[max-width,padding] duration-[780ms] ease-[cubic-bezier(0.22,1,0.36,1)]'
          }
        >
          {/* Jump-to-bottom button anchored independently above the composer footer so toggling it never shifts the text box */}
          <AnimatePresence>
            {!isFirstMessageMode && showJumpBottom ? (
              <motion.div
                key="jump-to-bottom-btn"
                initial={{ opacity: 0, y: 6, scale: 0.96 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: 6, scale: 0.96 }}
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                className="pointer-events-auto absolute bottom-full right-4 sm:right-5 mb-2"
              >
                <button
                  type="button"
                  onClick={() => scrollToBottom('smooth')}
                  aria-label="Jump to bottom"
                  title="Jump to bottom"
                  className="h-9 w-9 rounded-full border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 backdrop-blur-md shadow-md text-slate-700 dark:text-slate-200 inline-flex items-center justify-center opacity-40 hover:opacity-100 focus-visible:opacity-100 hover:bg-slate-50 dark:hover:bg-slate-800 transition-all duration-200 focus-visible:outline-2 focus-visible:outline-sky-600"
                >
                  <ArrowDown className="w-4 h-4" />
                </button>
              </motion.div>
            ) : null}
          </AnimatePresence>
          {isSearchingWeb ||
          Boolean(fileProcessingStatus) ||
          attachments.length > 0 ? (
            <div className="pointer-events-auto rounded-xl border border-slate-200/80 dark:border-slate-700/80 bg-white/85 dark:bg-slate-900/85 backdrop-blur-md shadow-[0_6px_22px_-6px_rgba(15,23,42,0.12)] px-3 py-2 space-y-2">
              {fileProcessingStatus ? (
                <div className="flex items-center gap-2 text-xs text-sky-700 dark:text-sky-300 font-medium">
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  <span>{fileProcessingStatus}</span>
                </div>
              ) : null}

              {isSearchingWeb ? (
                <div className="flex items-center gap-2 text-xs text-sky-700 dark:text-sky-300 font-medium">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Searching Google before sending…</span>
                </div>
              ) : null}

              {attachments.length > 0 ? (
                <div className="flex flex-wrap gap-2">
                  {attachments.map((att) =>
                    att.kind === 'image' && att.dataUrl ? (
                      <div
                        key={att.id}
                        onContextMenu={(e) =>
                          openChatContextMenu(e, {
                            kind: 'pendingAttachment',
                            attachmentId: att.id,
                            attachmentKind: 'image',
                          })
                        }
                        className="relative group rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden bg-slate-50 dark:bg-slate-800"
                      >
                        {brokenImageIds[att.id] ? (
                          <div className="h-14 px-2.5 flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-200 pr-7">
                            <ImageIcon className="w-4 h-4 text-sky-600 dark:text-sky-400 shrink-0" />
                            <span className="max-w-[9rem] truncate">{att.name}</span>
                          </div>
                        ) : (
                          <img
                            src={att.dataUrl}
                            alt={att.name}
                            title={att.name}
                            referrerPolicy="no-referrer"
                            onError={() =>
                              setBrokenImageIds((prev) => ({ ...prev, [att.id]: true }))
                            }
                            className="h-14 w-20 object-cover"
                          />
                        )}
                        <button
                          type="button"
                          onClick={() => onRemoveAttachment(att.id)}
                          aria-label={`Remove ${att.name}`}
                          className="absolute top-1 right-1 h-5 w-5 rounded-full bg-slate-900/75 text-white inline-flex items-center justify-center hover:bg-slate-900"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    ) : (
                      <div
                        key={att.id}
                        onContextMenu={(e) =>
                          openChatContextMenu(e, {
                            kind: 'pendingAttachment',
                            attachmentId: att.id,
                            attachmentKind: 'file',
                          })
                        }
                        className="relative group inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 pl-2.5 pr-7 py-2 text-xs text-slate-700 dark:text-slate-200"
                      >
                        <button
                          type="button"
                          onClick={() =>
                            setPreviewTextDoc({
                              name: att.name,
                              content: att.textContent || '',
                            })
                          }
                          aria-label={`Preview ${att.name}`}
                          className="inline-flex items-center gap-1.5 text-left hover:text-sky-700 dark:hover:text-sky-300"
                        >
                          <FileText className="w-4 h-4 text-sky-600 dark:text-sky-400 shrink-0" />
                          <span className="max-w-[12rem] truncate font-medium">{att.name}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => onRemoveAttachment(att.id)}
                          aria-label={`Remove ${att.name}`}
                          className="absolute top-1/2 -translate-y-1/2 right-1.5 h-5 w-5 rounded-full bg-slate-200/80 dark:bg-slate-700 text-slate-700 dark:text-slate-200 inline-flex items-center justify-center hover:bg-slate-300 dark:hover:bg-slate-600"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    )
                  )}
                </div>
              ) : null}
            </div>
          ) : null}

          <div className="w-full flex flex-col items-center">
            <form
              data-testid="chat-dictation-box"
              data-listening={isListening ? 'true' : 'false'}
              data-finalizing={isFinalizingDictation ? 'true' : 'false'}
              onSubmit={(e) => {
                e.preventDefault();
                void submitMessage();
              }}
              className={`dictation-box pointer-events-auto relative border flex flex-col backdrop-blur-md ${
                isListening
                  ? 'is-listening'
                  : `${
                      !isFirstMessageMode &&
                      !isComposerFocused &&
                      !input.trim() &&
                      !isStreaming &&
                      !isFinalizingDictation &&
                      !micError &&
                      failedVoices.length === 0 &&
                      attachments.length === 0 &&
                      !webSearchArmed &&
                      !fileProcessingStatus &&
                      !isSearchingWeb
                        ? 'opacity-40 hover:opacity-100 focus-within:opacity-100 '
                        : ''
                    }${
                      micError
                        ? 'border-red-300/85 dark:border-red-500/45 bg-white/85 dark:bg-slate-900/85 shadow-[0_6px_22px_-6px_rgba(239,68,68,0.16)]'
                        : failedVoices.length > 0
                          ? 'border-amber-300/70 dark:border-amber-500/35 bg-white/85 dark:bg-slate-900/85 shadow-[0_6px_22px_-6px_rgba(15,23,42,0.12)]'
                          : `bg-white/85 dark:bg-slate-900/85 ${
                              webSearchArmed
                                ? 'border-sky-300/90 dark:border-sky-500/55 focus-within:border-sky-400 dark:focus-within:border-sky-400'
                                : 'focus-within:border-[#cbd5e1] dark:focus-within:border-slate-600'
                            } focus-within:shadow-[0_6px_20px_rgba(15,23,42,0.07)] ${
                              webSearchArmed
                                ? 'shadow-[0_8px_24px_-10px_rgba(14,165,233,0.18)]'
                                : isFirstMessageMode
                                  ? 'border-[#e2e8f0] dark:border-slate-700/80 shadow-[0_4px_14px_rgba(15,23,42,0.04)]'
                                  : 'border-[#e2e8f0] dark:border-slate-700/80 shadow-[0_6px_22px_-6px_rgba(15,23,42,0.1)]'
                            }`
                    }`
              }`}
            >
              <AnimatePresence initial={false}>
                {failedVoices.length > 0 && !isListening && !isFinalizingDictation ? (
                  <motion.div
                    key="integrated-failed-voices"
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                    className="overflow-hidden border-b border-amber-500/15 dark:border-amber-400/15 bg-amber-50/70 dark:bg-amber-500/[0.06]"
                  >
                    <div className="divide-y divide-amber-500/10 dark:divide-amber-400/10">
                      {failedVoices.map((voice) => {
                        const isRetryingThis = retryingVoiceId === voice.id;
                        const durationText =
                          voice.totalDurationMs > 0
                            ? formatVoiceDurationShort(voice.totalDurationMs)
                            : '';
                        return (
                          <div
                            key={voice.id}
                            onContextMenu={(e) =>
                              openChatContextMenu(e, {
                                kind: 'failedVoice',
                                voiceId: voice.id,
                              })
                            }
                            className="flex items-center justify-between gap-3 pl-[14px] pr-2 py-1.5"
                          >
                            <div className="min-w-0 flex-1 flex items-center gap-2">
                              <Mic className="w-3.5 h-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                              <div className="min-w-0 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                                <span className="text-xs font-medium text-slate-800 dark:text-slate-100 whitespace-nowrap tabular-nums">
                                  Voice not sent{durationText ? ` · ${durationText}` : ''}
                                </span>
                                {voice.lastError ? (
                                  <span
                                    title={voice.lastError}
                                    className="text-[11.5px] text-amber-700/90 dark:text-amber-300/80 truncate max-w-[28rem]"
                                  >
                                    {voice.lastError}
                                  </span>
                                ) : null}
                              </div>
                            </div>
                            <div className="flex items-center gap-1 shrink-0">
                              <button
                                type="button"
                                onClick={() => void handleResendVoice(voice)}
                                disabled={Boolean(retryingVoiceId) || isListening || isStreaming}
                                className="h-7 px-3 rounded-lg bg-amber-600 hover:bg-amber-700 dark:bg-amber-500 dark:hover:bg-amber-400 text-white dark:text-slate-950 text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-55 transition-colors cursor-pointer whitespace-nowrap"
                              >
                                {isRetryingThis ? (
                                  <>
                                    <Loader2 className="w-3 h-3 animate-spin" />
                                    <span>
                                      {retryingProgress?.voiceId === voice.id &&
                                      retryingProgress.total > 1
                                        ? `Sending ${retryingProgress.current}/${retryingProgress.total}…`
                                        : 'Sending…'}
                                    </span>
                                  </>
                                ) : (
                                  <>
                                    <RotateCw className="w-3 h-3" />
                                    <span>Resend voice</span>
                                  </>
                                )}
                              </button>
                              <button
                                type="button"
                                onClick={() => void handleDiscardFailedVoice(voice.id)}
                                disabled={isRetryingThis}
                                aria-label="Discard failed voice"
                                title="Discard saved voice"
                                className="h-7 w-7 rounded-lg hover:bg-amber-500/15 text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-100 inline-flex items-center justify-center disabled:opacity-40 transition-colors"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </motion.div>
                ) : null}
              </AnimatePresence>

              <div className="relative w-full min-h-[56px] flex items-end gap-1.5 py-2 pl-[18px] sm:pl-[22px] pr-2.5">
                <AnimatePresence>
                  {micError && !isListening && !isFinalizingDictation ? (
                    <motion.div
                      key={micError}
                      role="status"
                      aria-live="polite"
                      onClick={() => {
                        setMicError(null);
                        textareaRef.current?.focus();
                      }}
                      initial={{ opacity: 0, y: 6, filter: 'blur(3px)' }}
                      animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
                      exit={{ opacity: 0, y: -5, filter: 'blur(3px)' }}
                      transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                      className={`bidi-plaintext absolute inset-y-0 left-[18px] sm:left-[22px] ${
                        isStreaming ? 'right-[112px]' : 'right-[54px]'
                      } z-[2] flex items-center cursor-text select-none`}
                    >
                      <span className="text-[12.5px] sm:text-[13.5px] leading-snug text-red-600 dark:text-red-400 font-medium line-clamp-2">
                        {micError}
                      </span>
                    </motion.div>
                  ) : null}
                </AnimatePresence>

                {isListening || isFinalizingDictation ? (
                  <div
                    ref={liveDictationRef}
                    data-testid="live-dictation-strip"
                    dir="auto"
                    aria-live="polite"
                    className={`bidi-plaintext dictation-live-text chat-scroll flex-1 min-w-0 min-h-[40px] py-[9px] text-[15px] leading-[22px] overflow-y-auto me-1 ${
                      isFirstMessageMode ? 'max-h-[54dvh]' : 'max-h-[72dvh]'
                    }`}
                  >
                    {dictationView.confirmedDisplay ? (
                      <span
                        data-testid="dict-confirmed"
                        className="text-[#0f172a] dark:text-slate-100"
                      >
                        {dictationView.confirmedDisplay}
                      </span>
                    ) : null}
                    {dictationView.tentativeDisplay ? (
                      <span
                        data-testid="dict-tentative"
                        className="text-[#94a3b8] dark:text-slate-400"
                      >
                        {dictationView.tentativeDisplay}
                      </span>
                    ) : null}
                  </div>
                ) : (
                  <>
                    <label htmlFor="chat-composer-input" className="sr-only">
                      Ask your study tutor
                    </label>
                    <textarea
                      id="chat-composer-input"
                      ref={textareaRef}
                      dir="auto"
                      rows={1}
                      value={input}
                      onFocus={() => setIsComposerFocused(true)}
                      onBlur={() => setIsComposerFocused(false)}
                      onChange={(e) => {
                        if (micError) setMicError(null);
                        onChangeInput(e.target.value);
                      }}
                      onPaste={handlePaste}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault();
                          void submitMessage();
                          return;
                        }
                        const undoPressed = isUndoShortcut(e);
                        const redoPressed = !undoPressed && isRedoShortcut(e);
                        if (
                          (undoPressed || redoPressed) &&
                          e.key.toLowerCase() !== 'z' &&
                          e.key.toLowerCase() !== 'y' &&
                          typeof document.execCommand === 'function'
                        ) {
                          e.preventDefault();
                          document.execCommand(undoPressed ? 'undo' : 'redo');
                        }
                      }}
                      placeholder={
                        webSearchArmed ? 'Ask something new from the web...' : 'Ask a question...'
                      }
                      className={`bidi-plaintext flex-1 min-w-0 min-h-[40px] resize-none overflow-hidden border-0 bg-transparent py-[9px] text-[15px] leading-[22px] text-[#0f172a] dark:text-slate-100 placeholder:text-[#94a3b8] dark:placeholder:text-slate-500 focus:outline-none transition-opacity duration-200 ${
                        micError ? 'opacity-0 pointer-events-none' : ''
                      }`}
                    />
                    {isStreaming ? (
                      <button
                        type="button"
                        onClick={onCancelStream}
                        aria-label="Stop generating"
                        title="Stop generating"
                        className="relative z-[2] h-[32px] mb-1 px-2.5 rounded-lg bg-slate-800 dark:bg-slate-700 hover:bg-slate-900 text-white text-xs font-medium inline-flex items-center gap-1.5 shrink-0 transition-colors"
                      >
                        <Square className="w-3 h-3 fill-current" />
                        <span>Stop</span>
                      </button>
                    ) : null}
                  </>
                )}

                <button
                  type="button"
                  data-testid="mic-equalizer-btn"
                  disabled={isFinalizingDictation}
                  onClick={() => {
                    if (isListening) {
                      stopListening(true);
                    } else if (!isFinalizingDictation) {
                      handleStartListening();
                    }
                  }}
                  aria-pressed={isListening}
                  aria-label={
                    isFinalizingDictation
                      ? 'Transcribing voice input'
                      : isListening
                        ? 'Stop voice input'
                        : 'Start voice input'
                  }
                  title={
                    isFinalizingDictation
                      ? 'Transcribing voice input (Esc to cancel)'
                      : isListening
                        ? 'Stop voice input (Enter · Esc to cancel)'
                        : 'Start voice input'
                  }
                  className="mic-eq-btn relative z-[2] focus-visible:outline-2 focus-visible:outline-sky-600 disabled:opacity-50"
                >
                  <svg
                    className="mic-eq-svg"
                    viewBox="0 0 24 24"
                    aria-hidden="true"
                  >
                    <rect x="9" y="3" width="6" height="11" rx="3" />
                    <path d="M5 11a7 7 0 0 0 14 0" />
                    <line x1="12" y1="18" x2="12" y2="21" />
                    <line x1="8" y1="21" x2="16" y2="21" />
                  </svg>

                  <div className="mic-eq-wrap" aria-hidden="true">
                    {[0, 1, 2, 3, 4].map((barIdx) => (
                      <span
                        key={barIdx}
                        ref={(el) => {
                          eqBarsRef.current[barIdx] = el;
                        }}
                        className="mic-eq-bar"
                      />
                    ))}
                  </div>
                </button>
              </div>
            </form>
          </div>
        </motion.footer>

        {/* Bottom balance spacer keeps empty-chat position anchored so box grows upward from top */}
        <div
          aria-hidden="true"
          className={
            isFirstMessageMode
              ? 'shrink-0 h-[clamp(16px,28dvh,260px)] pointer-events-none'
              : 'h-0 overflow-hidden pointer-events-none'
          }
        />

        {/* Image Zoom Lightbox */}
        {lightboxImage ? (
          <div
            className="fixed inset-0 z-50 bg-slate-950/80 flex items-center justify-center p-6"
            onClick={() => setLightboxImage(null)}
          >
            <div
              className="relative max-w-6xl max-h-[90vh] flex flex-col items-center gap-3"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => setLightboxImage(null)}
                aria-label="Close image zoom"
                className="self-end h-9 px-3 rounded-lg bg-slate-900/90 text-white text-xs font-medium inline-flex items-center gap-1.5 hover:bg-slate-800"
              >
                <X className="w-4 h-4" />
                <span>Close</span>
              </button>
              <img
                src={lightboxImage.src}
                alt={lightboxImage.name}
                referrerPolicy="no-referrer"
                className="max-w-full max-h-[80vh] rounded-xl bg-white object-contain shadow-2xl"
              />
              <div className="text-xs text-slate-300">{lightboxImage.name}</div>
            </div>
          </div>
        ) : null}
        {/* Text Document Preview Modal */}
        {previewTextDoc ? (
          <div
            role="dialog"
            aria-modal="true"
            aria-label={`Preview ${previewTextDoc.name}`}
            className="fixed inset-0 z-50 bg-slate-950/75 flex items-center justify-center p-6"
            onClick={() => setPreviewTextDoc(null)}
          >
            <div
              className="relative w-full max-w-2xl max-h-[82vh] rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-2xl flex flex-col overflow-hidden"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 min-w-0">
                  <FileText className="w-4 h-4 text-sky-600 dark:text-sky-400 shrink-0" />
                  <span className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
                    {previewTextDoc.name}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setPreviewTextDoc(null)}
                  aria-label="Close file preview"
                  className="h-7 w-7 rounded-md text-slate-500 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800 inline-flex items-center justify-center shrink-0"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <pre className="doc-scroll flex-1 min-h-0 overflow-y-auto p-4 text-xs leading-relaxed text-slate-800 dark:text-slate-200 whitespace-pre-wrap break-words font-mono">
                {previewTextDoc.content}
              </pre>
            </div>
          </div>
        ) : null}
        {/* Right-Click Context Menu Popup */}
        {contextMenu && typeof document !== 'undefined'
          ? createPortal(
              <div
                ref={contextMenuRef}
                role="menu"
                aria-label="Chat item actions"
                onContextMenu={(e) => e.preventDefault()}
                style={{
                  left: `${
                    contextMenuCoords?.left ??
                    clampContextMenuPosition(
                      contextMenu.clientX,
                      contextMenu.clientY,
                      156,
                      44,
                      typeof window !== 'undefined' ? window.innerWidth : 1200,
                      typeof window !== 'undefined' ? window.innerHeight : 800
                    ).left
                  }px`,
                  top: `${
                    contextMenuCoords?.top ??
                    clampContextMenuPosition(
                      contextMenu.clientX,
                      contextMenu.clientY,
                      156,
                      44,
                      typeof window !== 'undefined' ? window.innerWidth : 1200,
                      typeof window !== 'undefined' ? window.innerHeight : 800
                    ).top
                  }px`,
                }}
                className="fixed z-[75] min-w-[7.25rem] rounded-lg border border-slate-200/95 dark:border-slate-700/90 bg-white/95 dark:bg-slate-900/95 backdrop-blur-md shadow-[0_10px_28px_-6px_rgba(15,23,42,0.22)] p-1 flex flex-col gap-0.5 select-none"
              >
                {contextMenu.target.kind === 'message' ? (
                  <>
                    {contextMenu.target.selectedText ? (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => {
                          const txt = contextMenu.target.kind === 'message'
                            ? contextMenu.target.selectedText
                            : '';
                          if (txt) {
                            void navigator.clipboard?.writeText(txt).catch(() => {});
                          }
                          setContextMenu(null);
                        }}
                        className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 inline-flex items-center gap-2 transition-colors cursor-pointer"
                      >
                        <Copy className="w-3.5 h-3.5 shrink-0 text-slate-500 dark:text-slate-400" />
                        <span>Copy</span>
                      </button>
                    ) : null}
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        const targetMsgId =
                          contextMenu.target.kind === 'message'
                            ? contextMenu.target.messageId
                            : null;
                        setContextMenu(null);
                        if (targetMsgId) {
                          void onDeleteMessage(targetMsgId);
                        }
                      }}
                      className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/50 inline-flex items-center gap-2 transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5 shrink-0" />
                      <span>Delete</span>
                    </button>
                  </>
                ) : contextMenu.target.kind === 'messageAttachment' ? (
                  <>
                    {contextMenu.target.canDeleteOnlyAttachment ? (
                      <>
                        <button
                          type="button"
                          role="menuitem"
                          onClick={() => {
                            const tgt = contextMenu.target;
                            setContextMenu(null);
                            if (tgt.kind === 'messageAttachment') {
                              void onDeleteMessageAttachment(
                                tgt.messageId,
                                tgt.attachmentId
                              );
                            }
                          }}
                          className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/50 inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                        >
                          <Trash2 className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            Delete{' '}
                            {contextMenu.target.attachmentKind === 'image'
                              ? 'image'
                              : 'file'}
                          </span>
                        </button>
                        <button
                          type="button"
                          role="menuitem"
                          onClick={() => {
                            const tgt = contextMenu.target;
                            setContextMenu(null);
                            if (tgt.kind === 'messageAttachment') {
                              void onDeleteMessage(tgt.messageId);
                            }
                          }}
                          className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                        >
                          <Trash2 className="w-3.5 h-3.5 shrink-0 text-slate-500 dark:text-slate-400" />
                          <span>Delete message</span>
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => {
                          const tgt = contextMenu.target;
                          setContextMenu(null);
                          if (tgt.kind === 'messageAttachment') {
                            void onDeleteMessageAttachment(
                              tgt.messageId,
                              tgt.attachmentId
                            );
                          }
                        }}
                        className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/50 inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                      >
                        <Trash2 className="w-3.5 h-3.5 shrink-0" />
                        <span>Delete</span>
                      </button>
                    )}
                  </>
                ) : contextMenu.target.kind === 'pendingAttachment' ? (
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      const tgt = contextMenu.target;
                      setContextMenu(null);
                      if (tgt.kind === 'pendingAttachment') {
                        onRemoveAttachment(tgt.attachmentId);
                      }
                    }}
                    className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/50 inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Trash2 className="w-3.5 h-3.5 shrink-0" />
                    <span>Delete</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      const tgt = contextMenu.target;
                      setContextMenu(null);
                      if (tgt.kind === 'failedVoice') {
                        void handleDiscardFailedVoice(tgt.voiceId);
                      }
                    }}
                    className="w-full px-2.5 py-1.5 rounded-md text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/50 inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Trash2 className="w-3.5 h-3.5 shrink-0" />
                    <span>Delete</span>
                  </button>
                )}
              </div>,
              document.body
            )
          : null}
      </div>
    </MotionConfig>
  );
}
