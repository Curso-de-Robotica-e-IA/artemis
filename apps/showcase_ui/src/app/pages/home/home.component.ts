/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { Component, signal, computed, effect, inject, untracked, OnInit, OnDestroy, ChangeDetectionStrategy } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { AgentService } from '../../services/agent.service';
import {
  CustomEndpointModel,
  ProModelTargetKey,
  ProModelTargetState,
  SupportedProviderOption,
  SystemService
} from '../../services/system.service';
import {
  AdbServerConnectionResult,
  AdbServerDevice,
  DeviceInfo,
  ProbeResult
} from '../../core/models/system.model';
import {
  AppReference,
  SmartSuggestion,
  SuggestionCategory
} from '../../core/data/smart-tasks.data';
import { TaskRecommendationService } from '../../core/services/task-recommendation.service';
import {
  DEFAULT_EXPLORER_MODE,
  DEFAULT_VERIFICATION_LEVEL,
  EXPLORER_MODES,
  ExplorerModeId,
  TuningLevel,
  VERIFICATION_LEVELS,
  VerificationLevelId,
  levelIndex,
  notchPercent
} from '../../core/models/pro-tuning.model';

export type TuningKind = 'verify' | 'explore';

export interface TargetDraftState {
  provider: string;
  model: string;
  edited: boolean;
  isSaving: boolean;
  isResetting: boolean;
  isFetching: boolean;
  saveMessage: string | null;
  saveError: string | null;
  fetchWarning: string | null;
}

const DEFAULT_PROVIDER_OPTIONS: SupportedProviderOption[] = [
  { id: 'ollama', label: 'Ollama (Local)', uses_base_url: true, env_key: 'OPENAI_BASE_URL' },
  { id: 'google', label: 'Google Gemini', uses_base_url: false, env_key: 'GEMINI_API_KEY' },
  { id: 'openai', label: 'OpenAI', uses_base_url: false, env_key: 'OPENAI_API_KEY' },
  { id: 'openrouter', label: 'OpenRouter', uses_base_url: false, env_key: 'OPEN_ROUTER_API_KEY' },
  { id: 'anthropic', label: 'Anthropic', uses_base_url: false, env_key: 'ANTHROPIC_API_KEY' },
  { id: 'xai', label: 'xAI (Grok)', uses_base_url: false, env_key: 'XAI_API_KEY' },
  { id: 'vllm', label: 'vLLM (Local)', uses_base_url: true, env_key: 'OPENAI_BASE_URL' },
  { id: 'custom', label: 'Custom OpenAI-Compatible', uses_base_url: true, env_key: 'OPENAI_BASE_URL' },
  { id: 'vertexai', label: 'Google Vertex AI', uses_base_url: false, env_key: null }
];

function createEmptyTargetDraft(provider: string = 'google', model: string = ''): TargetDraftState {
  return {
    provider,
    model,
    edited: false,
    isSaving: false,
    isResetting: false,
    isFetching: false,
    saveMessage: null,
    saveError: null,
    fetchWarning: null
  };
}

/** One 2x2 px square of the "maxed out" dither texture drawn over a slider rail. */
export interface DitherPixel {
  /** Horizontal position as a percentage of the rail width. */
  x: number;
  /** Row offset in px (rail is 6 px tall, three 2 px rows). */
  y: number;
  /** Resting opacity; squares near the thumb are stronger. */
  opacity: number;
  /** Animation delay in ms so the texture spreads leftwards from the thumb. */
  delay: number;
}

/**
 * Seeded pixels keep the slider texture stable across renders.
 * Delays increase with distance from the thumb to animate from right to left.
 */
function buildDitherPixels(count = 260, seed = 7): DitherPixel[] {
  let state = seed >>> 0;
  const rand = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
  const pixels: DitherPixel[] = [];
  for (let i = 0; i < count; i++) {
    const x = rand() * 100;
    const y = Math.floor(rand() * 3) * 2;
    pixels.push({
      x: Math.round(x * 10) / 10,
      y,
      opacity: Math.round((0.35 + 0.4 * rand()) * 100) / 100,
      // 8 ms per percent: the front takes ~0.8 s to reach the left end.
      delay: Math.round((100 - x) * 8)
    });
  }
  return pixels;
}

/** Shared view model for the verification and screen-reading sliders. */
export interface TuningSliderVm {
  kind: TuningKind;
  name: string;
  /** One-word meaning of each end of the track, e.g. ["Off", "Strict"]. */
  ends: readonly [string, string];
  ladder: readonly TuningLevel[];
  index: number;
  level: TuningLevel;
  /** 0..1 position of the thumb along the track. */
  fraction: number;
}

export type { AppReference, SmartSuggestion, SuggestionCategory };

type AdbGuideTab = 'emulator' | 'usb' | 'wifi' | 'remote';


@Component({
  selector: 'app-home',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './home.component.html',
  changeDetection: ChangeDetectionStrategy.Eager,
  styleUrl: './home.component.scss'
})
export class HomeComponent implements OnInit, OnDestroy {
  public agentService = inject(AgentService);
  public systemService = inject(SystemService);
  public taskRecService = inject(TaskRecommendationService);
  private router = inject(Router);

  // High-level navigation mode: 'diagnostics' (System Setup Guide) vs 'launcher' (Task Execution)
  public activeTab = signal<'diagnostics' | 'launcher'>('launcher');

  // Interactive guide sub-tab inside the ADB section
  public activeAdbGuideTab = signal<AdbGuideTab>('emulator');
  public emulatorSetupMode = signal<'studio' | 'cli'>('studio');

  // Collapsible Vision OCR & full config viewer toggles
  public showOcrConfig = signal<boolean>(false);
  public showFullConfigFile = signal<boolean>(false);

  // Model & Environment configuration from backend
  public modelConfigEnv = computed(() => this.systemService.modelConfigEnv());
  public providerOptions = computed<SupportedProviderOption[]>(
    () => this.modelConfigEnv()?.supported_providers ?? DEFAULT_PROVIDER_OPTIONS
  );
  public proTargets = computed<ProModelTargetState[]>(
    () => this.modelConfigEnv()?.pro_targets ?? []
  );
  public showProModeConfig = signal<boolean>(false);
  public proTargetDrafts = signal<Record<ProModelTargetKey, TargetDraftState>>({
    object_detector: createEmptyTargetDraft(),
    hopper: createEmptyTargetDraft(),
    step_summarizer: createEmptyTargetDraft(),
    chunking: createEmptyTargetDraft()
  });

  // Custom / multi-provider model discovery & selection state
  public customBaseUrlInput = signal<string>('');
  public isCustomBaseUrlEdited = signal<boolean>(false);
  public selectedCustomProvider = signal<string>('ollama');
  public selectedCustomModel = signal<string>('');
  public isCustomSelectionEdited = signal<boolean>(false);
  public customModels = computed(() => this.systemService.customModels());
  public providerModelsCache = computed(() => this.systemService.providerModelsCache());
  public defaultProviderModels = computed<CustomEndpointModel[]>(() =>
    this.getModelsForProvider(this.selectedCustomProvider(), this.selectedCustomModel())
  );
  public customModelsEndpointUsed = signal<string | null>(null);
  public customModelsWarning = signal<string | null>(null);
  public isLoadingCustomModels = signal<boolean>(false);
  public customModelsError = signal<string | null>(null);
  public isSavingCustomModel = signal<boolean>(false);
  public customModelSaveMessage = signal<string | null>(null);
  public customModelSaveError = signal<string | null>(null);
  private hasAutoFetchedCustomModels = false;
  private hasPrefetchedProTargets = false;
  public savedCustomBaseUrl = computed<string>(() => {
    const vars = this.modelConfigEnv()?.env_vars || [];
    const entry = vars.find(v => v.name === 'OPENAI_BASE_URL');
    return entry?.is_set && entry.preview ? entry.preview : '';
  });
  public isCustomModelDirty = computed<boolean>(() => {
    const activeProvider = this.modelConfigEnv()?.default_model?.provider || '';
    const activeModel = this.modelConfigEnv()?.default_model?.model || '';
    const chosenModel = this.selectedCustomModel().trim();
    const chosenProvider = this.selectedCustomProvider().trim();
    const baseUrl = this.customBaseUrlInput().trim();
    if (!chosenModel) return false;
    return (
      chosenModel !== activeModel ||
      chosenProvider !== activeProvider ||
      (!!baseUrl && baseUrl !== this.savedCustomBaseUrl())
    );
  });

  // Screenshot Resolution (agent.image_max_dim) state
  public readonly imageMaxDimMin = 720;
  public readonly imageMaxDimFallbackMax = 2560;
  public nativeDeviceResolution = computed<{ width: number; height: number; maxDim: number } | null>(() => {
    const candidates = [...this.selectedDevices(), ...this.connectedDevices()];
    for (const dev of candidates) {
      const parsed = this.parseDeviceResolution(dev?.screen_resolution);
      if (parsed !== null && parsed.maxDim > this.imageMaxDimMin) {
        return parsed;
      }
    }
    return null;
  });
  public nativeDeviceMaxDim = computed<number | null>(() => this.nativeDeviceResolution()?.maxDim ?? null);
  public imageMaxDimSliderMax = computed<number>(() => {
    return this.nativeDeviceMaxDim() ?? this.imageMaxDimFallbackMax;
  });
  public activeImageMaxDim = computed<number>(() => {
    const val = this.modelConfigEnv()?.image_max_dim;
    return typeof val === 'number' && Number.isFinite(val) && val >= 0 ? Math.trunc(val) : 1280;
  });
  public imageMaxDimSource = computed<string>(
    () => this.modelConfigEnv()?.image_max_dim_source || 'artemis.jsonc'
  );
  public imageMaxDimEnvVar = computed<string | null>(() => {
    const src = this.imageMaxDimSource();
    if (!src.startsWith('env:')) {
      return null;
    }
    const envVar = src.slice(4).trim();
    return envVar || null;
  });
  public isImageMaxDimLockedByEnv = computed<boolean>(() => this.imageMaxDimEnvVar() !== null);
  public selectedImageMaxDim = signal<number>(1280);
  public imageMaxDimSliderValue = computed<number>(() => {
    const selected = this.selectedImageMaxDim();
    const max = this.imageMaxDimSliderMax();
    if (selected === 0) {
      return max;
    }
    return Math.min(Math.max(selected, this.imageMaxDimMin), max);
  });
  public imageMaxDimSliderPercent = computed<number>(() => {
    const range = this.imageMaxDimSliderMax() - this.imageMaxDimMin;
    if (range <= 0) {
      return 100;
    }
    const ratio = (this.imageMaxDimSliderValue() - this.imageMaxDimMin) / range;
    return Math.round(Math.min(Math.max(ratio, 0), 1) * 1000) / 10;
  });
  public isImageMaxDimValid = computed<boolean>(() => {
    const val = this.selectedImageMaxDim();
    return val === 0 || (Number.isInteger(val) && val >= this.imageMaxDimMin);
  });
  public isImageMaxDimEdited = signal<boolean>(false);
  public isSavingImageMaxDim = signal<boolean>(false);
  public imageMaxDimSaveMessage = signal<string | null>(null);
  public imageMaxDimSaveError = signal<string | null>(null);

  // Google Gemini API Key State
  public geminiKeyInput = signal<string>('');
  public showGeminiKey = signal<boolean>(false);
  public isSavingGeminiKey = signal<boolean>(false);
  public isTestingGeminiKey = signal<boolean>(false);
  public geminiSaveMessage = signal<string | null>(null);
  public geminiSaveError = signal<string | null>(null);
  public isGeminiKeyEdited = signal<boolean>(false);

  // Vision OCR API Key State
  public ocrKeyInput = signal<string>('');
  public showOcrKey = signal<boolean>(false);
  public isSavingOcrKey = signal<boolean>(false);
  public isTestingOcrKey = signal<boolean>(false);
  public ocrSaveMessage = signal<string | null>(null);
  public ocrSaveError = signal<string | null>(null);
  public isOcrKeyEdited = signal<boolean>(false);

  // Clipboard copy state tracker for interactive feedback
  public copiedId = signal<string | null>(null);

  // Diagnostic re-check state
  public isRefreshingDiagnostics = signal<boolean>(false);

  // Wireless ADB Interactive connection signals
  public wifiHost = signal<string>('192.168.1.100');
  public wifiPort = signal<string>('5555');
  public isConnectingWifi = signal<boolean>(false);
  public wifiConnectMessage = signal<string | null>(null);
  public wifiConnectError = signal<string | null>(null);
  public adbRestartFeedback = signal<string | null>(null);
  public showConnectionMethods = signal<boolean>(false);

  // ADB server endpoint connection state
  public remoteAdbHost = signal<string>('127.0.0.1');
  public remoteAdbPort = signal<string>('5038');
  public rememberRemoteAdb = signal<boolean>(true);
  public isConnectingRemoteAdb = signal<boolean>(false);
  public isActivatingRemoteAdb = signal<boolean>(false);
  public isSwitchingToLocalAdb = signal<boolean>(false);
  public remoteAdbMessage = signal<string | null>(null);
  public remoteAdbError = signal<string | null>(null);
  public remoteAdbDevices = signal<AdbServerDevice[]>([]);
  public remoteAdbProbeResult = signal<AdbServerConnectionResult | null>(null);
  public adbServerStatus = computed(() => this.systemService.adbServerStatus());
  public isRemoteAdbServer = computed(() => this.systemService.isRemoteAdbServer());
  public remoteAdbHasReadyDevice = computed(() =>
    this.remoteAdbDevices().some(device => device.state === 'device')
  );
  public isProbedRemoteAdbActive = computed(() => {
    const tested = this.remoteAdbProbeResult()?.endpoint;
    const active = this.adbServerStatus()?.endpoint;
    return !!tested && !!active && tested.identity === active.identity;
  });

  public wifiCommand = computed(() => {
    const h = this.wifiHost().trim() || '<phone-ip>';
    const p = this.wifiPort().trim() || '5555';
    return `adb connect ${h}:${p}`;
  });

  // Task execution parameters
  public selectedProfile = signal<'flash' | 'pro'>('flash');
  public taskGoal = signal<string>('');
  public isSubmitting = signal<boolean>(false);
  public errorMessage = signal<string | null>(null);

  // Pro Mode Outputter & Structured Output Configuration
  public expectedOutput = signal<string>('');
  public enableOutputter = signal<boolean>(true);
  public showOutputterDrawer = signal<boolean>(false);

  // Slider indexes map to the API ids in VERIFICATION_LEVELS / EXPLORER_MODES.
  public readonly verificationLevels = VERIFICATION_LEVELS;
  public readonly explorerModes = EXPLORER_MODES;
  public verificationIndex = signal<number>(
    levelIndex(VERIFICATION_LEVELS, DEFAULT_VERIFICATION_LEVEL, DEFAULT_VERIFICATION_LEVEL)
  );
  public explorerIndex = signal<number>(
    levelIndex(EXPLORER_MODES, DEFAULT_EXPLORER_MODE, DEFAULT_EXPLORER_MODE)
  );
  /** Effective defaults from the backend config (`GET /api/run/defaults`). */
  private tuningDefaults = signal<{ verification: VerificationLevelId; explorer: ExplorerModeId }>({
    verification: DEFAULT_VERIFICATION_LEVEL,
    explorer: DEFAULT_EXPLORER_MODE
  });
  /** True once the user moved a slider; backend defaults then stop overriding it. */
  private tuningTouched = signal<boolean>(false);
  /** Which slider's hover card is open (while hovering, dragging, or focused). */
  public activeTuningTip = signal<TuningKind | null>(null);
  /** Pixel cloud drawn over a rail once its slider reaches the last notch. */
  public readonly ditherPixels: readonly DitherPixel[] = buildDitherPixels();

  public verificationLevel = computed<TuningLevel<VerificationLevelId>>(
    () => VERIFICATION_LEVELS[this.verificationIndex()]
  );
  public explorerMode = computed<TuningLevel<ExplorerModeId>>(
    () => EXPLORER_MODES[this.explorerIndex()]
  );
  public isTuningDefault = computed<boolean>(() => {
    const d = this.tuningDefaults();
    return this.verificationLevel().id === d.verification && this.explorerMode().id === d.explorer;
  });
  public tuningSliders = computed<TuningSliderVm[]>(() => {
    const vi = this.verificationIndex();
    const ei = this.explorerIndex();
    return [
      {
        kind: 'verify',
        name: 'Result check',
        ends: ['Off', 'Strict'],
        ladder: VERIFICATION_LEVELS,
        index: vi,
        level: VERIFICATION_LEVELS[vi],
        fraction: notchPercent(vi, VERIFICATION_LEVELS.length) / 100
      },
      {
        kind: 'explore',
        name: 'Screen reading',
        ends: ['Faster', 'Sharper'],
        ladder: EXPLORER_MODES,
        index: ei,
        level: EXPLORER_MODES[ei],
        fraction: notchPercent(ei, EXPLORER_MODES.length) / 100
      }
    ];
  });

  public notchFraction(index: number, count: number): number {
    return notchPercent(index, count) / 100;
  }

  public setTuningIndex(kind: TuningKind, raw: number | string): void {
    const idx = Math.round(Number(raw));
    if (!Number.isFinite(idx)) return;
    const ladder = kind === 'verify' ? VERIFICATION_LEVELS : EXPLORER_MODES;
    const clamped = Math.min(Math.max(idx, 0), ladder.length - 1);
    this.tuningTouched.set(true);
    if (kind === 'verify') {
      this.verificationIndex.set(clamped);
    } else {
      this.explorerIndex.set(clamped);
    }
    // Keyboard nudges and drags should keep the explanation visible.
    this.activeTuningTip.set(kind);
  }

  public showTuningTip(kind: TuningKind): void {
    this.activeTuningTip.set(kind);
  }

  public hideTuningTip(kind: TuningKind): void {
    if (this.activeTuningTip() === kind) {
      this.activeTuningTip.set(null);
    }
  }

  public resetTuning(): void {
    const d = this.tuningDefaults();
    this.verificationIndex.set(levelIndex(VERIFICATION_LEVELS, d.verification, DEFAULT_VERIFICATION_LEVEL));
    this.explorerIndex.set(levelIndex(EXPLORER_MODES, d.explorer, DEFAULT_EXPLORER_MODE));
    this.tuningTouched.set(false);
  }

  /** Pull the effective config defaults so the sliders start where artemis.jsonc is. */
  private loadProTuningDefaults(): void {
    this.agentService.getProTuningDefaults().subscribe({
      next: (res) => {
        const vIdx = levelIndex(VERIFICATION_LEVELS, res?.verification_level, DEFAULT_VERIFICATION_LEVEL);
        const eIdx = levelIndex(EXPLORER_MODES, res?.explorer_mode, DEFAULT_EXPLORER_MODE);
        this.tuningDefaults.set({
          verification: VERIFICATION_LEVELS[vIdx].id,
          explorer: EXPLORER_MODES[eIdx].id
        });
        if (!this.tuningTouched()) {
          this.verificationIndex.set(vIdx);
          this.explorerIndex.set(eIdx);
        }
      },
      // Defaults are a convenience; the built-in ladder defaults already apply.
      error: () => undefined
    });
  }

  public toggleOutputterDrawer(): void {
    this.showOutputterDrawer.update((v) => !v);
  }

  public applyOutputPreset(preset: string): void {
    if (this.expectedOutput() === preset) {
      this.expectedOutput.set('');
    } else {
      this.expectedOutput.set(preset);
      this.showOutputterDrawer.set(true);
    }
  }

  // Smart intent detection for model recommendation
  public isIntentSuggestingPro = computed<boolean>(() => {
    const text = this.taskGoal().toLowerCase();
    if (!text.trim()) return false;
    const keywords = [
      'monitor', 'polling', 'poll', 'wait until', 'loop', 'keep watching',
      'crash', 'logcat', 'troubleshoot', 'diagnose', 'debug', 'investigate',
      'compare', 'extract', 'summarize', 'report',
      '监控', '轮询', '等待', '一直', '直到', '崩溃', '闪退', '排查', '分析日志', '对比', '总结'
    ];
    return keywords.some(k => text.includes(k));
  });

  public showIntentSuggestion = computed<boolean>(() => {
    return this.isIntentSuggestingPro() && this.selectedProfile() === 'flash';
  });

  // Computed helper states delegating to SystemService
  public isReady = computed(() => this.systemService.isReady());
  public hasReadinessReport = computed(() => this.systemService.hasReadinessReport());
  public isLoading = computed(() => this.systemService.isLoading());
  public isRestartingAdb = computed(() => this.systemService.isRestartingAdb());
  public launchingAvd = computed(() => this.systemService.launchingAvd());
  public emulatorLaunchState = computed(() => this.systemService.emulatorLaunchState());
  public isEmulatorLaunching = computed(() => this.systemService.isEmulatorLaunching());
  public showLaunchLogs = signal<boolean>(false);
  
  // Probes
  public pythonProbe = computed(() => this.systemService.pythonProbe());
  public configProbe = computed(() => this.systemService.configProbe());
  public adbProbe = computed(() => this.systemService.adbProbe());
  public llmProbe = computed(() => this.systemService.llmProbe());
  public geminiProbe = computed(() => this.systemService.geminiProbe());
  public ocrProbe = computed(() => this.systemService.ocrProbe());
  public toolchainProbe = computed(() => this.systemService.toolchainProbe());

  // Step-level readiness
  public isEnvironmentReady = computed(() => this.systemService.isEnvironmentReady());
  public isCredentialsReady = computed(() => this.systemService.isCredentialsReady());
  public isDeviceReady = computed(() => this.systemService.isDeviceReady());

  // Device information & 1-to-N sequential target selection
  public activeDevice = computed(() => this.systemService.activeDevice());
  public connectedDevices = computed(() => this.systemService.connectedDevices());
  public selectedDeviceSerials = computed(() => this.systemService.selectedDeviceSerials());
  public selectedDevices = computed(() => this.systemService.selectedDevices());
  public selectedDeviceCount = computed(() => this.selectedDevices().length);
  public selectedDeviceSerial = computed(() => this.systemService.selectedDeviceSerial());
  public isAllDevicesSelected = computed(() => {
    const connectedCount = this.connectedDevices().length;
    return connectedCount > 1 && this.selectedDeviceCount() === connectedCount;
  });
  public runTaskButtonLabel = computed(() => {
    const count = this.selectedDeviceCount();
    return count > 1 ? `Run Task (${count} Devices)` : 'Run Task';
  });
  public hasConnectedDevices = computed(() => this.connectedDevices().length > 0);
  public installedAvds = computed(() => this.systemService.installedAvds());
  public emulatorPath = computed(() => this.systemService.emulatorPath());
  public isEmulatorInPath = computed(() => this.systemService.isEmulatorInPath());
  public totalStepCount = computed(() => this.systemService.totalStepCount());
  public passedStepCount = computed(() => this.systemService.passedStepCount());
  public blockerCount = computed(() => this.systemService.blockerCount());
  public passedBlockerCount = computed(() => this.systemService.passedBlockerCount());

  // Configured LLM providers from probe metadata
  public configuredLlmProviders = computed<any[]>(() => {
    const meta = this.llmProbe()?.metadata;
    if (meta && Array.isArray(meta['providers'])) {
      return meta['providers'];
    }
    return [];
  });

  // Multi-OS detection & active OS selection
  public selectedOs = signal<'linux' | 'darwin' | 'windows' | null>(null);
  public effectiveOs = computed<'linux' | 'darwin' | 'windows'>(() => {
    return this.selectedOs() || this.systemService.osType();
  });

  public oneClickSetupCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') {
      return 'powershell -ExecutionPolicy Bypass -File scripts/install_deps.ps1';
    }
    return 'bash scripts/install_deps.sh';
  });

  public adbInstallCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') {
      return 'winget install Google.PlatformTools';
    }
    if (os === 'darwin') {
      return 'brew install android-platform-tools';
    }
    return 'sudo apt-get install -y adb';
  });

  public toolchainInstallCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') {
      return 'winget install Gyan.FFmpeg Genymobile.scrcpy';
    }
    if (os === 'darwin') {
      return 'brew install ffmpeg scrcpy';
    }
    return 'sudo apt-get install -y ffmpeg scrcpy';
  });

  public emuHypervisorTitle = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') return 'Enable Windows Hypervisor Platform (WHPX)';
    if (os === 'darwin') return 'Verify macOS Hypervisor / Install Tools';
    return 'Enable KVM Hardware Acceleration (Linux)';
  });

  public emuHypervisorDesc = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') return 'Enable Windows Hypervisor Platform in PowerShell (Run as Administrator):';
    if (os === 'darwin') return 'macOS uses native Hypervisor.framework. Install SDK tools via Homebrew (or Studio):';
    return 'Ensure virtualization permissions are granted to your user account:';
  });

  public emuHypervisorCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'windows') return 'Enable-WindowsOptionalFeature -Online -FeatureName HypervisorPlatform';
    if (os === 'darwin') return 'brew install --cask android-commandlinetools';
    return 'sudo apt-get install -y qemu-kvm libvirt-daemon-system && sudo adduser $USER kvm';
  });

  public emuSdkInstallCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'darwin') {
      return 'sdkmanager --install "system-images;android-34;google_apis;arm64-v8a" "emulator" "platform-tools"';
    }
    return 'sdkmanager --install "system-images;android-34;google_apis;x86_64" "emulator" "platform-tools"';
  });

  public emuCreateAvdCmd = computed(() => {
    const os = this.effectiveOs();
    if (os === 'darwin') {
      return 'avdmanager create avd -n Pixel_8_API_34 -k "system-images;android-34;google_apis;arm64-v8a" --device "pixel_8"';
    }
    return 'avdmanager create avd -n Pixel_8_API_34 -k "system-images;android-34;google_apis;x86_64" --device "pixel_8"';
  });

  // Flag indicating whether Google Cloud Vision OCR is configured
  public isOcrConfigured = computed<boolean>(() => {
    const meta = this.ocrProbe()?.metadata;
    return meta?.['configured'] === true;
  });

  public currentApiKey = computed<string>(() => this.systemService.currentApiKey());
  public apiKeysMap = computed<Record<string, string>>(() => this.systemService.apiKeysMap());

  public savedGeminiKey = computed<string>(() => {
    const keys = this.apiKeysMap();
    return keys['google'] || this.currentApiKey() || '';
  });

  public isGeminiModified = computed<boolean>(() => {
    return this.geminiKeyInput().trim() !== this.savedGeminiKey().trim();
  });

  public savedOcrKey = computed<string>(() => {
    const keys = this.apiKeysMap();
    return keys['ocr'] || '';
  });

  public isOcrModified = computed<boolean>(() => {
    return this.ocrKeyInput().trim() !== this.savedOcrKey().trim();
  });

  public geminiEnvItem = computed(
    () => (this.modelConfigEnv()?.env_vars || []).find(v => v.name === 'GEMINI_API_KEY') ?? null
  );

  public ocrEnvItem = computed(
    () =>
      (this.modelConfigEnv()?.env_vars || []).find(
        v => v.name === 'VISION_API_KEY' || v.name === 'OCR_API_KEY'
      ) ?? null
  );

  public isGeminiConfigured = computed<boolean>(() => {
    return !!this.savedGeminiKey().trim() || !!this.geminiEnvItem()?.is_set;
  });

  public isOcrKeyConfigured = computed<boolean>(() => {
    return this.isOcrConfigured() || !!this.savedOcrKey().trim() || !!this.ocrEnvItem()?.is_set;
  });

  public otherEnvVars = computed(() =>
    (this.modelConfigEnv()?.env_vars || []).filter(
      v => v.name !== 'GEMINI_API_KEY' && v.name !== 'VISION_API_KEY' && v.name !== 'OCR_API_KEY'
    )
  );

  // Rich Smart Suggestions Library (Device-Aware, Flash vs Pro Tailored)
  public readonly allSuggestions = this.taskRecService.allTasks;

  // Suggestion category filter & shuffle state
  public selectedCategory = signal<SuggestionCategory>('all');
  public shuffleOffset = signal<number>(0);

  // Set of installed package strings from active device
  public installedPackages = computed<Set<string>>(() => {
    const pkgs = this.activeDevice()?.installed_packages;
    if (pkgs && Array.isArray(pkgs)) {
      return new Set(pkgs);
    }
    return new Set();
  });

  public filteredSuggestions = computed<SmartSuggestion[]>(() => {
    return this.taskRecService.filterAndRankTasks(
      this.installedPackages(),
      this.selectedCategory(),
      this.shuffleOffset()
    );
  });




  private focusListener = () => {
    // Silently re-check environment when user returns to the browser tab
    this.systemService.fetchReadiness().subscribe();
  };

  constructor() {
    effect(() => {
      const keys = this.systemService.apiKeysMap();
      const current = this.systemService.currentApiKey();
      const googleKey = keys['google'] || current || '';
      const ocrKey = keys['ocr'] || '';
      if (!untracked(() => this.isGeminiKeyEdited())) {
        this.geminiKeyInput.set(googleKey);
      }
      if (!untracked(() => this.isOcrKeyEdited())) {
        this.ocrKeyInput.set(ocrKey);
      }
    });

    effect(() => {
      const cfg = this.modelConfigEnv();
      const baseUrlFromEnv = this.savedCustomBaseUrl();
      if (!untracked(() => this.isCustomBaseUrlEdited()) && baseUrlFromEnv) {
        this.customBaseUrlInput.set(baseUrlFromEnv);
      }
      if (!untracked(() => this.isCustomSelectionEdited()) && cfg?.default_model) {
        if (cfg.default_model.model) {
          this.selectedCustomModel.set(cfg.default_model.model);
        }
        if (cfg.default_model.provider) {
          this.selectedCustomProvider.set(cfg.default_model.provider);
        }
      }
      if (cfg?.pro_targets?.length) {
        this.proTargetDrafts.update(current => {
          const next = { ...current };
          for (const target of cfg.pro_targets || []) {
            const existing = next[target.key] || createEmptyTargetDraft();
            if (!existing.edited) {
              next[target.key] = {
                ...existing,
                provider: target.effective_provider || cfg.default_model?.provider || 'google',
                model: target.effective_model || cfg.default_model?.model || ''
              };
            }
          }
          return next;
        });
      }
      if (!untracked(() => this.isImageMaxDimEdited()) && typeof cfg?.image_max_dim === 'number') {
        this.selectedImageMaxDim.set(Math.trunc(cfg.image_max_dim));
      }
      if (cfg) {
        untracked(() => {
          const provider = (
            cfg.default_model?.provider ||
            this.selectedCustomProvider() ||
            'google'
          )
            .trim()
            .toLowerCase();
          let startedDefaultFetch = false;
          if (!this.hasAutoFetchedCustomModels) {
            if (!this.isLocalCompatProvider(provider) || baseUrlFromEnv) {
              this.hasAutoFetchedCustomModels = true;
              startedDefaultFetch = true;
              this.fetchCustomModels(true);
            }
          }
          if (cfg.pro_targets?.length && !this.hasPrefetchedProTargets) {
            this.hasPrefetchedProTargets = true;
            this.prefetchProTargetProviders(
              cfg.pro_targets,
              baseUrlFromEnv,
              startedDefaultFetch ? provider : undefined
            );
          }
        });
      }
    });

    // Automatically return to System Setup & Prerequisites when no devices are connected.
    effect(() => {
      if (
        this.hasReadinessReport() &&
        this.connectedDevices().length === 0 &&
        this.activeTab() === 'launcher'
      ) {
        this.activeTab.set('diagnostics');
      }
    });
  }

  ngOnInit(): void {

    this.loadProTuningDefaults();
    // Initial fetch of system readiness & model configuration
    this.systemService.fetchReadiness().subscribe();
    this.systemService.fetchModelConfigEnv().subscribe();
    this.systemService.fetchAdbServerStatus().subscribe({
      next: status => {
        if (status.endpoint.mode === 'remote') {
          this.remoteAdbHost.set(status.endpoint.host);
          this.remoteAdbPort.set(String(status.endpoint.port));
          this.activeAdbGuideTab.set('remote');
        }
      },
      error: () => {}
    });

    window.addEventListener('focus', this.focusListener);
  }

  ngOnDestroy(): void {
    window.removeEventListener('focus', this.focusListener);
  }

  public setTab(tab: 'diagnostics' | 'launcher'): void {
    if (tab === 'launcher' && this.connectedDevices().length === 0) {
      this.activeTab.set('diagnostics');
      return;
    }
    this.activeTab.set(tab);
    if (tab === 'diagnostics') {
      this.systemService.fetchReadiness().subscribe();
      this.systemService.fetchModelConfigEnv().subscribe();
    }
  }

  public setSelectedOs(os: 'linux' | 'darwin' | 'windows'): void {
    this.selectedOs.set(os);
  }

  public setAdbGuideTab(tab: AdbGuideTab): void {
    this.activeAdbGuideTab.set(tab);
    this.remoteAdbError.set(null);
    this.remoteAdbMessage.set(null);
  }

  public setEmulatorSetupMode(mode: 'studio' | 'cli'): void {
    this.emulatorSetupMode.set(mode);
  }

  public isLocalCompatProvider(provider: string | null | undefined): boolean {
    const clean = (provider || '').trim().toLowerCase();
    return clean === 'ollama' || clean === 'vllm' || clean === 'custom';
  }

  public getModelsForProvider(provider: string, selectedModel?: string | null): CustomEndpointModel[] {
    const cleanProvider = (provider || '').trim().toLowerCase();
    const cached = this.providerModelsCache()[cleanProvider]?.models || [];
    if (cached.length === 0) {
      return [];
    }
    const trimmedSelected = (selectedModel || '').trim();
    if (trimmedSelected && !cached.some(m => m.id === trimmedSelected)) {
      return [
        { id: trimmedSelected, name: trimmedSelected, provider: cleanProvider },
        ...cached
      ];
    }
    return cached;
  }

  private prefetchProTargetProviders(
    targets: ProModelTargetState[],
    baseUrl: string,
    skipProvider?: string
  ): void {
    const providers = new Set<string>();
    const cleanedSkip = (skipProvider || '').trim().toLowerCase();
    for (const target of targets) {
      const p = (target.effective_provider || '').trim().toLowerCase();
      if (p && p !== cleanedSkip) {
        providers.add(p);
      }
    }
    const cache = this.providerModelsCache();
    for (const prov of providers) {
      if (cache[prov]) {
        continue;
      }
      if (this.isLocalCompatProvider(prov) && !baseUrl) {
        continue;
      }
      this.systemService.fetchCustomModels(
        this.isLocalCompatProvider(prov) ? baseUrl : undefined,
        prov
      ).subscribe({ error: () => {} });
    }
  }

  public onCustomBaseUrlChange(val: string): void {
    this.customBaseUrlInput.set(val);
    this.isCustomBaseUrlEdited.set(true);
    this.customModelsError.set(null);
    this.customModelSaveError.set(null);
    this.customModelSaveMessage.set(null);
  }

  public onCustomProviderChange(val: string): void {
    const clean = val.trim().toLowerCase();
    this.selectedCustomProvider.set(clean);
    this.isCustomSelectionEdited.set(true);
    this.customModelsError.set(null);
    this.customModelsWarning.set(null);
    this.customModelSaveError.set(null);
    this.customModelSaveMessage.set(null);

    const cached = this.providerModelsCache()[clean]?.models;
    if (cached && cached.length > 0) {
      if (!cached.some(m => m.id === this.selectedCustomModel().trim())) {
        this.selectedCustomModel.set(cached[0].id);
      }
      return;
    }
    this.fetchCustomModels(true);
  }

  public onCustomModelSelectChange(val: string): void {
    this.selectedCustomModel.set(val);
    this.isCustomSelectionEdited.set(true);
    this.customModelSaveError.set(null);
    this.customModelSaveMessage.set(null);
  }

  public fetchCustomModels(silentIfEmptyUrl: boolean = false): void {
    const provider = (this.selectedCustomProvider() || 'ollama').trim().toLowerCase();
    const isLocal = this.isLocalCompatProvider(provider);
    const url = this.customBaseUrlInput().trim() || this.savedCustomBaseUrl();
    if (isLocal && !url) {
      if (!silentIfEmptyUrl) {
        this.customModelsError.set(
          'Enter your Ollama / OpenAI-compatible URL (e.g. http://localhost:11434/v1).'
        );
      }
      return;
    }

    this.isLoadingCustomModels.set(true);
    this.customModelsError.set(null);
    this.customModelsWarning.set(null);
    this.systemService.fetchCustomModels(isLocal ? url : undefined, provider).subscribe({
      next: (res) => {
        this.isLoadingCustomModels.set(false);
        this.customModelsEndpointUsed.set(res.endpoint_used || null);
        this.customModelsWarning.set(res.fallback_used && res.warning ? res.warning : null);
        const models = res.models || [];
        if (models.length === 0) {
          this.customModelsError.set(
            res.warning || `No models found for provider '${provider}'.`
          );
          return;
        }
        const currentModel = this.selectedCustomModel().trim();
        const hasMatch = models.some(m => m.id === currentModel);
        if (!currentModel || (this.isCustomSelectionEdited() && !hasMatch)) {
          this.selectedCustomModel.set(models[0].id);
        }
      },
      error: (err) => {
        this.isLoadingCustomModels.set(false);
        this.customModelsEndpointUsed.set(null);
        this.customModelsError.set(
          err?.error?.detail || err?.message || `Failed to fetch models for provider '${provider}'.`
        );
      }
    });
  }

  public saveSelectedCustomModel(): void {
    const model = this.selectedCustomModel().trim();
    const provider = (this.selectedCustomProvider() || 'ollama').trim().toLowerCase();
    const isLocal = this.isLocalCompatProvider(provider);
    const baseUrl = this.customBaseUrlInput().trim();
    if (!model) {
      this.customModelSaveError.set('Select a model before applying.');
      return;
    }

    this.isSavingCustomModel.set(true);
    this.customModelSaveError.set(null);
    this.customModelSaveMessage.set(null);

    const shouldPersistBaseUrl = isLocal && !!baseUrl && baseUrl !== this.savedCustomBaseUrl();
    this.systemService.updateDefaultModel({
      provider,
      model,
      update_fallback: true,
      base_url: shouldPersistBaseUrl ? baseUrl : undefined,
      persist_base_url: shouldPersistBaseUrl
    }).subscribe({
      next: (res) => {
        this.isSavingCustomModel.set(false);
        this.isCustomBaseUrlEdited.set(false);
        this.isCustomSelectionEdited.set(false);
        this.customModelSaveMessage.set(res?.message || `Default model set to ${provider}/${model}.`);
        setTimeout(() => this.customModelSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isSavingCustomModel.set(false);
        this.customModelSaveError.set(
          err?.error?.detail || err?.message || 'Failed to update default model.'
        );
      }
    });
  }

  public toggleProModeConfig(): void {
    this.showProModeConfig.update(v => !v);
  }

  private patchTargetDraft(targetKey: ProModelTargetKey, patch: Partial<TargetDraftState>): void {
    this.proTargetDrafts.update(current => ({
      ...current,
      [targetKey]: {
        ...(current[targetKey] || createEmptyTargetDraft()),
        ...patch
      }
    }));
  }

  public onTargetProviderChange(targetKey: ProModelTargetKey, provider: string): void {
    const clean = provider.trim().toLowerCase();
    this.patchTargetDraft(targetKey, {
      provider: clean,
      edited: true,
      saveMessage: null,
      saveError: null,
      fetchWarning: null
    });

    const cached = this.providerModelsCache()[clean]?.models;
    const currentModel = (this.proTargetDrafts()[targetKey]?.model || '').trim();
    if (cached && cached.length > 0) {
      if (!cached.some(m => m.id === currentModel)) {
        this.patchTargetDraft(targetKey, { model: cached[0].id });
      }
      return;
    }
    this.fetchModelsForTarget(targetKey, true);
  }

  public onTargetModelChange(targetKey: ProModelTargetKey, model: string): void {
    this.patchTargetDraft(targetKey, {
      model,
      edited: true,
      saveMessage: null,
      saveError: null
    });
  }

  public fetchModelsForTarget(
    targetKey: ProModelTargetKey,
    silentIfEmptyUrl: boolean = false
  ): void {
    const draft = this.proTargetDrafts()[targetKey] || createEmptyTargetDraft();
    const provider = (draft.provider || 'google').trim().toLowerCase();
    const isLocal = this.isLocalCompatProvider(provider);
    const url = this.customBaseUrlInput().trim() || this.savedCustomBaseUrl();
    if (isLocal && !url) {
      if (!silentIfEmptyUrl) {
        this.patchTargetDraft(targetKey, {
          saveError: 'Configure OPENAI_BASE_URL above before fetching local endpoint models.'
        });
      }
      return;
    }

    this.patchTargetDraft(targetKey, {
      isFetching: true,
      saveError: null,
      fetchWarning: null
    });
    this.systemService.fetchCustomModels(isLocal ? url : undefined, provider).subscribe({
      next: (res) => {
        const models = res.models || [];
        const currentModel = (this.proTargetDrafts()[targetKey]?.model || '').trim();
        const hasMatch = models.some(m => m.id === currentModel);
        const nextModel =
          models.length > 0 && (!currentModel || (this.proTargetDrafts()[targetKey]?.edited && !hasMatch))
            ? models[0].id
            : currentModel;
        this.patchTargetDraft(targetKey, {
          isFetching: false,
          model: nextModel,
          fetchWarning: res.fallback_used && res.warning ? res.warning : null,
          saveError: models.length === 0 ? (res.warning || `No models found for '${provider}'.`) : null
        });
      },
      error: (err) => {
        this.patchTargetDraft(targetKey, {
          isFetching: false,
          saveError: err?.error?.detail || err?.message || `Failed to fetch models for '${provider}'.`
        });
      }
    });
  }

  public applyTargetModel(targetKey: ProModelTargetKey): void {
    const draft = this.proTargetDrafts()[targetKey] || createEmptyTargetDraft();
    const provider = (draft.provider || 'google').trim().toLowerCase();
    const model = (draft.model || '').trim();
    if (!model) {
      this.patchTargetDraft(targetKey, { saveError: 'Select or enter a model before applying.' });
      return;
    }

    const isLocal = this.isLocalCompatProvider(provider);
    const baseUrl = this.customBaseUrlInput().trim();
    const shouldPersistBaseUrl = isLocal && !!baseUrl && baseUrl !== this.savedCustomBaseUrl();

    this.patchTargetDraft(targetKey, {
      isSaving: true,
      saveError: null,
      saveMessage: null
    });
    this.systemService.updateTargetModel({
      target: targetKey,
      provider,
      model,
      base_url: shouldPersistBaseUrl ? baseUrl : undefined,
      persist_base_url: shouldPersistBaseUrl
    }).subscribe({
      next: (res) => {
        this.patchTargetDraft(targetKey, {
          isSaving: false,
          edited: false,
          saveMessage: res?.message || `Updated to ${provider}/${model}.`
        });
        setTimeout(() => this.patchTargetDraft(targetKey, { saveMessage: null }), 5000);
      },
      error: (err) => {
        this.patchTargetDraft(targetKey, {
          isSaving: false,
          saveError: err?.error?.detail || err?.message || 'Failed to update target model.'
        });
      }
    });
  }

  public resetTargetModel(targetKey: ProModelTargetKey): void {
    this.patchTargetDraft(targetKey, {
      isResetting: true,
      saveError: null,
      saveMessage: null
    });
    this.systemService.resetTargetModel(targetKey).subscribe({
      next: (res) => {
        this.patchTargetDraft(targetKey, {
          isResetting: false,
          edited: false,
          saveMessage: res?.message || 'Reset target to inherit default model.'
        });
        setTimeout(() => this.patchTargetDraft(targetKey, { saveMessage: null }), 5000);
      },
      error: (err) => {
        this.patchTargetDraft(targetKey, {
          isResetting: false,
          saveError: err?.error?.detail || err?.message || 'Failed to reset target override.'
        });
      }
    });
  }

  private parseDeviceResolution(
    resolution: string | null | undefined
  ): { width: number; height: number; maxDim: number } | null {
    const raw = (resolution || '').trim();
    const match = raw.match(/(\d+)\s*[xX×]\s*(\d+)/);
    if (!match) {
      return null;
    }
    const width = Number.parseInt(match[1], 10);
    const height = Number.parseInt(match[2], 10);
    const maxDim = Math.max(width, height);
    if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
      return null;
    }
    return { width, height, maxDim };
  }

  public formatScaledResolution(maxDim: number): string | null {
    const native = this.nativeDeviceResolution();
    if (!native) {
      return null;
    }
    if (maxDim === 0 || maxDim >= native.maxDim) {
      return `${native.width}×${native.height}`;
    }
    const scale = maxDim / native.maxDim;
    const scaledW = Math.max(1, Math.round(native.width * scale));
    const scaledH = Math.max(1, Math.round(native.height * scale));
    return `${scaledW}×${scaledH}`;
  }

  public formatImageMaxDimBadge(val: number): string {
    const dims = this.formatScaledResolution(val);
    if (val === 0) {
      return dims ? `Original (${dims})` : 'Original';
    }
    return dims ? `${dims}` : `${val} px`;
  }

  public formatImageMaxDimSliderReadout(val: number): string {
    const dims = this.formatScaledResolution(val);
    if (val === 0) {
      return dims ? `Original (${dims})` : 'Original';
    }
    return dims ? `${dims}` : `${val} px`;
  }

  public formatImageMaxDimMinBound(): string {
    return this.formatScaledResolution(this.imageMaxDimMin) ?? `${this.imageMaxDimMin} px`;
  }

  public onImageMaxDimSliderInput(event: Event): void {
    if (this.isImageMaxDimLockedByEnv()) {
      return;
    }
    const target = event.target as HTMLInputElement | null;
    if (!target) {
      return;
    }
    const raw = Number.parseInt(target.value, 10);
    if (!Number.isFinite(raw)) {
      return;
    }
    const max = this.imageMaxDimSliderMax();
    const clamped = Math.min(Math.max(raw, this.imageMaxDimMin), max);
    this.selectedImageMaxDim.set(clamped >= max ? 0 : clamped);
    this.isImageMaxDimEdited.set(true);
    this.imageMaxDimSaveError.set(null);
    this.imageMaxDimSaveMessage.set(null);
  }

  public saveImageMaxDim(event?: MouseEvent): void {
    if (event && event.detail > 0 && event.currentTarget instanceof HTMLButtonElement) {
      event.currentTarget.blur();
    }
    if (this.isImageMaxDimLockedByEnv()) {
      return;
    }
    const selected = this.selectedImageMaxDim();
    if (!this.isImageMaxDimValid()) {
      this.imageMaxDimSaveError.set(
        `Select a resolution between ${this.imageMaxDimMin} px and Original.`
      );
      return;
    }

    this.isSavingImageMaxDim.set(true);
    this.imageMaxDimSaveError.set(null);
    this.imageMaxDimSaveMessage.set(null);

    this.systemService.updateImageResolution(selected).subscribe({
      next: (res) => {
        this.isSavingImageMaxDim.set(false);
        this.isImageMaxDimEdited.set(false);
        this.selectedImageMaxDim.set(Math.trunc(res.image_max_dim));
        this.imageMaxDimSaveMessage.set(
          res?.message || `Screenshot resolution updated to ${this.formatImageMaxDimBadge(res.image_max_dim)}.`
        );
        setTimeout(() => this.imageMaxDimSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isSavingImageMaxDim.set(false);
        this.imageMaxDimSaveError.set(
          err?.error?.detail || err?.message || 'Failed to update screenshot resolution.'
        );
      }
    });
  }

  public formatCustomModelOption(model: CustomEndpointModel): string {
    const meta: string[] = [];
    if (model.parameter_size) meta.push(model.parameter_size);
    if (model.quantization_level) meta.push(model.quantization_level);
    if (typeof model.size_bytes === 'number' && model.size_bytes > 0) {
      const gb = model.size_bytes / (1024 ** 3);
      meta.push(`${gb.toFixed(1)} GB`);
    }
    return meta.length > 0 ? `${model.id} (${meta.join(' · ')})` : model.id;
  }

  public toggleFullConfigFile(): void {
    this.showFullConfigFile.update(v => !v);
  }

  public toggleGeminiKeyVisibility(): void {
    this.showGeminiKey.update(v => !v);
  }

  public toggleOcrKeyVisibility(): void {
    this.showOcrKey.update(v => !v);
  }

  public toggleOcrConfig(): void {
    this.showOcrConfig.update(v => !v);
  }

  public onGeminiKeyChange(val: string): void {
    this.geminiKeyInput.set(val);
    this.isGeminiKeyEdited.set(true);
    this.geminiSaveError.set(null);
    this.geminiSaveMessage.set(null);
  }

  public onOcrKeyChange(val: string): void {
    this.ocrKeyInput.set(val);
    this.isOcrKeyEdited.set(true);
    this.ocrSaveError.set(null);
    this.ocrSaveMessage.set(null);
  }

  private isGoogleProviderSelected(): boolean {
    const defaultProvider = (this.selectedCustomProvider() || '').trim().toLowerCase();
    if (defaultProvider === 'google' || defaultProvider === 'gemini') {
      return true;
    }
    const drafts = this.proTargetDrafts();
    return Object.values(drafts).some((draft) => {
      const p = (draft?.provider || '').trim().toLowerCase();
      return p === 'google' || p === 'gemini';
    });
  }

  private refreshGoogleModelsIfSelected(): void {
    if (!this.isGoogleProviderSelected()) {
      return;
    }
    this.systemService.fetchCustomModels(undefined, 'google').subscribe({
      next: (res) => {
        const defaultProvider = (this.selectedCustomProvider() || '').trim().toLowerCase();
        if (defaultProvider === 'google' || defaultProvider === 'gemini') {
          const models = res.models || [];
          const currentModel = this.selectedCustomModel().trim();
          if (models.length > 0 && (!currentModel || !models.some(m => m.id === currentModel))) {
            this.selectedCustomModel.set(models[0].id);
          }
        }
      },
      error: () => {}
    });
  }

  public saveGeminiKey(): void {
    const key = this.geminiKeyInput().trim();
    if (!key) return;
    this.isSavingGeminiKey.set(true);
    this.geminiSaveError.set(null);
    this.geminiSaveMessage.set(null);

    this.systemService.updateApiKey('google', key, true).subscribe({
      next: (res) => {
        this.isSavingGeminiKey.set(false);
        this.isGeminiKeyEdited.set(false);
        this.geminiSaveMessage.set(res?.message || '✓ Gemini API key verified & saved successfully.');
        this.refreshGoogleModelsIfSelected();
        setTimeout(() => this.geminiSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isSavingGeminiKey.set(false);
        this.geminiSaveError.set(err?.error?.detail || err?.message || 'Failed to update Gemini API key.');
      }
    });
  }

  public clearGeminiKey(): void {
    const hadConfiguredKey = this.isGeminiConfigured();
    this.geminiKeyInput.set('');
    this.isGeminiKeyEdited.set(false);
    this.geminiSaveError.set(null);
    this.geminiSaveMessage.set(null);

    if (hadConfiguredKey) {
      this.isSavingGeminiKey.set(true);
      this.systemService.updateApiKey('google', '', true).subscribe({
        next: (res) => {
          this.isSavingGeminiKey.set(false);
          this.geminiSaveMessage.set(res?.message || '✓ Gemini API key cleared.');
          this.refreshGoogleModelsIfSelected();
          setTimeout(() => this.geminiSaveMessage.set(null), 5000);
        },
        error: (err) => {
          this.isSavingGeminiKey.set(false);
          this.geminiSaveError.set(err?.error?.detail || err?.message || 'Failed to clear Gemini API key.');
        }
      });
    } else {
      this.geminiSaveMessage.set('✓ Gemini API key cleared.');
      setTimeout(() => this.geminiSaveMessage.set(null), 3000);
    }
  }

  public saveOcrKey(): void {
    const key = this.ocrKeyInput().trim();
    if (!key) return;
    this.isSavingOcrKey.set(true);
    this.ocrSaveError.set(null);
    this.ocrSaveMessage.set(null);

    this.systemService.updateApiKey('ocr', key, true).subscribe({
      next: (res) => {
        this.isSavingOcrKey.set(false);
        this.isOcrKeyEdited.set(false);
        this.ocrSaveMessage.set(res?.message || '✓ Vision OCR API key verified & saved.');
        setTimeout(() => this.ocrSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isSavingOcrKey.set(false);
        this.ocrSaveError.set(err?.error?.detail || err?.message || 'Failed to update Vision OCR key.');
      }
    });
  }

  public clearOcrKey(): void {
    const hadConfiguredKey = this.isOcrKeyConfigured();
    this.ocrKeyInput.set('');
    this.isOcrKeyEdited.set(false);
    this.ocrSaveError.set(null);
    this.ocrSaveMessage.set(null);

    if (hadConfiguredKey) {
      this.isSavingOcrKey.set(true);
      this.systemService.updateApiKey('ocr', '', true).subscribe({
        next: (res) => {
          this.isSavingOcrKey.set(false);
          this.ocrSaveMessage.set(res?.message || '✓ Vision OCR API key cleared.');
          setTimeout(() => this.ocrSaveMessage.set(null), 5000);
        },
        error: (err) => {
          this.isSavingOcrKey.set(false);
          this.ocrSaveError.set(err?.error?.detail || err?.message || 'Failed to clear Vision OCR key.');
        }
      });
    } else {
      this.ocrSaveMessage.set('✓ Vision OCR API key cleared.');
      setTimeout(() => this.ocrSaveMessage.set(null), 3000);
    }
  }

  public testGeminiKey(): void {
    const key = this.geminiKeyInput().trim();
    if (!key) return;
    this.isTestingGeminiKey.set(true);
    this.geminiSaveError.set(null);
    this.geminiSaveMessage.set(null);

    this.systemService.testApiKey('google', key).subscribe({
      next: (res) => {
        this.isTestingGeminiKey.set(false);
        if (res?.valid) {
          this.geminiSaveMessage.set(res?.message || '✓ Gemini API key is valid!');
        } else {
          this.geminiSaveError.set(res?.message || 'Gemini API key verification failed.');
        }
        setTimeout(() => this.geminiSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isTestingGeminiKey.set(false);
        this.geminiSaveError.set(err?.error?.detail || err?.message || 'Gemini API key test failed.');
      }
    });
  }

  public testOcrKey(): void {
    const key = this.ocrKeyInput().trim();
    if (!key) return;
    this.isTestingOcrKey.set(true);
    this.ocrSaveError.set(null);
    this.ocrSaveMessage.set(null);

    this.systemService.testApiKey('ocr', key).subscribe({
      next: (res) => {
        this.isTestingOcrKey.set(false);
        if (res?.valid) {
          this.ocrSaveMessage.set(res?.message || '✓ Vision OCR API key is valid!');
        } else {
          this.ocrSaveError.set(res?.message || 'Vision OCR API key verification failed.');
        }
        setTimeout(() => this.ocrSaveMessage.set(null), 5000);
      },
      error: (err) => {
        this.isTestingOcrKey.set(false);
        this.ocrSaveError.set(err?.error?.detail || err?.message || 'Vision OCR API key test failed.');
      }
    });
  }

  public getProviderDisplayName(tab: string): string {
    switch (tab) {
      case 'gemini': return 'Gemini';
      case 'ocr': return 'Vision OCR';
      default: return tab;
    }
  }

  public getProviderEnvVar(tab: string): string {
    switch (tab) {
      case 'gemini': return 'GEMINI_API_KEY';
      case 'ocr': return 'GOOGLE_VISION_API_KEY';
      default: return 'API_KEY';
    }
  }

  public getProviderHint(tab: string): string {
    switch (tab) {
      case 'gemini':
        return 'For a quick start, Google Gemini provides a free API key. Artemis also supports other models (OpenAI, Claude, OpenRouter, etc.)—you can configure your own API keys directly in .env or your environment.';
      case 'ocr':
        return 'Google Cloud Vision API key for on-screen OCR text detection and UI grounding.';
      default:
        return 'Configure your API key or use environment definitions.';
    }
  }

  public getApiKeyPlaceholder(tab: string): string {
    switch (tab) {
      case 'gemini': return 'Enter Gemini API Key (e.g. AIzaSy...)';
      case 'ocr': return 'Enter Vision OCR API Key (e.g. AIzaSy...)';
      default: return 'Enter API Key...';
    }
  }

  public isTabProviderActive(tab: string): boolean {
    if (tab === 'ocr') {
      return this.isOcrConfigured();
    }
    const targetProvider = tab === 'gemini' ? 'google' : tab;
    const providers = this.configuredLlmProviders();
    return providers.some(p => p.provider === targetProvider);
  }

  public refreshReadiness(): void {
    this.isRefreshingDiagnostics.set(true);
    this.systemService.fetchReadiness(false, true).subscribe({
      next: () => {
        this.systemService.fetchModelConfigEnv().subscribe({
          next: () => {
            setTimeout(() => this.isRefreshingDiagnostics.set(false), 450);
          },
          error: () => this.isRefreshingDiagnostics.set(false)
        });
      },
      error: () => this.isRefreshingDiagnostics.set(false)
    });
  }

  public restartAdbServer(): void {
    this.adbRestartFeedback.set(null);
    this.systemService.restartAdb().subscribe({
      next: (res) => {
        this.adbRestartFeedback.set(
          res?.restart_result?.skipped ? 'Devices Refreshed ✓' : 'ADB Refreshed ✓'
        );
        setTimeout(() => this.adbRestartFeedback.set(null), 2500);
      },
      error: () => {
        this.adbRestartFeedback.set('Restart Failed');
        setTimeout(() => this.adbRestartFeedback.set(null), 3000);
      }
    });
  }

  public connectWifiDevice(): void {
    if (this.isRemoteAdbServer()) {
      this.wifiConnectError.set('Switch to local ADB before connecting a Wireless ADB device.');
      return;
    }
    const host = this.wifiHost().trim();
    const portStr = this.wifiPort().trim() || '5555';
    const port = parseInt(portStr, 10) || 5555;

    if (!host) {
      this.wifiConnectError.set('Please enter a valid IP address.');
      return;
    }

    this.isConnectingWifi.set(true);
    this.wifiConnectError.set(null);
    this.wifiConnectMessage.set(null);

    this.systemService.connectWirelessAdb(host, port).subscribe({
      next: (res) => {
        this.isConnectingWifi.set(false);
        const cr = res?.connect_result;
        if (cr?.success) {
          this.wifiConnectMessage.set(`Connected to ${host}:${port}!`);
          setTimeout(() => this.wifiConnectMessage.set(null), 4000);
        } else {
          this.wifiConnectError.set(cr?.message || 'Connection failed. Please check phone IP & Wi-Fi.');
        }
      },
      error: (err) => {
        this.isConnectingWifi.set(false);
        this.wifiConnectError.set(err?.error?.detail || 'Failed to connect. Please check adb connection.');
      }
    });
  }

  public connectRemoteAdbServer(): void {
    const host = this.remoteAdbHost().trim();
    const port = Number(this.remoteAdbPort().trim());

    if (!host) {
      this.remoteAdbError.set('Enter the host name or IP address of the ADB server.');
      return;
    }
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      this.remoteAdbError.set('Enter a port between 1 and 65535.');
      return;
    }

    this.isConnectingRemoteAdb.set(true);
    this.remoteAdbError.set(null);
    this.remoteAdbMessage.set(null);
    this.remoteAdbDevices.set([]);
    this.remoteAdbProbeResult.set(null);

    this.systemService.probeAdbServer(host, port).subscribe({
      next: response => {
        this.isConnectingRemoteAdb.set(false);
        const result = response.connection_result;
        if (result.success) {
          this.remoteAdbProbeResult.set(result);
          this.remoteAdbDevices.set(result.devices || []);
          this.remoteAdbMessage.set(result.message);
        } else {
          this.remoteAdbError.set(result.message);
        }
      },
      error: error => {
        this.isConnectingRemoteAdb.set(false);
        this.remoteAdbError.set(
          error?.error?.detail || 'Unable to test the ADB server endpoint.'
        );
      }
    });
  }

  public activateRemoteAdbServer(): void {
    const tested = this.remoteAdbProbeResult();
    if (!tested?.success) {
      this.remoteAdbError.set('Test the endpoint before using it.');
      return;
    }

    this.isActivatingRemoteAdb.set(true);
    this.remoteAdbError.set(null);
    this.systemService.connectAdbServer(
      tested.endpoint.host,
      tested.endpoint.port,
      this.rememberRemoteAdb()
    ).subscribe({
      next: response => {
        this.isActivatingRemoteAdb.set(false);
        const result = response.connection_result;
        if (result.success) {
          this.remoteAdbProbeResult.set(result);
          this.remoteAdbDevices.set(result.devices || []);
          this.remoteAdbMessage.set(result.message);
        } else {
          this.remoteAdbError.set(result.message);
        }
      },
      error: error => {
        this.isActivatingRemoteAdb.set(false);
        this.remoteAdbError.set(
          error?.error?.detail || 'Unable to use the ADB server endpoint.'
        );
      }
    });
  }

  public updateRemoteAdbHost(value: string): void {
    this.remoteAdbHost.set(value);
    this.clearRemoteAdbProbe();
  }

  public updateRemoteAdbPort(value: string): void {
    this.remoteAdbPort.set(value);
    this.clearRemoteAdbProbe();
  }

  private clearRemoteAdbProbe(): void {
    this.remoteAdbProbeResult.set(null);
    this.remoteAdbDevices.set([]);
    this.remoteAdbMessage.set(null);
    this.remoteAdbError.set(null);
  }

  public switchToLocalAdbServer(): void {
    this.isSwitchingToLocalAdb.set(true);
    this.remoteAdbError.set(null);
    this.systemService.useLocalAdbServer(true).subscribe({
      next: response => {
        this.isSwitchingToLocalAdb.set(false);
        this.remoteAdbDevices.set([]);
        this.remoteAdbMessage.set(response.connection_result.message);
      },
      error: error => {
        this.isSwitchingToLocalAdb.set(false);
        this.remoteAdbError.set(
          error?.error?.detail || 'Unable to switch back to the local ADB server.'
        );
      }
    });
  }

  public toggleConnectionMethods(): void {
    this.showConnectionMethods.update(value => !value);
  }

  public launchAvdEmulator(avdName: string): void {
    if (this.isRemoteAdbServer()) {
      return;
    }
    this.systemService.launchEmulator(avdName).subscribe();
  }

  public toggleLaunchLogs(): void {
    this.showLaunchLogs.update(v => !v);
  }

  public stopEmulator(): void {
    this.systemService.stopEmulator().subscribe();
  }

  public dismissEmulatorStatus(): void {
    this.systemService.dismissEmulatorStatus().subscribe();
  }

  public isDeviceSelected(serial: string): boolean {
    return this.selectedDeviceSerials().includes(serial);
  }

  public toggleTargetDevice(serial: string): void {
    this.systemService.toggleDeviceSelection(serial);
  }

  public toggleSelectAllDevices(): void {
    this.systemService.toggleSelectAllDevices();
  }

  public selectTargetDevice(serial: string): void {
    this.toggleTargetDevice(serial);
  }

  public formatDeviceResolution(resolution: string | null | undefined): string {
    const raw = (resolution || '').trim();
    return raw ? raw.replace(/\s*[xX×]\s*/g, '×') : '';
  }

  public getEmulatorCommand(avdName: string): string {
    const p = this.emulatorPath();
    const cmd = this.isEmulatorInPath() ? 'emulator' : (p || '~/Android/Sdk/emulator/emulator');
    return `${cmd} -avd ${avdName}`;
  }

  public copyToClipboard(text: string, id: string): void {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text).then(() => {
        this.copiedId.set(id);
        setTimeout(() => {
          if (this.copiedId() === id) {
            this.copiedId.set(null);
          }
        }, 2000);
      });
    }
  }

  public setProfile(profile: 'flash' | 'pro'): void {
    this.selectedProfile.set(profile);
  }

  public setCategory(cat: SuggestionCategory): void {
    this.selectedCategory.set(cat);
  }

  public shuffleSuggestions(): void {
    this.shuffleOffset.update(v => v + 3);
  }

  public getAppNamesDisplay(apps: AppReference[]): string {
    return apps.map(a => a.name).join(' + ');
  }

  public applySuggestion(item: SmartSuggestion): void {
    this.taskGoal.set(item.goal);
    this.selectedProfile.set(item.profile);
    this.errorMessage.set(null);
  }

  public applyQuickPrompt(promptGoal: string, profile?: 'flash' | 'pro'): void {
    this.taskGoal.set(promptGoal);
    if (profile) {
      this.selectedProfile.set(profile);
    }
    this.errorMessage.set(null);
  }


  public proceedToLauncher(): void {
    this.setTab('launcher');
  }

  public runTask(): void {
    const goal = this.taskGoal().trim();
    if (!goal) {
      this.errorMessage.set('Please enter a task goal before running.');
      return;
    }

    if (this.connectedDevices().length === 0) {
      this.errorMessage.set('No Android device connected. Please connect a device first.');
      this.activeTab.set('diagnostics');
      return;
    }

    if (!this.isReady()) {
      this.errorMessage.set('System prerequisites are not satisfied. Please review System Setup first.');
      this.activeTab.set('diagnostics');
      return;
    }

    const selectedSerials = this.selectedDevices().map(device => device.serial);
    const fallbackSerial = this.activeDevice()?.serial || this.selectedDeviceSerial();
    const targetSerials = selectedSerials.length > 0
      ? selectedSerials
      : (fallbackSerial ? [fallbackSerial] : []);

    if (targetSerials.length === 0) {
      this.errorMessage.set('Please select at least one target device before running.');
      return;
    }

    const deviceTarget: string | string[] =
      targetSerials.length > 1 ? targetSerials : targetSerials[0];

    this.isSubmitting.set(true);
    this.errorMessage.set(null);

    this.agentService
      .runTask(
        goal,
        this.selectedProfile(),
        this.selectedProfile() === 'pro' && this.expectedOutput().trim()
          ? this.expectedOutput().trim()
          : undefined,
        this.selectedProfile() === 'pro' ? this.enableOutputter() : undefined,
        this.selectedProfile() === 'pro'
          ? { verificationLevel: this.verificationLevel().id, explorerMode: this.explorerMode().id }
          : undefined,
        deviceTarget
      )
      .subscribe({
        next: () => {
          this.isSubmitting.set(false);
          this.agentService.fetchStatus?.();
          this.router.navigate(['/workspace']);
        },
        error: (err) => {
          console.error('Failed to submit task from home page:', err);
          this.isSubmitting.set(false);
          this.errorMessage.set(
            err?.error?.detail || 'Failed to submit task. Please check server connection.'
          );
        }
      });
  }
}
