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

import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  OnInit,
  computed,
  inject,
  signal,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';

export interface BenchOpticsStatus {
  camera_source: string;
  backend: string;
  opened: boolean;
  frame_width: number;
  frame_height: number;
  autofocus_supported: boolean;
  focus_supported: boolean;
  exposure_supported: boolean;
  brightness_supported: boolean;
  autofocus: boolean | null;
  focus_value: number | null;
  focus_min: number;
  focus_max: number;
  exposure: number | null;
  brightness: number | null;
  needs_physical_focus: boolean;
  status_message: string;
}

export interface BenchSharpnessSnapshot {
  laplacian_variance: number;
  peak_sharpness: number;
  laplacian_baseline: number | null;
  ratio_to_peak: number;
  ratio_to_baseline: number | null;
  quality: 'unknown' | 'blurry' | 'moderate' | 'sharp';
  samples: number;
}

export type BenchRotationDeg = 0 | 90 | 180 | 270;
export type BenchZoomLevel = 1 | 1.5 | 2 | 3;
export type BenchDeviceType = 'smartwatch' | 'ios' | 'generic_screen';
export type HumanAuditStatus = 'PENDING' | 'ACCURATE' | 'PARTIAL' | 'HALLUCINATION_OR_ERROR';

export interface BenchProfileSummary {
  profile_id: string;
  display_name: string;
  device_type: BenchDeviceType;
  camera_source: string;
  camera_index: string;
  camera_backend: string | null;
  preferred_resolution: [number, number] | null;
  screen_shape: 'rect' | 'circle';
  output_width: number;
  output_height: number;
  rotation_deg: BenchRotationDeg;
  has_homography: boolean;
  has_optical_settings: boolean;
  laplacian_baseline: number | null;
  exposure: number | null;
  brightness: number | null;
  autofocus: boolean | null;
  focus_value: number | null;
  path: string;
  exists: boolean;
  is_active: boolean;
  is_builtin: boolean;
  dut_context: string;
}

export interface BenchCalibrationSummary {
  path: string;
  exists: boolean;
  profile_id?: string;
  display_name?: string;
  device_type?: BenchDeviceType;
  dut_context?: string;
  has_homography: boolean;
  screen_shape: string;
  output_width?: number;
  output_height?: number;
  source_quad?: number[][] | null;
  camera_frame_size?: number[] | null;
  camera_source: string | null;
  rotation_deg?: BenchRotationDeg;
  camera_rotation_deg?: BenchRotationDeg;
  autofocus: boolean | null;
  focus_value: number | null;
  exposure: number | null;
  brightness: number | null;
  laplacian_baseline: number | null;
  camera_backend: string | null;
}

export interface BenchCameraStatusResponse {
  connected: boolean;
  active_profile?: string;
  profiles?: BenchProfileSummary[];
  camera_source: string;
  backend: string;
  requested_backend: string;
  rotation_deg?: BenchRotationDeg;
  display_width?: number;
  display_height?: number;
  last_error: string | null;
  optics: BenchOpticsStatus;
  sharpness: BenchSharpnessSnapshot;
  sharpness_region: 'homography_roi' | 'center_crop_55';
  calibration: BenchCalibrationSummary;
}

export interface BenchObservationRecord {
  run_id: string;
  timestamp: string;
  dut_profile: string;
  dut_display_name: string;
  device_type: string;
  camera_index: string;
  rotation_deg: number;
  exposure: number | null;
  brightness: number | null;
  laplacian_var: number;
  laplacian_baseline: number | null;
  sharpness_quality: string;
  has_homography: boolean;
  roi_width: number;
  roi_height: number;
  image_raw_path: string;
  image_rect_path: string;
  image_vlm_path?: string;
  image_rect_url?: string;
  image_raw_url?: string;
  prompt: string;
  model_name: string;
  provider: string;
  vlm_latency_ms: number;
  total_latency_ms: number;
  image_payload_kb: number;
  vlm_response_text: string;
  human_audit: HumanAuditStatus;
  human_audit_note: string;
}

interface CalibPointOverlay {
  imgX: number;
  imgY: number;
  pctX: number;
  pctY: number;
}

@Component({
  selector: 'app-bench-optics',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './bench-optics.component.html',
  styleUrl: './bench-optics.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class BenchOpticsComponent implements OnInit {
  private http = inject(HttpClient);
  private destroyRef = inject(DestroyRef);

  public status = signal<BenchCameraStatusResponse | null>(null);
  public profiles = signal<BenchProfileSummary[]>([]);
  public activeProfileId = signal<string>('ios_iphone');
  public isBusy = signal<boolean>(false);
  public isSaving = signal<boolean>(false);
  public isSwitchingProfile = signal<boolean>(false);
  public feedbackMessage = signal<string | null>(null);
  public errorMessage = signal<string | null>(null);

  // Camera connection form state
  public cameraSource = signal<string>('1');
  public selectedBackend = signal<'auto' | 'dshow' | 'msmf'>('auto');
  public viewMode = signal<'roi' | 'full'>('roi');
  public streamNonce = signal<number>(Date.now());

  // Optical & orientation controls form state
  public rotationDeg = signal<BenchRotationDeg>(270);
  public readonly rotationOptions: ReadonlyArray<{ deg: BenchRotationDeg; label: string }> = [
    { deg: 0, label: '0°' },
    { deg: 90, label: '90° ↻' },
    { deg: 180, label: '180°' },
    { deg: 270, label: '270° ↺' },
  ];
  public autofocusEnabled = signal<boolean>(false);
  public focusValue = signal<number>(30);
  public exposureValue = signal<number>(-7);
  public brightnessValue = signal<number>(128);

  // Interactive 4-point homography calibration state
  public isCalibrating = signal<boolean>(false);
  public isSavingCalibration = signal<boolean>(false);
  public calibShape = signal<'rect' | 'circle'>('rect');
  public calibPoints = signal<CalibPointOverlay[]>([]);
  public readonly rectCornerLabels = ['1: Sup-Esq (TL)', '2: Sup-Dir (TR)', '3: Inf-Dir (BR)', '4: Inf-Esq (BL)'];
  public readonly circleCornerLabels = ['1: Topo (12h)', '2: Direita (3h)', '3: Base (6h)', '4: Esquerda (9h)'];

  // Fast Observe & Describe (Screenshot + VLM Reading + Audit) state
  public observePrompt = signal<string>('');
  public isObserving = signal<boolean>(false);
  public latestObservation = signal<BenchObservationRecord | null>(null);
  public observationHistory = signal<BenchObservationRecord[]>([]);
  public auditNote = signal<string>('');
  public isAuditing = signal<boolean>(false);
  public auditFeedback = signal<string | null>(null);

  // Zoom, Pan & Fullscreen modal state
  public readonly zoomOptions: ReadonlyArray<{ value: BenchZoomLevel; label: string }> = [
    { value: 1, label: 'Ajustar (Fit)' },
    { value: 1.5, label: '1.5x' },
    { value: 2, label: '2x' },
    { value: 3, label: '3x' },
  ];
  public zoomLevel = signal<BenchZoomLevel>(1);
  public panX = signal<number>(0);
  public panY = signal<number>(0);
  public isPanning = signal<boolean>(false);
  public isFullscreenOpen = signal<boolean>(false);
  private panStartClientX = 0;
  private panStartClientY = 0;
  private panOriginX = 0;
  private panOriginY = 0;

  private pollTimer: ReturnType<typeof setInterval> | null = null;
  private controlsInitialized = false;

  public activeProfileSummary = computed<BenchProfileSummary | null>(() => {
    const pid = this.activeProfileId();
    return this.profiles().find((p) => p.profile_id === pid) ?? null;
  });

  public activeProfileName = computed<string>(() => {
    return (
      this.activeProfileSummary()?.display_name ||
      this.status()?.calibration?.display_name ||
      this.activeProfileId()
    );
  });

  public activeDeviceIcon = computed<string>(() => {
    const dtype =
      this.activeProfileSummary()?.device_type || this.status()?.calibration?.device_type;
    if (dtype === 'ios') return 'smartphone';
    if (dtype === 'smartwatch') return 'watch';
    return 'developer_board';
  });

  public calibNextPrompt = computed<string>(() => {
    const pts = this.calibPoints();
    const labels = this.calibShape() === 'circle' ? this.circleCornerLabels : this.rectCornerLabels;
    if (pts.length >= 4) {
      return '4 pontos marcados! Clique em "Salvar Homografia" para aplicar.';
    }
    return `Clique no ponto ${labels[pts.length]}`;
  });

  public calibPolygonPoints = computed<string>(() => {
    return this.calibPoints()
      .map((p) => `${p.pctX.toFixed(2)},${p.pctY.toFixed(2)}`)
      .join(' ');
  });

  public previewTransform = computed(() => {
    if (this.isCalibrating()) {
      return 'translate(0px, 0px) scale(1)';
    }
    const z = this.zoomLevel();
    if (z <= 1) {
      return 'translate(0px, 0px) scale(1)';
    }
    return `translate(${this.panX()}px, ${this.panY()}px) scale(${z})`;
  });

  public displayResolutionLabel = computed(() => {
    const st = this.status();
    if (!st?.optics?.opened) return '';
    const w = st.display_width || st.optics.frame_width;
    const h = st.display_height || st.optics.frame_height;
    return `${w}×${h}`;
  });

  public isConnected = computed(() => this.status()?.connected === true);

  public streamUrl = computed(() => {
    if (!this.isConnected()) {
      return '';
    }
    const mode = this.isCalibrating() ? 'full' : this.viewMode();
    const annotate = this.isCalibrating() ? 'false' : 'true';
    return `/api/bench/camera/stream?view=${mode}&annotate=${annotate}&t=${this.streamNonce()}`;
  });

  public sharpnessPercent = computed(() => {
    const snap = this.status()?.sharpness;
    if (!snap || snap.peak_sharpness <= 0) {
      return 0;
    }
    return Math.max(0, Math.min(100, Math.round(snap.ratio_to_peak * 100)));
  });

  public qualityLabel = computed(() => {
    const q = this.status()?.sharpness?.quality ?? 'unknown';
    switch (q) {
      case 'sharp':
        return 'Nítido';
      case 'moderate':
        return 'Moderado';
      case 'blurry':
        return 'Desfocado';
      default:
        return 'Aguardando';
    }
  });

  private onWindowKeyDown = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') {
      if (this.isFullscreenOpen()) {
        this.closeFullscreen();
      } else if (this.isCalibrating()) {
        this.cancelCalibrationMode();
      }
    }
  };

  ngOnInit(): void {
    this.fetchStatus(false, true);
    this.fetchObservationHistory();
    this.pollTimer = setInterval(() => {
      if (this.isConnected() && !this.isCalibrating()) {
        this.fetchStatus(true, false);
      }
    }, 600);

    if (typeof window !== 'undefined') {
      window.addEventListener('keydown', this.onWindowKeyDown);
    }

    this.destroyRef.onDestroy(() => {
      if (this.pollTimer !== null) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
      if (typeof window !== 'undefined') {
        window.removeEventListener('keydown', this.onWindowKeyDown);
      }
    });
  }

  public fetchStatus(refreshSharpness: boolean, syncControls: boolean): void {
    this.http
      .get<BenchCameraStatusResponse>(
        `/api/bench/camera/status?refresh=${refreshSharpness ? 'true' : 'false'}`
      )
      .subscribe({
        next: (data) => {
          this.status.set(data);
          if (data.profiles && data.profiles.length > 0) {
            this.profiles.set(data.profiles);
          }
          if (data.active_profile) {
            this.activeProfileId.set(data.active_profile);
          }
          if (syncControls || !this.controlsInitialized) {
            this.syncFormFromStatus(data);
            this.controlsInitialized = true;
          }
        },
        error: () => {
          if (syncControls) {
            this.errorMessage.set('Não foi possível consultar o status da câmera da bancada.');
          }
        },
      });
  }

  public selectProfile(profileId: string): void {
    if (!profileId || this.isSwitchingProfile()) return;
    this.isSwitchingProfile.set(true);
    this.errorMessage.set(null);
    this.feedbackMessage.set(null);
    this.isCalibrating.set(false);
    this.calibPoints.set([]);

    this.http
      .post<BenchCameraStatusResponse>('/api/bench/profiles/select', { profile_id: profileId })
      .subscribe({
        next: (data) => {
          this.status.set(data);
          if (data.profiles) {
            this.profiles.set(data.profiles);
          }
          this.activeProfileId.set(data.active_profile || profileId);
          this.syncFormFromStatus(data);
          this.streamNonce.set(Date.now());
          this.isSwitchingProfile.set(false);
          this.feedbackMessage.set(
            `Perfil ativo alterado para "${data.calibration?.display_name || profileId}" ` +
              `(rotação ${data.rotation_deg ?? 0}°, câmera ${data.camera_source}).`
          );
          this.fetchObservationHistory();
        },
        error: (err) => {
          this.isSwitchingProfile.set(false);
          this.errorMessage.set(err?.error?.detail || 'Erro ao alternar perfil de dispositivo.');
        },
      });
  }

  private syncFormFromStatus(data: BenchCameraStatusResponse): void {
    const src = data.calibration?.camera_source || data.camera_source || '1';
    this.cameraSource.set(src);

    const rot =
      data.rotation_deg ??
      data.calibration?.rotation_deg ??
      data.calibration?.camera_rotation_deg ??
      0;
    if (rot === 0 || rot === 90 || rot === 180 || rot === 270) {
      this.rotationDeg.set(rot);
    }

    const backend = data.calibration?.camera_backend || data.requested_backend || 'auto';
    if (backend === 'auto' || backend === 'dshow' || backend === 'msmf') {
      this.selectedBackend.set(backend);
    }

    const af = data.optics?.autofocus ?? data.calibration?.autofocus;
    if (af !== null && af !== undefined) {
      this.autofocusEnabled.set(Boolean(af));
    }

    const foc = data.optics?.focus_value ?? data.calibration?.focus_value;
    if (foc !== null && foc !== undefined && Number.isFinite(foc)) {
      this.focusValue.set(Math.round(foc));
    }

    const exp = data.optics?.exposure ?? data.calibration?.exposure;
    if (exp !== null && exp !== undefined && Number.isFinite(exp)) {
      this.exposureValue.set(Math.round(exp * 10) / 10);
    }

    const bri = data.optics?.brightness ?? data.calibration?.brightness;
    if (bri !== null && bri !== undefined && Number.isFinite(bri)) {
      this.brightnessValue.set(Math.round(bri));
    }

    const shape = data.calibration?.screen_shape;
    if (shape === 'rect' || shape === 'circle') {
      this.calibShape.set(shape);
    }
  }

  public connectCamera(): void {
    this.isBusy.set(true);
    this.errorMessage.set(null);
    this.feedbackMessage.set(null);

    this.http
      .post<BenchCameraStatusResponse>('/api/bench/camera/connect', {
        camera_source: this.cameraSource().trim() || '1',
        backend: this.selectedBackend(),
      })
      .subscribe({
        next: (data) => {
          this.status.set(data);
          this.syncFormFromStatus(data);
          this.streamNonce.set(Date.now());
          this.isBusy.set(false);
          this.feedbackMessage.set(
            `Câmera ${data.camera_source} conectada (${data.backend.toUpperCase()} — ` +
              `${data.optics.frame_width}x${data.optics.frame_height}) para ${this.activeProfileName()}.`
          );
        },
        error: (err) => {
          this.isBusy.set(false);
          this.errorMessage.set(
            err?.error?.detail ||
              'Falha ao abrir a câmera USB. Verifique o índice ou se outro app está usando a câmera.'
          );
        },
      });
  }

  public disconnectCamera(): void {
    this.isBusy.set(true);
    this.errorMessage.set(null);
    this.isCalibrating.set(false);
    this.calibPoints.set([]);
    this.http.post<BenchCameraStatusResponse>('/api/bench/camera/disconnect', {}).subscribe({
      next: (data) => {
        this.status.set(data);
        this.isBusy.set(false);
        this.feedbackMessage.set('Câmera liberada.');
      },
      error: () => {
        this.isBusy.set(false);
      },
    });
  }

  public setViewMode(mode: 'roi' | 'full'): void {
    if (this.isCalibrating()) {
      this.cancelCalibrationMode();
    }
    this.viewMode.set(mode);
    this.resetZoomAndPan();
    this.streamNonce.set(Date.now());
  }

  // --- Interactive 4-point Homography Calibration in /bench ---

  public startCalibrationMode(): void {
    if (!this.isConnected()) {
      this.errorMessage.set('Conecte a câmera antes de calibrar os 4 pontos da tela.');
      return;
    }
    this.errorMessage.set(null);
    this.feedbackMessage.set(null);
    this.resetZoomAndPan();
    this.calibPoints.set([]);
    this.isCalibrating.set(true);
    this.streamNonce.set(Date.now());
  }

  public cancelCalibrationMode(): void {
    this.isCalibrating.set(false);
    this.calibPoints.set([]);
    this.streamNonce.set(Date.now());
  }

  public undoCalibrationPoint(): void {
    const pts = this.calibPoints();
    if (pts.length > 0) {
      this.calibPoints.set(pts.slice(0, -1));
    }
  }

  public onCalibrationImageClick(event: MouseEvent): void {
    if (!this.isCalibrating() || this.calibPoints().length >= 4) {
      return;
    }
    const img = event.currentTarget as HTMLImageElement | null;
    if (!img || !img.naturalWidth || !img.naturalHeight) {
      return;
    }
    const rect = img.getBoundingClientRect();
    const natW = img.naturalWidth;
    const natH = img.naturalHeight;

    // Account for object-fit: contain letterboxing inside the <img> element box.
    const containerRatio = rect.width / rect.height;
    const imageRatio = natW / natH;
    let renderedW = rect.width;
    let renderedH = rect.height;
    let offsetX = 0;
    let offsetY = 0;
    if (imageRatio > containerRatio) {
      renderedH = rect.width / imageRatio;
      offsetY = (rect.height - renderedH) / 2;
    } else {
      renderedW = rect.height * imageRatio;
      offsetX = (rect.width - renderedW) / 2;
    }

    const relX = event.clientX - rect.left - offsetX;
    const relY = event.clientY - rect.top - offsetY;
    if (relX < 0 || relY < 0 || relX > renderedW || relY > renderedH) {
      return;
    }

    const imgX = Math.max(0, Math.min(natW - 1, (relX / renderedW) * natW));
    const imgY = Math.max(0, Math.min(natH - 1, (relY / renderedH) * natH));
    const pctX = ((offsetX + relX) / rect.width) * 100;
    const pctY = ((offsetY + relY) / rect.height) * 100;

    this.calibPoints.update((pts) => [
      ...pts,
      {
        imgX: Math.round(imgX * 10) / 10,
        imgY: Math.round(imgY * 10) / 10,
        pctX,
        pctY,
      },
    ]);
  }

  public saveHomographyCalibration(): void {
    const pts = this.calibPoints();
    if (pts.length !== 4 || this.isSavingCalibration()) return;
    this.isSavingCalibration.set(true);
    this.errorMessage.set(null);

    const dtype =
      this.activeProfileSummary()?.device_type || this.status()?.calibration?.device_type;
    const targetLongSide = dtype === 'ios' ? 768 : 480;

    this.http
      .post<BenchCameraStatusResponse>('/api/bench/camera/calibrate', {
        points: pts.map((p) => [p.imgX, p.imgY]),
        screen_shape: this.calibShape(),
        target_long_side: targetLongSide,
        apply_circular_mask: this.calibShape() === 'circle',
        reset_homography: false,
      })
      .subscribe({
        next: (data) => {
          this.status.set(data);
          if (data.profiles) this.profiles.set(data.profiles);
          this.isSavingCalibration.set(false);
          this.isCalibrating.set(false);
          this.calibPoints.set([]);
          this.viewMode.set('roi');
          this.streamNonce.set(Date.now());
          this.feedbackMessage.set(
            `Homografia de 4 pontos salva no perfil "${this.activeProfileName()}" ` +
              `(ROI ${data.calibration?.output_width}×${data.calibration?.output_height}).`
          );
        },
        error: (err) => {
          this.isSavingCalibration.set(false);
          this.errorMessage.set(err?.error?.detail || 'Erro ao salvar homografia de 4 pontos.');
        },
      });
  }

  public resetHomographyCalibration(): void {
    if (this.isSavingCalibration()) return;
    this.isSavingCalibration.set(true);
    this.errorMessage.set(null);
    this.http
      .post<BenchCameraStatusResponse>('/api/bench/camera/calibrate', {
        reset_homography: true,
        screen_shape: this.calibShape(),
      })
      .subscribe({
        next: (data) => {
          this.status.set(data);
          if (data.profiles) this.profiles.set(data.profiles);
          this.isSavingCalibration.set(false);
          this.isCalibrating.set(false);
          this.calibPoints.set([]);
          this.streamNonce.set(Date.now());
          this.feedbackMessage.set(
            `Homografia limpa no perfil "${this.activeProfileName()}" (usando frame completo).`
          );
        },
        error: (err) => {
          this.isSavingCalibration.set(false);
          this.errorMessage.set(err?.error?.detail || 'Erro ao limpar homografia.');
        },
      });
  }

  // --- Fast Observe & Describe (Screenshot + VLM + Audit) ---

  public captureAndDescribe(): void {
    if (this.isObserving()) return;
    this.isObserving.set(true);
    this.errorMessage.set(null);
    this.auditFeedback.set(null);

    const customPrompt = this.observePrompt().trim();
    this.http
      .post<BenchObservationRecord>('/api/bench/observe', {
        prompt: customPrompt || null,
        profile_id: this.activeProfileId(),
      })
      .subscribe({
        next: (rec) => {
          this.latestObservation.set(rec);
          this.auditNote.set(rec.human_audit_note || '');
          this.isObserving.set(false);
          this.feedbackMessage.set(
            `Leitura concluída (${rec.provider}/${rec.model_name} em ` +
              `${Math.round(rec.vlm_latency_ms)} ms · ${rec.image_payload_kb} KB · σ² Lap ${rec.laplacian_var}).`
          );
          this.fetchObservationHistory();
        },
        error: (err) => {
          this.isObserving.set(false);
          this.errorMessage.set(
            err?.error?.detail || 'Falha ao capturar e descrever a tela com o VLM.'
          );
        },
      });
  }

  public fetchObservationHistory(): void {
    const pid = this.activeProfileId();
    this.http
      .get<{ records: BenchObservationRecord[] }>(
        `/api/bench/observe/history?profile_id=${encodeURIComponent(pid)}&limit=12`
      )
      .subscribe({
        next: (res) => {
          const list = res?.records || [];
          this.observationHistory.set(list);
          if (!this.latestObservation() && list.length > 0) {
            this.latestObservation.set(list[0]);
            this.auditNote.set(list[0].human_audit_note || '');
          }
        },
        error: () => {
          // Non-fatal
        },
      });
  }

  public selectHistoryObservation(rec: BenchObservationRecord): void {
    this.latestObservation.set(rec);
    this.auditNote.set(rec.human_audit_note || '');
    this.auditFeedback.set(null);
  }

  public submitAudit(verdict: HumanAuditStatus): void {
    const current = this.latestObservation();
    if (!current || this.isAuditing()) return;
    this.isAuditing.set(true);
    this.auditFeedback.set(null);

    this.http
      .patch<BenchObservationRecord>(`/api/bench/observe/${encodeURIComponent(current.run_id)}/audit`, {
        human_audit: verdict,
        human_audit_note: this.auditNote().trim(),
      })
      .subscribe({
        next: (updated) => {
          this.latestObservation.set(updated);
          this.observationHistory.update((items) =>
            items.map((item) => (item.run_id === updated.run_id ? updated : item))
          );
          this.isAuditing.set(false);
          this.auditFeedback.set(`Auditoria salva (${this.auditLabel(verdict)}) em JSON e CSV.`);
        },
        error: (err) => {
          this.isAuditing.set(false);
          this.errorMessage.set(err?.error?.detail || 'Erro ao salvar auditoria humana.');
        },
      });
  }

  public auditLabel(status: HumanAuditStatus | string): string {
    switch (status) {
      case 'ACCURATE':
        return 'Correto';
      case 'PARTIAL':
        return 'Parcial';
      case 'HALLUCINATION_OR_ERROR':
        return 'Erro / Alucinação';
      default:
        return 'Pendente';
    }
  }

  // --- Orientation, Zoom & Optics ---

  public setRotation(deg: BenchRotationDeg): void {
    this.rotationDeg.set(deg);
    this.resetZoomAndPan();
    this.applyOptics(false);
  }

  public rotateClockwise90(): void {
    const next = (((this.rotationDeg() + 90) % 360) as BenchRotationDeg);
    this.setRotation(next);
  }

  public setZoom(level: BenchZoomLevel): void {
    this.zoomLevel.set(level);
    if (level <= 1) {
      this.panX.set(0);
      this.panY.set(0);
    }
  }

  public resetZoomAndPan(): void {
    this.zoomLevel.set(1);
    this.panX.set(0);
    this.panY.set(0);
    this.isPanning.set(false);
  }

  public onStagePointerDown(event: PointerEvent): void {
    if (this.isCalibrating() || this.zoomLevel() <= 1 || !this.isConnected()) {
      return;
    }
    event.preventDefault();
    this.isPanning.set(true);
    this.panStartClientX = event.clientX;
    this.panStartClientY = event.clientY;
    this.panOriginX = this.panX();
    this.panOriginY = this.panY();
    const target = event.currentTarget as HTMLElement | null;
    target?.setPointerCapture?.(event.pointerId);
  }

  public onStagePointerMove(event: PointerEvent): void {
    if (!this.isPanning()) {
      return;
    }
    const dx = event.clientX - this.panStartClientX;
    const dy = event.clientY - this.panStartClientY;
    const limit = 420 * this.zoomLevel();
    this.panX.set(Math.max(-limit, Math.min(limit, this.panOriginX + dx)));
    this.panY.set(Math.max(-limit, Math.min(limit, this.panOriginY + dy)));
  }

  public onStagePointerUp(event: PointerEvent): void {
    if (!this.isPanning()) {
      return;
    }
    this.isPanning.set(false);
    const target = event.currentTarget as HTMLElement | null;
    target?.releasePointerCapture?.(event.pointerId);
  }

  public openFullscreen(): void {
    this.isFullscreenOpen.set(true);
  }

  public closeFullscreen(): void {
    this.isFullscreenOpen.set(false);
    this.isPanning.set(false);
  }

  public toggleAutofocus(enabled: boolean): void {
    this.autofocusEnabled.set(enabled);
    this.applyOptics(false);
  }

  public nudgeFocus(delta: number): void {
    const min = this.status()?.optics?.focus_min ?? 0;
    const max = this.status()?.optics?.focus_max ?? 255;
    const next = Math.max(min, Math.min(max, this.focusValue() + delta));
    this.autofocusEnabled.set(false);
    this.focusValue.set(next);
    this.applyOptics(false);
  }

  public onFocusSliderChange(val: number): void {
    this.autofocusEnabled.set(false);
    this.focusValue.set(Number(val));
    this.applyOptics(false);
  }

  public onExposureSliderChange(val: number): void {
    this.exposureValue.set(Number(val));
    this.applyOptics(false);
  }

  public onBrightnessSliderChange(val: number): void {
    this.brightnessValue.set(Number(val));
    this.applyOptics(false);
  }

  public applyOptics(save: boolean): void {
    if (save) {
      this.isSaving.set(true);
    }
    this.errorMessage.set(null);
    if (save) {
      this.feedbackMessage.set(null);
    }

    const optics = this.status()?.optics;
    const payload: Record<string, unknown> = {
      autofocus: this.autofocusEnabled(),
      focus_value: this.autofocusEnabled() ? null : this.focusValue(),
      exposure: optics?.exposure_supported !== false ? this.exposureValue() : null,
      brightness: optics?.brightness_supported !== false ? this.brightnessValue() : null,
      rotation_deg: this.rotationDeg(),
      save,
      record_baseline: save,
    };

    this.http.post<BenchCameraStatusResponse>('/api/bench/camera/optics', payload).subscribe({
      next: (data) => {
        this.status.set(data);
        if (data.profiles) this.profiles.set(data.profiles);
        this.isSaving.set(false);
        if (save) {
          const base = data.calibration?.laplacian_baseline;
          this.feedbackMessage.set(
            `Parâmetros ópticos e rotação (${this.rotationDeg()}°) salvos no perfil "${this.activeProfileName()}"` +
              (base !== null && base !== undefined ? ` (baseline Laplaciano: ${base.toFixed(1)}).` : '.')
          );
        }
      },
      error: (err) => {
        this.isSaving.set(false);
        this.errorMessage.set(err?.error?.detail || 'Erro ao aplicar/salvar parâmetros ópticos.');
      },
    });
  }

  public resetPeak(): void {
    this.http.post<BenchCameraStatusResponse>('/api/bench/camera/reset-peak', {}).subscribe({
      next: (data) => {
        this.status.set(data);
      },
    });
  }
}
