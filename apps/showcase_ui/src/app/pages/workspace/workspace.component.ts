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

import { Component, ChangeDetectionStrategy, NgZone, DestroyRef, inject, computed, signal, ViewChild, ElementRef, OnInit } from '@angular/core';

import { DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { AgentStreamComponent } from '../../components/agent-stream/agent-stream.component';
import { ChatInterfaceComponent } from '../../components/chat-interface/chat-interface.component';
import { FloatingVideoPlayerComponent } from '../../components/floating-video-player/floating-video-player.component';
import { AgentService } from '../../services/agent.service';
import { SystemService } from '../../services/system.service';
import { BenchHitlState } from '../../core/models/system.model';

@Component({
  selector: 'app-workspace',
  standalone: true,
  imports: [
    DecimalPipe,
    FormsModule,
    AgentStreamComponent,
    ChatInterfaceComponent,
    FloatingVideoPlayerComponent
],
  templateUrl: './workspace.component.html',
  styleUrl: './workspace.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush
})
export class WorkspaceComponent implements OnInit {
  public agentService = inject(AgentService);
  public systemService = inject(SystemService);
  private zone = inject(NgZone);
  private destroyRef = inject(DestroyRef);

  // Smartwatch Bench HITL live preview, zoom, pan & fullscreen state
  public benchHitlState = computed<BenchHitlState | null>(() => this.agentService.currentBenchHitl());
  public benchFrameTick = signal<number>(0);
  public isConfirmingBenchStep = signal<boolean>(false);
  public benchActionFeedback = signal<string | null>(null);
  public readonly benchZoomOptions: ReadonlyArray<{ value: 1 | 1.5 | 2 | 3; label: string }> = [
    { value: 1, label: 'Ajustar (Fit)' },
    { value: 1.5, label: '1.5x' },
    { value: 2, label: '2x' },
    { value: 3, label: '3x' },
  ];
  public benchZoomLevel = signal<1 | 1.5 | 2 | 3>(1);
  public benchPanX = signal<number>(0);
  public benchPanY = signal<number>(0);
  public isBenchPanning = signal<boolean>(false);
  public isBenchFullscreenOpen = signal<boolean>(false);
  public isBenchCollapsed = signal<boolean>(false);

  public toggleBenchCollapsed(): void {
    this.isBenchCollapsed.update((v) => !v);
  }
  private benchPanStartX = 0;
  private benchPanStartY = 0;
  private benchPanOriginX = 0;
  private benchPanOriginY = 0;
  private benchPollTimer: ReturnType<typeof setInterval> | null = null;

  public benchPreviewTransform = computed<string>(() => {
    const z = this.benchZoomLevel();
    if (z <= 1) return 'translate(0px, 0px) scale(1)';
    return `translate(${this.benchPanX()}px, ${this.benchPanY()}px) scale(${z})`;
  });

  public benchFrameUrl = computed<string | null>(() => {
    const hitl = this.benchHitlState();
    if (!hitl || !hitl.session_id || !hitl.has_frame) {
      return null;
    }
    const tick = this.benchFrameTick();
    return `/api/bench/runs/${encodeURIComponent(hitl.session_id)}/frame?overlay=true&seq=${hitl.frame_seq}&t=${tick}`;
  });

  public benchPhaseLabel = computed<string>(() => {
    const hitl = this.benchHitlState();
    if (!hitl) return '';
    switch (hitl.phase || hitl.status) {
      case 'waiting_human':
        return 'Aguardando Toque Humano';
      case 'observing':
        return 'Observando Tela';
      case 'completed':
        return 'Concluído';
      case 'cancelled':
        return 'Cancelado';
      case 'failed':
        return 'Falhou';
      default:
        return 'Em Execução';
    }
  });

  // Default right panel width to 1/3 of the screen (or 450px as fallback)
  public rightPanelWidth = signal<number>(
    typeof window !== 'undefined' ? Math.round(window.innerWidth / 3) : 450
  );
  public isDragging = signal<boolean>(false);
  private dragWidthRafId: number | null = null;
  private pendingDragWidth = 0;

  // Floating Command Bar State. taskInput is backed by a signal so computed
  // expressions (isBarExpanded) genuinely track it under OnPush.
  private taskInputSignal = signal<string>('');
  public get taskInput(): string { return this.taskInputSignal(); }
  public set taskInput(value: string) { this.taskInputSignal.set(value); }
  public isSubmitting = signal<boolean>(false);
  public errorMessage = signal<string | null>(null);
  public selectedProfile = signal<'flash' | 'pro'>('flash');

  // Expand States (Signals for 0-latency reactivity)
  public isHoveringCard = signal<boolean>(false);
  public isInputFocused = signal<boolean>(false);

  @ViewChild('dockInput') public dockInputRef?: ElementRef<HTMLTextAreaElement>;

  ngOnInit(): void {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem('artemis_selected_profile');
      if (saved === 'flash' || saved === 'pro') {
        this.selectedProfile.set(saved);
      }
    }

    // The global ⌘K/Ctrl+K shortcut is registered outside the Angular zone so
    // ordinary typing never schedules an extra change-detection pass.
    this.zone.runOutsideAngular(() => {
      window.addEventListener('keydown', this.onGlobalKeyDown);
      this.benchPollTimer = setInterval(() => {
        const hitl = this.benchHitlState();
        if (hitl && (hitl.status === 'running' || hitl.status === 'waiting_human')) {
          this.agentService.fetchBenchRunState(hitl.session_id);
          this.benchFrameTick.update((v) => v + 1);
        }
      }, 1000);
    });
    this.destroyRef.onDestroy(() => {
      window.removeEventListener('keydown', this.onGlobalKeyDown);
      if (this.benchPollTimer !== null) {
        clearInterval(this.benchPollTimer);
        this.benchPollTimer = null;
      }
      this.detachDragListeners();
    });
  }

  /**
   * Set agent architecture profile ('flash' vs 'pro')
   */
  public setProfile(profile: 'flash' | 'pro', event?: MouseEvent): void {
    if (event) {
      event.stopPropagation();
    }
    this.selectedProfile.set(profile);
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem('artemis_selected_profile', profile);
    }
  }

  /**
   * Computed boolean whether the currently viewed task is actively running or paused.
   * Only displays the stop/cancel button when inspecting an active task.
   */
  public isTaskRunning = computed(() => {
    return this.agentService.isCurrentSessionRunning();
  });

  /**
   * Dynamic tooltip and label indicating which task will be stopped
   */
  public stopButtonTitle = computed(() => {
    const session = this.agentService.currentSession();
    if (session?.initial_goal) {
      const truncated = session.initial_goal.length > 45
        ? session.initial_goal.substring(0, 42) + '...'
        : session.initial_goal;
      return `Stop current task: "${truncated}"`;
    }
    const curId = this.agentService.currentSessionId();
    if (curId) {
      return `Stop current task (${curId})`;
    }
    return 'Stop current running task';
  });

  /**
   * Computed boolean whether the command bar should be in its expanded state:
   * - Mouse is hovering directly on the command card
   * - Input textarea is focused
   * - User has entered task text (drafting)
   */
  public isBarExpanded = computed(() => {
    return (
      this.isHoveringCard() ||
      this.isInputFocused() ||
      this.taskInput.trim().length > 0
    );
  });

  /**
   * Focus input handler
   */
  public onInputFocus(): void {
    this.isInputFocused.set(true);
  }

  /**
   * Blur input handler
   */
  public onInputBlur(): void {
    this.isInputFocused.set(false);
  }

  /**
   * Click on the resting capsule or dock card to focus textarea
   */
  public onCardClick(event: MouseEvent): void {
    const target = event.target as HTMLElement;
    // Don't steal focus if clicking action buttons or textarea directly
    if (target.closest('button') || target.tagName.toLowerCase() === 'textarea') {
      return;
    }
    this.focusInput();
  }

  /**
   * Focus textarea programmatically
   */
  public focusInput(): void {
    setTimeout(() => {
      this.dockInputRef?.nativeElement?.focus();
    }, 30);
  }

  /**
   * Clear typed task input
   */
  public clearInput(event?: MouseEvent): void {
    if (event) {
      event.stopPropagation();
    }
    this.taskInput = '';
    if (this.dockInputRef?.nativeElement) {
      this.dockInputRef.nativeElement.style.height = 'auto';
      this.dockInputRef.nativeElement.focus();
    }
  }

  /**
   * Auto-resize textarea as user types multi-line tasks
   */
  public onTextareaInput(event: Event): void {
    const textarea = event.target as HTMLTextAreaElement;
    if (!textarea) return;
    textarea.style.height = 'auto';
    const newHeight = Math.min(Math.max(textarea.scrollHeight, 24), 120);
    textarea.style.height = `${newHeight}px`;
  }

  /**
   * Global keyboard shortcut (⌘K or Ctrl+K) to focus input bar from anywhere
   */
  private onGlobalKeyDown = (event: KeyboardEvent): void => {
    if (event.key === 'Escape' && this.isBenchFullscreenOpen()) {
      this.zone.run(() => this.closeBenchFullscreen());
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      this.focusInput();
    }
  };

  public setBenchZoom(level: 1 | 1.5 | 2 | 3): void {
    this.benchZoomLevel.set(level);
    if (level <= 1) {
      this.benchPanX.set(0);
      this.benchPanY.set(0);
    }
  }

  public resetBenchZoom(): void {
    this.benchZoomLevel.set(1);
    this.benchPanX.set(0);
    this.benchPanY.set(0);
    this.isBenchPanning.set(false);
  }

  public onBenchStagePointerDown(event: PointerEvent): void {
    if (this.benchZoomLevel() <= 1) return;
    event.preventDefault();
    this.isBenchPanning.set(true);
    this.benchPanStartX = event.clientX;
    this.benchPanStartY = event.clientY;
    this.benchPanOriginX = this.benchPanX();
    this.benchPanOriginY = this.benchPanY();
    (event.currentTarget as HTMLElement | null)?.setPointerCapture?.(event.pointerId);
  }

  public onBenchStagePointerMove(event: PointerEvent): void {
    if (!this.isBenchPanning()) return;
    const dx = event.clientX - this.benchPanStartX;
    const dy = event.clientY - this.benchPanStartY;
    const limit = 380 * this.benchZoomLevel();
    this.benchPanX.set(Math.max(-limit, Math.min(limit, this.benchPanOriginX + dx)));
    this.benchPanY.set(Math.max(-limit, Math.min(limit, this.benchPanOriginY + dy)));
  }

  public onBenchStagePointerUp(event: PointerEvent): void {
    if (!this.isBenchPanning()) return;
    this.isBenchPanning.set(false);
    (event.currentTarget as HTMLElement | null)?.releasePointerCapture?.(event.pointerId);
  }

  public openBenchFullscreen(): void {
    this.isBenchFullscreenOpen.set(true);
  }

  public closeBenchFullscreen(): void {
    this.isBenchFullscreenOpen.set(false);
    this.isBenchPanning.set(false);
  }

  /**
   * Handle enter key in floating dock textarea
   */
  public onKeyDown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.submitTask();
    }
  }

  /**
   * Submit a new task instruction
   */
  public submitTask(): void {
    const goal = this.taskInput.trim();
    if (!goal || this.isSubmitting()) {
      return;
    }

    this.isSubmitting.set(true);
    this.errorMessage.set(null);

    if (this.dockInputRef?.nativeElement) {
      this.dockInputRef.nativeElement.blur();
    }
    this.isInputFocused.set(false);

    this.agentService
      .runTask(
        goal,
        this.selectedProfile(),
        undefined,
        undefined,
        undefined,
        this.systemService.executionMode()
      )
      .subscribe({
      next: (res) => {
        this.taskInput = '';
        if (this.dockInputRef?.nativeElement) {
          this.dockInputRef.nativeElement.style.height = 'auto';
        }
        this.isSubmitting.set(false);
        this.agentService.fetchStatus();
      },
      error: (err) => {
        console.error('Failed to submit task:', err);
        this.isSubmitting.set(false);
        this.errorMessage.set(err.error?.detail || 'The runner is busy. Please wait for current task to finish.');
        setTimeout(() => {
          this.errorMessage.set(null);
        }, 5000);
      }
    });
  }

  /**
   * Confirm, skip, or abort a pending Human-in-the-Loop physical action on the smartwatch bench.
   */
  public confirmBenchAction(decision: 'confirm' | 'skip' | 'abort' = 'confirm'): void {
    const hitl = this.benchHitlState();
    if (!hitl || !hitl.session_id || this.isConfirmingBenchStep()) {
      return;
    }
    this.isConfirmingBenchStep.set(true);
    this.benchActionFeedback.set(null);
    const actionId = hitl.pending_action?.action_id || null;
    this.agentService.confirmBenchStep(hitl.session_id, decision, actionId).subscribe({
      next: () => {
        this.isConfirmingBenchStep.set(false);
        this.benchFrameTick.update((v) => v + 1);
        this.benchActionFeedback.set(
          decision === 'confirm'
            ? 'Toque confirmado! Avançando para o próximo passo...'
            : decision === 'skip'
              ? 'Ação pulada.'
              : 'Execução cancelada pelo operador.'
        );
        setTimeout(() => this.benchActionFeedback.set(null), 3000);
      },
      error: (err) => {
        this.isConfirmingBenchStep.set(false);
        this.errorMessage.set(
          err?.error?.detail || 'Não foi possível confirmar o passo da Bancada Smartwatch.'
        );
      }
    });
  }

  /**
   * Stop currently viewed task
   */
  public stopTask(event?: MouseEvent): void {
    if (event) {
      event.stopPropagation();
    }
    if (!this.isTaskRunning()) {
      return;
    }
    const targetSessionId = this.agentService.currentSessionId();
    this.isSubmitting.set(true);
    this.errorMessage.set(null);
    this.agentService.stopTask(targetSessionId, false);
    setTimeout(() => {
      this.isSubmitting.set(false);
    }, 400);
  }

  /**
   * Handle mouse down on resizer bar to start dragging. The move/up listeners
   * are attached only for the duration of the drag and run outside the Angular
   * zone: idle mouse movement over the workspace never triggers change
   * detection, and drag updates are coalesced to one per animation frame.
   */
  public onDragStart(event: MouseEvent): void {
    this.isDragging.set(true);
    event.preventDefault();
    this.zone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.onMouseMove);
      document.addEventListener('mouseup', this.onMouseUp);
    });
  }

  private onMouseMove = (event: MouseEvent): void => {
    if (!this.isDragging()) {
      return;
    }

    const newWidth = window.innerWidth - event.clientX;
    const minWidth = 250;
    const maxWidth = window.innerWidth - 300;

    // Apply boundary limits to prevent panels from shrinking too much
    if (newWidth >= minWidth && newWidth <= maxWidth) {
      this.pendingDragWidth = newWidth;
      if (this.dragWidthRafId === null) {
        this.dragWidthRafId = requestAnimationFrame(() => {
          this.dragWidthRafId = null;
          this.rightPanelWidth.set(this.pendingDragWidth);
        });
      }
    }
  };

  private onMouseUp = (): void => {
    this.isDragging.set(false);
    this.detachDragListeners();
  };

  private detachDragListeners(): void {
    document.removeEventListener('mousemove', this.onMouseMove);
    document.removeEventListener('mouseup', this.onMouseUp);
    if (this.dragWidthRafId !== null) {
      cancelAnimationFrame(this.dragWidthRafId);
      this.dragWidthRafId = null;
    }
  }
}
