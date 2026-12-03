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

import { Component, ChangeDetectionStrategy, DestroyRef, computed, inject, OnInit } from '@angular/core';
import { RouterLink, RouterLinkActive } from '@angular/router';

import { SystemService } from '../../services/system.service';

@Component({
  selector: 'app-nav-switcher',
  standalone: true,
  imports: [RouterLink, RouterLinkActive],
  template: `
    <nav class="floating-nav-switcher" aria-label="Main Navigation">
      <a
        routerLink="/"
        routerLinkActive="active"
        [routerLinkActiveOptions]="{exact: true}"
        class="nav-tab-btn"
        title="Return to Home Launcher to start a new task"
      >
        <span class="material-symbols-outlined tab-icon">add_task</span>
        <span class="tab-label">New / Home</span>
      </a>
      <a
        routerLink="/workspace"
        routerLinkActive="active"
        class="nav-tab-btn"
        title="Open Workspace"
      >
        <span class="material-symbols-outlined tab-icon">space_dashboard</span>
        <span class="tab-label">Workspace</span>
      </a>
      @if (gpuQueueBadge(); as badge) {
        <span
          class="gpu-queue-pill"
          [class.is-free]="badge.tone === 'free'"
          [class.is-busy]="badge.tone === 'busy'"
          [class.is-offline]="badge.tone === 'offline'"
          [title]="badge.tooltip"
          role="status"
          aria-live="polite"
        >
          <span class="gpu-queue-dot"></span>
          <span class="gpu-queue-label">{{ badge.label }}</span>
        </span>
      }
    </nav>
  `,
  changeDetection: ChangeDetectionStrategy.Eager,
  styleUrls: ['./nav-switcher.component.scss']
})
export class NavSwitcherComponent implements OnInit {
  private readonly systemService = inject(SystemService);
  private readonly destroyRef = inject(DestroyRef);
  private pollTimer: ReturnType<typeof setInterval> | null = null;

  public readonly gpuQueueBadge = computed(() => {
    const status = this.systemService.gpuQueueStatus();
    if (!status || !status.configured) {
      return null;
    }
    if (!status.available) {
      return {
        tone: 'offline' as const,
        label: 'GPU Queue Offline',
        tooltip: status.error || 'Configured GPU queue service is unreachable.'
      };
    }
    if (!status.busy) {
      return {
        tone: 'free' as const,
        label: 'GPU Ready',
        tooltip: 'Shared GPU is available with no tasks ahead.'
      };
    }
    const queueLabel = status.waiting_count > 0
      ? `GPU Queue: ${status.queue_size}`
      : 'GPU Busy (1)';
    const queueTooltip = status.waiting_count > 0
      ? `Shared GPU busy — ${status.active_count} running, ${status.waiting_count} waiting (anonymous count only).`
      : `Shared GPU busy — ${status.active_count} task running (anonymous count only).`;
    return {
      tone: 'busy' as const,
      label: queueLabel,
      tooltip: queueTooltip
    };
  });

  public ngOnInit(): void {
    this.refreshGpuQueueStatus(true);
    this.destroyRef.onDestroy(() => {
      if (this.pollTimer !== null) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
    });
  }

  private refreshGpuQueueStatus(schedulePolling: boolean): void {
    this.systemService.fetchGpuQueueStatus().subscribe({
      next: (status) => {
        if (schedulePolling && status.configured && this.pollTimer === null) {
          this.pollTimer = setInterval(() => this.refreshGpuQueueStatus(false), 5000);
        }
      },
      error: () => {
        // Ignore transient UI polling errors when backend is starting up.
      }
    });
  }
}
