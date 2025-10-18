import { Component, ChangeDetectionStrategy, input, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { GlobalModel, SimulationState } from '../../models/federated.model';

@Component({
  selector: 'app-global-model',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './global-model.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GlobalModelComponent {
  globalModel = input.required<GlobalModel>();
  simulationState = input.required<SimulationState>();
  currentRound = input.required<number>();

  latestAccuracy = computed(() => {
    const history = this.globalModel().accuracyHistory;
    return history.length > 0 ? history[history.length - 1] : 0;
  });

  maxHistory = computed(() => {
    // The Y-axis for accuracy should be fixed at 100% (or 1.0)
    return 1;
  });
}
