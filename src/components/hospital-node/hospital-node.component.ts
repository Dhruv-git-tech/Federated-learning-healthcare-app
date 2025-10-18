import { Component, ChangeDetectionStrategy, input, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HospitalNode, SimulationState } from '../../models/federated.model';

@Component({
  selector: 'app-hospital-node',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './hospital-node.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HospitalNodeComponent {
  hospitalNode = input.required<HospitalNode>();
  simulationState = input.required<SimulationState>();

  isWorking = computed(() => {
    const status = this.hospitalNode().status;
    return status === 'training' || status === 'sending' || status === 'receiving';
  });

  latestGradients = computed(() => {
    const history = this.hospitalNode().gradientHistory;
    if (!history || history.length === 0) return [];
    return history[history.length - 1];
  });
  
  maxGradientNorm = computed(() => {
    const gradients = this.latestGradients();
    if (gradients.length === 0) return 1;
    return Math.max(...gradients.map(g => g.norm), 1);
  });

  maxHistory = computed(() => {
    return 1; // Fixed 100% Y-axis for accuracy
  });
}
