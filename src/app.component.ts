import { Component, ChangeDetectionStrategy, inject, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FederatedLearningService } from './services/federated-learning.service';
import { HospitalNodeComponent } from './components/hospital-node/hospital-node.component';
import { GlobalModelComponent } from './components/global-model/global-model.component';
import { SimulationState } from './models/federated.model';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, HospitalNodeComponent, GlobalModelComponent],
  templateUrl: './app.component.html',
  styleUrls: [],
  changeDetection: ChangeDetectionStrategy.OnPush,
  providers: [FederatedLearningService],
})
export class AppComponent {
  flService = inject(FederatedLearningService);

  hospitalLayouts = computed(() => {
    const hospitals = this.flService.hospitals();
    const total = hospitals.length;
    if (total === 0) return [];

    const radius = 350; // pixels

    return hospitals.map((_, index) => {
      const angle = (index / total) * 2 * Math.PI;

      // Position style for the hospital node
      const x = Math.round(radius * Math.cos(angle));
      const y = Math.round(radius * Math.sin(angle));
      const positionStyle = { 'transform': `translate(calc(-50% + ${x}px), calc(-50% + ${y}px))` };
      
      // Rotation style for the line container
      const rotation = (angle * 180) / Math.PI;
      const lineContainerStyle = { 'transform': `rotate(${rotation}deg)` };

      return { positionStyle, lineContainerStyle };
    });
  });

  startSimulation() {
    if (this.flService.simulationState() === 'complete' || this.flService.currentRound() >= this.flService.maxRounds) {
      this.flService.resetSimulation();
    }
    this.flService.runRound();
  }
  
  getLineStyle(state: SimulationState): string {
    const baseStyle = 'absolute top-0 left-0 h-1 bg-gradient-to-r from-cyan-500 to-teal-400 rounded-full transition-all duration-1000 ease-in-out';
    
    // Animate line out towards hospital
    if (state === 'local_training' || state === 'aggregating') {
      return `${baseStyle} w-full`;
    }
    
    // Animate line back towards center
    if (state === 'distributing') {
      // This is tricky. A better UX is to have the line appear from the center again.
      // So, let's keep it simple: line appears for training/aggregating, disappears otherwise.
      return `${baseStyle} w-0`;
    }

    return `${baseStyle} w-0`;
  }
}