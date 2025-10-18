import { Injectable, signal, inject, effect, untracked } from '@angular/core';
import { DataService } from './data.service';
import { TensorflowService } from './tensorflow.service';
import { GlobalModel, HospitalNode, SimulationState, GradientData } from '../models/federated.model';

// Type alias for TFJS
declare const tf: any;

const NUM_HOSPITALS = 5;
export const MAX_ROUNDS = 10;
const EPOCHS_PER_ROUND = 2;

@Injectable()
export class FederatedLearningService {
  private dataService = inject(DataService);
  private tfService = inject(TensorflowService);

  // State Signals
  hospitals = signal<HospitalNode[]>([]);
  globalModel = signal<GlobalModel>({ accuracyHistory: [] });
  simulationState = signal<SimulationState>('idle');
  currentRound = signal(0);
  readonly maxRounds = MAX_ROUNDS;
  
  private globalModelInstance: any; // This will hold the tf.Sequential model
  private testData: { xs: any, labels: any };

  constructor() {
    this.testData = this.dataService.getTestData();
    this.resetSimulation();

    // Log state changes for debugging
    effect(() => {
      console.log(`Simulation State: ${this.simulationState()}, Round: ${this.currentRound()}`);
      untracked(() => console.log('Hospitals:', this.hospitals()));
    });
  }

  resetSimulation() {
    this.currentRound.set(0);
    this.simulationState.set('idle');
    this.globalModel.set({ accuracyHistory: [] });

    // Dispose of the old model if it exists
    if (this.globalModelInstance) {
      this.globalModelInstance.dispose();
    }
    this.globalModelInstance = this.tfService.createModel();

    const trainData = untracked(() => this.dataService.getTrainData());
    const initialHospitals: HospitalNode[] = [];
    for (let i = 0; i < NUM_HOSPITALS; i++) {
      const partitionedData = this.dataService.partitionData(trainData, i, NUM_HOSPITALS);
      initialHospitals.push({
        id: i,
        name: i === 0 ? 'Apollo Hospital' : `Hospital ${i + 1}`,
        status: 'idle',
        localEpochs: EPOCHS_PER_ROUND,
        localAccuracy: 0,
        accuracyHistory: [],
        gradientHistory: [],
        dataSize: partitionedData.xs.shape[0],
      });
      // Dispose partitioned data tensors as they are only used for size calculation here
      tf.dispose(partitionedData);
    }
    this.hospitals.set(initialHospitals);
    this.evaluateGlobalModel();
  }

  async runRound() {
    if (this.currentRound() >= MAX_ROUNDS || this.simulationState() !== 'idle') {
      return;
    }
    
    this.currentRound.update(r => r + 1);

    // 1. Distribute model
    this.simulationState.set('distributing');
    this.hospitals.update(nodes => nodes.map(n => ({ ...n, status: 'receiving' })));
    await this.sleep(1000); // Simulate network delay

    // 2. Local Training
    this.simulationState.set('local_training');
    this.hospitals.update(nodes => nodes.map(n => ({ ...n, status: 'training' })));

    const trainData = untracked(() => this.dataService.getTrainData());
    const trainedWeightsPromises = this.hospitals().map(async (hospital) => {
      const localData = this.dataService.partitionData(trainData, hospital.id, NUM_HOSPITALS);
      const localModel = this.tfService.createModel();
      
      const globalWeights = this.tfService.getModelWeights(this.globalModelInstance);
      this.tfService.setModelWeights(localModel, globalWeights);
      tf.dispose(globalWeights);

      let history: {loss: number, accuracy: number};
      let gradients: GradientData[] | null = null;

      if (hospital.id === 0) { // Monitor gradients only for the first hospital
        const result = await this.tfService.trainModelAndGetGradients(localModel, localData.xs, localData.labels, hospital.localEpochs);
        history = result.history;
        gradients = result.gradients;
      } else {
        history = await this.tfService.trainModel(localModel, localData.xs, localData.labels, hospital.localEpochs);
      }
      
      this.hospitals.update(nodes => nodes.map(n => {
        if (n.id === hospital.id) {
          const updatedNode = { 
            ...n, 
            localAccuracy: history.accuracy,
            accuracyHistory: [...n.accuracyHistory, history.accuracy]
          };
          if (gradients) {
            updatedNode.gradientHistory = [...(n.gradientHistory ?? []), gradients];
          }
          return updatedNode;
        }
        return n;
      }));
      
      const weights = this.tfService.getModelWeights(localModel);
      
      localModel.dispose();
      tf.dispose(localData);

      return { weights, dataSize: hospital.dataSize };
    });

    const weightUpdateResults = await Promise.all(trainedWeightsPromises);
    
    // 3. Aggregate weights
    this.simulationState.set('aggregating');
    this.hospitals.update(nodes => nodes.map(n => ({ ...n, status: 'sending' })));
    await this.sleep(1000); // Simulate network delay

    const allWeights = weightUpdateResults.map(r => r.weights);
    const dataSizes = weightUpdateResults.map(r => r.dataSize);
    const newGlobalWeights = this.tfService.averageWeights(allWeights, dataSizes);
    
    const oldWeights = this.tfService.getModelWeights(this.globalModelInstance);
    this.tfService.setModelWeights(this.globalModelInstance, newGlobalWeights);
    tf.dispose(oldWeights);
    tf.dispose(newGlobalWeights);
    
    // 4. Evaluate new global model
    this.evaluateGlobalModel();

    // 5. Conclude round
    this.hospitals.update(nodes => nodes.map(n => ({ ...n, status: 'idle', localAccuracy: 0 })));
    if (this.currentRound() >= MAX_ROUNDS) {
      this.simulationState.set('complete');
    } else {
      this.simulationState.set('idle');
    }
  }

  private evaluateGlobalModel() {
    const accuracy = this.tfService.evaluateModel(this.globalModelInstance, this.testData.xs, this.testData.labels);
    this.globalModel.update(m => ({
      accuracyHistory: [...m.accuracyHistory, accuracy]
    }));
    console.log(`Global model accuracy: ${accuracy.toFixed(4)}`);
  }

  private sleep(ms: number) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
}
