// Type alias for TFJS, which is not imported as a module.
declare const tf: any;

export type SimulationState = 'idle' | 'local_training' | 'aggregating' | 'distributing' | 'complete';

export type NodeStatus = 'idle' | 'training' | 'sending' | 'receiving' | 'error';

export interface HospitalNode {
  id: number;
  name: string;
  status: NodeStatus;
  localEpochs: number;
  localAccuracy: number;
  accuracyHistory: number[];
  dataSize: number;
  model?: any; // tf.Sequential
  gradientHistory?: { layerName: string, norm: number }[][];
}

export interface GlobalModel {
  accuracyHistory: number[];
}

export interface GradientData {
  layerName: string;
  norm: number;
}

export type ModelWeights = any[]; // This will be tf.Tensor[]
