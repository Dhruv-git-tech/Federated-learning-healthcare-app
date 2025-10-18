import { Injectable } from '@angular/core';

// Type alias for TFJS
declare const tf: any;

const IMAGE_WIDTH = 28;
const IMAGE_HEIGHT = 28;
const IMAGE_CHANNELS = 1;
const NUM_CLASSES = 10;

// Total number of synthetic data points to generate
const TOTAL_SAMPLES = 4000; 
const TEST_SAMPLES = 800;

@Injectable({ providedIn: 'root' })
export class DataService {

  private trainData: { xs: any, labels: any };
  private testData: { xs: any, labels: any };

  constructor() {
    // Generate synthetic data once and hold it in memory
    [this.trainData, this.testData] = tf.tidy(() => {
      const { xs, labels } = this.generateSyntheticData(TOTAL_SAMPLES);
      const trainSize = TOTAL_SAMPLES - TEST_SAMPLES;
      
      const trainXs = xs.slice([0, 0, 0, 0], [trainSize, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS]);
      const testXs = xs.slice([trainSize, 0, 0, 0], [TEST_SAMPLES, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS]);
      const trainLabels = labels.slice([0, 0], [trainSize, NUM_CLASSES]);
      const testLabels = labels.slice([trainSize, 0], [TEST_SAMPLES, NUM_CLASSES]);
      
      return [
        { xs: trainXs, labels: trainLabels },
        { xs: testXs, labels: testLabels }
      ];
    });
  }

  getTrainData() {
    return this.trainData;
  }

  getTestData() {
    return this.testData;
  }

  partitionData(data: { xs: any, labels: any }, partitionIndex: number, numPartitions: number) {
    return tf.tidy(() => {
      const { xs, labels } = data;
      const numSamples = xs.shape[0];
      const samplesPerPartition = Math.floor(numSamples / numPartitions);

      const start = partitionIndex * samplesPerPartition;
      let end = start + samplesPerPartition;

      // Ensure the last partition gets the remainder
      if (partitionIndex === numPartitions - 1) {
        end = numSamples;
      }
      
      const partitionXs = xs.slice([start, 0, 0, 0], [end - start, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS]);
      const partitionLabels = labels.slice([start, 0], [end - start, NUM_CLASSES]);

      return { xs: partitionXs, labels: partitionLabels };
    });
  }

  /**
   * Generates synthetic image-like data.
   * In a real app, this would be replaced with actual data loading.
   */
  private generateSyntheticData(numSamples: number) {
    return tf.tidy(() => {
      const xs = tf.randomNormal([numSamples, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS]);
      const labels = tf.randomUniform([numSamples], 0, NUM_CLASSES, 'int32');
      const oneHotLabels = tf.oneHot(labels, NUM_CLASSES);
      return { xs, labels: oneHotLabels };
    });
  }
}
