import { Injectable } from '@angular/core';
import { GradientData } from '../models/federated.model';

// Type alias for TFJS
declare const tf: any;

@Injectable({ providedIn: 'root' })
export class TensorflowService {

  createModel() {
    return tf.tidy(() => {
      const model = tf.sequential();

      model.add(tf.layers.conv2d({
        inputShape: [28, 28, 1],
        kernelSize: 5,
        filters: 8,
        activation: 'relu',
        name: 'conv1' // Naming layers for clearer gradient display
      }));
      model.add(tf.layers.maxPooling2d({ poolSize: [2, 2], name: 'pool1' }));
      model.add(tf.layers.conv2d({
        kernelSize: 5,
        filters: 16,
        activation: 'relu',
        name: 'conv2'
      }));
      model.add(tf.layers.maxPooling2d({ poolSize: [2, 2], name: 'pool2' }));
      model.add(tf.layers.flatten({name: 'flat1'}));
      model.add(tf.layers.dense({
        units: 10,
        activation: 'softmax',
        name: 'dense1'
      }));

      this.compileModel(model);
      return model;
    });
  }

  compileModel(model: any) {
    model.compile({
      optimizer: tf.train.adam(),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });
  }

  async trainModel(model: any, xs: any, labels: any, epochs: number): Promise<{loss: number, accuracy: number}> {
    const history = await model.fit(xs, labels, {
      epochs: epochs,
      batchSize: 32,
      validationSplit: 0.1,
      shuffle: true,
      verbose: 0,
    });
    
    const lastEpoch = history.history.acc.length - 1;
    return {
      loss: history.history.loss[lastEpoch],
      accuracy: history.history.acc[lastEpoch]
    };
  }

  async trainModelAndGetGradients(model: any, xs: any, labels: any, epochs: number): Promise<{history: {loss: number, accuracy: number}, gradients: GradientData[]}> {
    // First, train the model as usual.
    const history = await this.trainModel(model, xs, labels, epochs);

    // Now, calculate gradients based on the trained model state.
    const gradients = tf.tidy(() => {
      // Define a function that computes the loss.
      // tf.variableGrads will find the gradients of the model's trainable variables
      // with respect to the scalar value returned by this function.
      const lossFunction = () => tf.tidy(() => {
        const predictions = model.predict(xs);
        // We use the same loss function the model was compiled with.
        // .mean() is called to convert the loss per-sample to a single scalar value.
        return tf.metrics.categoricalCrossentropy(labels, predictions).mean();
      });

      // Calculate the gradients.
      const { grads } = tf.variableGrads(lossFunction);
      
      const gradientData: GradientData[] = [];
      // Iterate through the model layers to extract gradient norms.
      for(const layer of model.layers) {
        // We only care about layers that have weights (e.g., conv, dense).
        if (layer.weights.length > 0) {
          // A layer can have multiple weights (e.g., kernel and bias).
          // We'll get the gradient for the primary weight (the kernel).
          const weight = layer.weights[0];
          const gradient = grads[weight.name];

          if (gradient) {
             // Calculate the L2 norm of the gradient tensor to get a single value.
             const norm = tf.norm(gradient).dataSync()[0];
             gradientData.push({ layerName: layer.name, norm });
          }
        }
      }
      return gradientData;
    });
    
    return { history, gradients };
  }
  
  evaluateModel(model: any, xs: any, labels: any): number {
    return tf.tidy(() => {
        const result = model.evaluate(xs, labels, {verbose: 0});
        // result can be a single tensor or an array of tensors
        const accuracyTensor = Array.isArray(result) ? result[1] : result;
        const accuracy = accuracyTensor.dataSync()[0]; 
        return accuracy;
    });
  }

  getModelWeights(model: any): any[] {
    // Clone weights to prevent modification of the original model's weights
    return model.getWeights().map((tensor: any) => tensor.clone());
  }

  setModelWeights(model: any, weights: any[]) {
    const clonedWeights = weights.map(w => w.clone());
    model.setWeights(clonedWeights);
    clonedWeights.forEach(w => w.dispose());
  }

  averageWeights(allWeights: any[][], dataSizes: number[]): any[] {
    return tf.tidy(() => {
      const totalDataSize = dataSizes.reduce((a, b) => a, 0);

      const averagedWeights = allWeights[0].map((layerWeights, layerIndex) => {
        
        let newLayerWeights = tf.tidy(() => layerWeights.mul(dataSizes[0] / totalDataSize));

        for (let i = 1; i < allWeights.length; i++) {
          const weightedLayer = tf.tidy(() => allWeights[i][layerIndex].mul(dataSizes[i] / totalDataSize));
          const oldLayerWeights = newLayerWeights;
          newLayerWeights = newLayerWeights.add(weightedLayer);
          
          oldLayerWeights.dispose();
          weightedLayer.dispose();
        }
        
        return newLayerWeights;
      });

      // Dispose the incoming cloned weight tensors
      allWeights.forEach(weights => weights.forEach(w => w.dispose()));

      return averagedWeights;
    });
  }
}