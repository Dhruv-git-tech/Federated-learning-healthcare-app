import '@angular/compiler';
import { bootstrapApplication } from '@angular/platform-browser';
import { provideHttpClient } from '@angular/common/http';
import { provideZonelessChangeDetection } from '@angular/core';
import { AppComponent } from './src/app.component';
import { DataService } from './src/services/data.service';
import { TensorflowService } from './src/services/tensorflow.service';

// Type alias for TFJS, which is loaded via a script tag.
declare const tf: any;

// Force TensorFlow.js to use the CPU backend before the application starts.
// This is a crucial step to prevent WebGL errors in environments where it's
// not supported, ensuring maximum compatibility. The application bootstrapping
// is nested inside the .then() to guarantee the backend is set before any
// TensorFlow operations are attempted by services like DataService.
tf.setBackend('cpu').then(() => {
  console.log('TensorFlow.js backend successfully set to CPU.');

  bootstrapApplication(AppComponent, {
    providers: [
      provideZonelessChangeDetection(),
      provideHttpClient(),
      DataService,
      TensorflowService
    ]
  }).catch(err => console.error(err));

}).catch((err: any) => {
  console.error('Error setting TensorFlow.js backend:', err);
});


// AI Studio always uses an `index.tsx` file for all project types.