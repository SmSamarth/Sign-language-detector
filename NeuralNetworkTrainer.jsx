import { useState, useRef } from "react";
import * as tf from "@tensorflow/tfjs";

function NeuralNetworkTrainer() {
  const [trainingData, setTrainingData] = useState(null);
  const [model, setModel] = useState(null);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [trainingLogs, setTrainingLogs] = useState([]);
  const [accuracy, setAccuracy] = useState(0);
  const [status, setStatus] = useState("Upload training data to begin");
  const [labelMap, setLabelMap] = useState({});
  
  const fileInputRef = useRef(null);

  // Load training data
  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const data = JSON.parse(e.target.result);
          setTrainingData(data);
          setStatus(`✅ Loaded ${data.length} samples! Click "Train Neural Network" to start.`);
          addLog(`Loaded ${data.length} training samples`);
          
          // Create label map
          const uniqueLetters = [...new Set(data.map(d => d.letter))].sort();
          const map = {};
          uniqueLetters.forEach((letter, index) => {
            map[letter] = index;
          });
          setLabelMap(map);
          addLog(`Found ${uniqueLetters.length} unique letters: ${uniqueLetters.join(', ')}`);
        } catch (error) {
          console.error("Error parsing training data:", error);
          setStatus("❌ Error loading training data");
          addLog(`ERROR: ${error.message}`);
        }
      };
      reader.readAsText(file);
    }
  };

  // Add log message
  const addLog = (message) => {
    const timestamp = new Date().toLocaleTimeString();
    setTrainingLogs(prev => [...prev, `[${timestamp}] ${message}`]);
  };

  // Normalize keypoints
  const normalizeKeypoints = (keypoints) => {
    // Flatten and normalize to 0-1 range
    const flat = keypoints.flat();
    
    // Find min and max for normalization
    const min = Math.min(...flat);
    const max = Math.max(...flat);
    const range = max - min;
    
    if (range === 0) return flat;
    
    return flat.map(val => (val - min) / range);
  };

  // Prepare data for training
  const prepareData = () => {
    if (!trainingData || trainingData.length === 0) return null;

    addLog("Preparing training data...");

    // Extract features (keypoints) and labels
    const features = [];
    const labels = [];

    trainingData.forEach(sample => {
      const normalized = normalizeKeypoints(sample.keypoints);
      features.push(normalized);
      labels.push(labelMap[sample.letter]);
    });

    // Convert to tensors
    const xs = tf.tensor2d(features);
    const ys = tf.tensor1d(labels, 'int32');
    
    // One-hot encode labels
    const numClasses = Object.keys(labelMap).length;
    const yOneHot = tf.oneHot(ys, numClasses);
    
    addLog(`Features shape: ${xs.shape}`);
    addLog(`Labels shape: ${yOneHot.shape}`);
    addLog(`Number of classes: ${numClasses}`);

    // Clean up intermediate tensors
    ys.dispose();

    return { xs, ys: yOneHot, numClasses };
  };

  // Build neural network model
  const buildModel = (inputSize, numClasses) => {
    addLog("Building neural network...");

    const model = tf.sequential({
      layers: [
        // Input layer
        tf.layers.dense({
          inputShape: [inputSize],
          units: 128,
          activation: 'relu',
          kernelInitializer: 'heNormal'
        }),
        tf.layers.dropout({ rate: 0.3 }),
        
        // Hidden layer 1
        tf.layers.dense({
          units: 64,
          activation: 'relu',
          kernelInitializer: 'heNormal'
        }),
        tf.layers.dropout({ rate: 0.3 }),
        
        // Hidden layer 2
        tf.layers.dense({
          units: 32,
          activation: 'relu',
          kernelInitializer: 'heNormal'
        }),
        
        // Output layer
        tf.layers.dense({
          units: numClasses,
          activation: 'softmax'
        })
      ]
    });

    // Compile model
    model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });

    addLog("✅ Model built successfully");
    addLog(`Architecture: 128 → 64 → 32 → ${numClasses}`);

    return model;
  };

  // Train the model
  const trainModel = async () => {
    if (!trainingData) {
      setStatus("❌ Please upload training data first!");
      return;
    }

    setIsTraining(true);
    setStatus("🚀 Training neural network...");
    setTrainingProgress(0);
    addLog("=== TRAINING STARTED ===");

    try {
      // Prepare data
      const { xs, ys, numClasses } = prepareData();
      
      // Build model
      const inputSize = xs.shape[1]; // 63 (21 keypoints × 3 coordinates)
      const model = buildModel(inputSize, numClasses);

      // Training configuration
      const epochs = 100;
      const batchSize = 32;
      const validationSplit = 0.2;

      addLog(`Training for ${epochs} epochs with batch size ${batchSize}`);
      addLog(`Using ${validationSplit * 100}% of data for validation`);

      // Train
      const history = await model.fit(xs, ys, {
        epochs: epochs,
        batchSize: batchSize,
        validationSplit: validationSplit,
        shuffle: true,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            const progress = ((epoch + 1) / epochs) * 100;
            setTrainingProgress(progress);
            
            const trainAcc = (logs.acc * 100).toFixed(2);
            const valAcc = (logs.val_acc * 100).toFixed(2);
            setAccuracy(parseFloat(valAcc));
            
            if ((epoch + 1) % 10 === 0 || epoch === 0) {
              addLog(`Epoch ${epoch + 1}/${epochs} - Train Acc: ${trainAcc}% | Val Acc: ${valAcc}%`);
            }
          },
          onTrainEnd: () => {
            addLog("=== TRAINING COMPLETED ===");
          }
        }
      });

      // Final accuracy
      const finalAccuracy = (history.history.val_acc[history.history.val_acc.length - 1] * 100).toFixed(2);
      setAccuracy(parseFloat(finalAccuracy));
      addLog(`✅ Final Validation Accuracy: ${finalAccuracy}%`);

      // Save model
      setModel(model);
      setStatus(`✅ Training complete! Accuracy: ${finalAccuracy}%`);

      // Clean up tensors
      xs.dispose();
      ys.dispose();

    } catch (error) {
      console.error("Training error:", error);
      setStatus("❌ Training failed: " + error.message);
      addLog(`ERROR: ${error.message}`);
    } finally {
      setIsTraining(false);
    }
  };

  // Save model to downloads
  const saveModel = async () => {
    if (!model) {
      setStatus("❌ No model to save! Train a model first.");
      return;
    }

    try {
      addLog("Saving model...");
      setStatus("💾 Saving model...");

      // Save to downloads
      await model.save('downloads://sign-language-model');
      
      // Also save label map
      const labelMapBlob = new Blob(
        [JSON.stringify(labelMap, null, 2)],
        { type: 'application/json' }
      );
      const url = URL.createObjectURL(labelMapBlob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'label-map.json';
      a.click();
      URL.revokeObjectURL(url);

      setStatus("✅ Model saved to downloads!");
      addLog("✅ Model and label map saved successfully");
      addLog("Files downloaded: model.json, weights.bin, label-map.json");
    } catch (error) {
      console.error("Save error:", error);
      setStatus("❌ Error saving model");
      addLog(`ERROR: ${error.message}`);
    }
  };

  return (
    <div style={{ padding: "20px", maxWidth: "1200px", margin: "0 auto" }}>
      <h1>🧠 Neural Network Trainer</h1>

      {/* Instructions */}
      <div style={{
        backgroundColor: "#e7f3ff",
        padding: "20px",
        borderRadius: "10px",
        marginBottom: "20px",
        border: "2px solid #007bff"
      }}>
        <h3>📚 Training Steps:</h3>
        <ol>
          <li>Upload your <code>training-data.json</code> file</li>
          <li>Click "Train Neural Network" (takes 2-5 minutes)</li>
          <li>Wait for training to complete</li>
          <li>Click "Save Model" to download the trained model</li>
          <li>Use the saved model in the Recognition tab!</li>
        </ol>
      </div>

      {/* Status */}
      <div style={{
        padding: "15px",
        backgroundColor: isTraining ? "#fff3cd" : (model ? "#d4edda" : "#f8d7da"),
        border: `3px solid ${isTraining ? "#ffc107" : (model ? "#28a745" : "#dc3545")}`,
        borderRadius: "8px",
        marginBottom: "20px",
        fontWeight: "bold",
        fontSize: "18px"
      }}>
        {status}
      </div>

      {/* File Upload */}
      <div style={{ marginBottom: "20px" }}>
        <label style={{ fontSize: "18px", marginRight: "10px", fontWeight: "bold" }}>
          📂 Training Data:
        </label>
        <input
          ref={fileInputRef}
          type="file"
          accept=".json"
          onChange={handleFileUpload}
          disabled={isTraining}
          style={{ fontSize: "16px", padding: "8px" }}
        />
        {trainingData && (
          <span style={{ marginLeft: "15px", color: "green", fontWeight: "bold" }}>
            ✓ {trainingData.length} samples | {Object.keys(labelMap).length} letters
          </span>
        )}
      </div>

      {/* Training Controls */}
      <div style={{ marginBottom: "20px", display: "flex", gap: "15px" }}>
        <button
          onClick={trainModel}
          disabled={!trainingData || isTraining}
          style={{
            fontSize: "20px",
            padding: "15px 30px",
            backgroundColor: (!trainingData || isTraining) ? "#ccc" : "#28a745",
            color: "white",
            border: "none",
            borderRadius: "8px",
            cursor: (!trainingData || isTraining) ? "not-allowed" : "pointer",
            fontWeight: "bold"
          }}
        >
          {isTraining ? "🔄 Training..." : "🚀 Train Neural Network"}
        </button>

        <button
          onClick={saveModel}
          disabled={!model || isTraining}
          style={{
            fontSize: "20px",
            padding: "15px 30px",
            backgroundColor: (!model || isTraining) ? "#ccc" : "#007bff",
            color: "white",
            border: "none",
            borderRadius: "8px",
            cursor: (!model || isTraining) ? "not-allowed" : "pointer",
            fontWeight: "bold"
          }}
        >
          💾 Save Model
        </button>
      </div>

      {/* Training Progress */}
      {isTraining && (
        <div style={{
          backgroundColor: "#f8f9fa",
          padding: "20px",
          borderRadius: "10px",
          marginBottom: "20px",
          border: "2px solid #007bff"
        }}>
          <h3>Training Progress:</h3>
          <div style={{
            width: "100%",
            backgroundColor: "#e0e0e0",
            borderRadius: "10px",
            overflow: "hidden",
            marginBottom: "15px"
          }}>
            <div style={{
              width: `${trainingProgress}%`,
              backgroundColor: "#28a745",
              height: "40px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "white",
              fontWeight: "bold",
              fontSize: "18px",
              transition: "width 0.3s"
            }}>
              {trainingProgress.toFixed(0)}%
            </div>
          </div>
          <div style={{ fontSize: "20px", fontWeight: "bold" }}>
            Current Accuracy: {accuracy.toFixed(2)}%
          </div>
        </div>
      )}

      {/* Model Info */}
      {model && !isTraining && (
        <div style={{
          backgroundColor: "#d4edda",
          padding: "20px",
          borderRadius: "10px",
          marginBottom: "20px",
          border: "3px solid #28a745"
        }}>
          <h3>✅ Model Trained Successfully!</h3>
          <div style={{ fontSize: "18px", marginBottom: "10px" }}>
            <strong>Final Accuracy:</strong> {accuracy.toFixed(2)}%
          </div>
          <div style={{ fontSize: "16px", marginBottom: "10px" }}>
            <strong>Classes:</strong> {Object.keys(labelMap).length} letters
          </div>
          <div style={{ fontSize: "16px" }}>
            <strong>Architecture:</strong> Neural Network (128 → 64 → 32 → {Object.keys(labelMap).length})
          </div>
        </div>
      )}

      {/* Training Logs */}
      <div style={{
        backgroundColor: "#000",
        color: "#0f0",
        padding: "20px",
        borderRadius: "10px",
        fontFamily: "monospace",
        fontSize: "14px",
        maxHeight: "400px",
        overflowY: "auto"
      }}>
        <h3 style={{ color: "#0f0", marginTop: 0 }}>📋 Training Logs:</h3>
        {trainingLogs.length === 0 ? (
          <div>No logs yet...</div>
        ) : (
          trainingLogs.map((log, index) => (
            <div key={index}>{log}</div>
          ))
        )}
      </div>

      {/* Info */}
      <div style={{
        backgroundColor: "#fff3cd",
        padding: "20px",
        borderRadius: "10px",
        marginTop: "20px",
        border: "2px solid #ffc107"
      }}>
        <h3>ℹ️ What happens during training:</h3>
        <ul>
          <li><strong>Data normalization:</strong> Scales your keypoints to 0-1 range</li>
          <li><strong>Network architecture:</strong> 4 layers (128, 64, 32, output neurons)</li>
          <li><strong>Training:</strong> 100 epochs with 20% validation split</li>
          <li><strong>Dropout:</strong> 30% dropout to prevent overfitting</li>
          <li><strong>Optimizer:</strong> Adam with learning rate 0.001</li>
          <li><strong>Time:</strong> Typically 2-5 minutes depending on data size</li>
        </ul>
      </div>
    </div>
  );
}

export default NeuralNetworkTrainer;