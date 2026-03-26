import { useState, useRef, useEffect } from "react";
import Webcam from "react-webcam";
import * as handpose from "@tensorflow-models/handpose";
import "@tensorflow/tfjs";

function DataCollection() {
  const [model, setModel] = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [currentLetter, setCurrentLetter] = useState("A");
  const [sampleCount, setSampleCount] = useState({});
  const [status, setStatus] = useState("Loading model...");
  const [isDetecting, setIsDetecting] = useState(false);
  const [lastHandDetected, setLastHandDetected] = useState(null);
  
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const detectionIntervalRef = useRef(null);

  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

  // Load handpose model
  useEffect(() => {
    const loadModel = async () => {
      try {
        console.log("Loading handpose model...");
        setStatus("Loading hand tracking model...");
        const loadedModel = await handpose.load();
        console.log("Model loaded successfully!");
        setModel(loadedModel);
        setIsModelLoading(false);
        setStatus("Model loaded! Click 'Start Detection' to begin.");
      } catch (error) {
        console.error("Error loading model:", error);
        setStatus("Error loading model. Please refresh the page.");
      }
    };

    loadModel();
  }, []);

  // Start/Stop detection
  const toggleDetection = () => {
    setIsDetecting(!isDetecting);
    if (!isDetecting) {
      setStatus("Detection started. Show your hand and click 'Capture Sample'.");
    } else {
      setStatus("Detection stopped.");
    }
  };

  // Continuous hand detection for visualization
  useEffect(() => {
    const detectHand = async () => {
      if (!model || !webcamRef.current || !webcamRef.current.video || !isDetecting) {
        return;
      }

      const video = webcamRef.current.video;
      if (video.readyState !== 4) return;

      try {
        const predictions = await model.estimateHands(video);

        if (predictions.length > 0) {
          const hand = predictions[0];
          setLastHandDetected(hand.landmarks);
          drawHand(hand.landmarks);
        } else {
          setLastHandDetected(null);
          const canvas = canvasRef.current;
          if (canvas) {
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      } catch (error) {
        console.error("Detection error:", error);
      }
    };

    if (isDetecting && !isModelLoading) {
      detectionIntervalRef.current = setInterval(detectHand, 100);
    }

    return () => {
      if (detectionIntervalRef.current) {
        clearInterval(detectionIntervalRef.current);
      }
    };
  }, [model, isDetecting, isModelLoading]);

  // Capture hand landmarks
  const captureHandLandmarks = async () => {
    if (!model || !webcamRef.current || !webcamRef.current.video) {
      setStatus("Model or camera not ready!");
      return;
    }

    const video = webcamRef.current.video;
    if (video.readyState !== 4) {
      setStatus("Camera not ready!");
      return;
    }

    try {
      setStatus("Capturing...");
      const predictions = await model.estimateHands(video);

      if (predictions.length > 0) {
        const hand = predictions[0];
        const landmarks = hand.landmarks;

        // Send to backend
        try {
          const response = await fetch("http://localhost:5000/api/save-keypoints", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              letter: currentLetter,
              keypoints: landmarks,
            }),
          });

          if (response.ok) {
            const data = await response.json();
            setSampleCount((prev) => ({
              ...prev,
              [currentLetter]: (prev[currentLetter] || 0) + 1,
            }));
            setStatus(`✅ Captured sample for "${currentLetter}" - Total: ${(sampleCount[currentLetter] || 0) + 1}`);
            
            // Flash effect
            const canvas = canvasRef.current;
            if (canvas) {
              const ctx = canvas.getContext("2d");
              ctx.fillStyle = "rgba(0, 255, 0, 0.3)";
              ctx.fillRect(0, 0, canvas.width, canvas.height);
              setTimeout(() => drawHand(landmarks), 100);
            }
          } else {
            setStatus("❌ Error saving to backend. Is server running?");
          }
        } catch (error) {
          console.error("Error saving keypoints:", error);
          setStatus("❌ Error: Backend not responding. Start server on port 5000.");
        }
      } else {
        setStatus("❌ No hand detected! Show your hand clearly.");
      }
    } catch (error) {
      console.error("Capture error:", error);
      setStatus("❌ Error during capture: " + error.message);
    }
  };

  // Draw hand landmarks on canvas
  const drawHand = (landmarks) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const video = webcamRef.current.video;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw landmarks
    landmarks.forEach(([x, y], index) => {
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.fillStyle = index === 0 ? "yellow" : "red";
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.stroke();
    });

    // Draw connections
    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8], // Index
      [0, 9], [9, 10], [10, 11], [11, 12], // Middle
      [0, 13], [13, 14], [14, 15], [15, 16], // Ring
      [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
    ];

    ctx.strokeStyle = "lime";
    ctx.lineWidth = 3;

    connections.forEach(([start, end]) => {
      ctx.beginPath();
      ctx.moveTo(landmarks[start][0], landmarks[start][1]);
      ctx.lineTo(landmarks[end][0], landmarks[end][1]);
      ctx.stroke();
    });
  };

  // Download training data
  const downloadTrainingData = async () => {
    try {
      const response = await fetch("http://localhost:5000/api/download-training-data");
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "training-data.json";
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
      setStatus("✅ Training data downloaded!");
    } catch (error) {
      console.error("Error downloading data:", error);
      setStatus("❌ Error downloading data. Is the backend running?");
    }
  };

  return (
    <div style={{ padding: "20px", maxWidth: "1200px", margin: "0 auto" }}>
      <h1>Sign Language Data Collection</h1>

      {/* Instructions */}
      <div style={{ 
        backgroundColor: "#f0f0f0", 
        padding: "15px", 
        borderRadius: "8px",
        marginBottom: "20px" 
      }}>
        <h3>Instructions:</h3>
        <ol>
          <li>Click "Start Detection" to enable hand tracking</li>
          <li>Select a letter from the dropdown below</li>
          <li>Make the corresponding sign language gesture</li>
          <li>Click "Capture Sample" when you see the green skeleton on your hand</li>
          <li>Collect at least 50-100 samples per letter for good accuracy</li>
          <li>Download the training data when finished</li>
        </ol>
      </div>

      {/* Status */}
      <div style={{
        padding: "10px",
        backgroundColor: isModelLoading ? "#fff3cd" : (lastHandDetected ? "#d4edda" : "#f8d7da"),
        borderRadius: "5px",
        marginBottom: "20px",
        fontWeight: "bold",
        border: `2px solid ${lastHandDetected ? "#28a745" : "#dc3545"}`
      }}>
        Status: {status}
        {lastHandDetected && " | ✅ Hand detected!"}
      </div>

      {/* Controls */}
      <div style={{ marginBottom: "20px", display: "flex", gap: "10px", alignItems: "center" }}>
        <button
          onClick={toggleDetection}
          disabled={isModelLoading}
          style={{
            fontSize: "18px",
            padding: "12px 24px",
            backgroundColor: isDetecting ? "#dc3545" : "#28a745",
            color: "white",
            border: "none",
            borderRadius: "5px",
            cursor: isModelLoading ? "not-allowed" : "pointer"
          }}
        >
          {isDetecting ? "⏸ Stop Detection" : "▶ Start Detection"}
        </button>
      </div>

      {/* Letter Selection */}
      <div style={{ marginBottom: "20px" }}>
        <label style={{ fontSize: "18px", marginRight: "10px" }}>
          Select Letter:
        </label>
        <select
          value={currentLetter}
          onChange={(e) => setCurrentLetter(e.target.value)}
          style={{
            fontSize: "18px",
            padding: "8px 12px",
            borderRadius: "5px",
            border: "2px solid #007bff"
          }}
        >
          {letters.map((letter) => (
            <option key={letter} value={letter}>
              {letter} {sampleCount[letter] ? `(${sampleCount[letter]} samples)` : ""}
            </option>
          ))}
        </select>
      </div>

      {/* Webcam and Canvas */}
      <div style={{ position: "relative", marginBottom: "20px" }}>
        <Webcam
          ref={webcamRef}
          style={{
            width: "640px",
            height: "480px",
            border: `4px solid ${isDetecting ? (lastHandDetected ? "#28a745" : "#dc3545") : "#007bff"}`,
            borderRadius: "8px"
          }}
          mirrored={true}
          videoConstraints={{
            width: 640,
            height: 480,
            facingMode: "user"
          }}
        />
        <canvas
          ref={canvasRef}
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            width: "640px",
            height: "480px",
            pointerEvents: "none"
          }}
        />
        
        {/* Detection indicator */}
        {isDetecting && (
          <div style={{
            position: "absolute",
            top: "10px",
            right: "10px",
            backgroundColor: lastHandDetected ? "rgba(40, 167, 69, 0.9)" : "rgba(220, 53, 69, 0.9)",
            color: "white",
            padding: "10px 15px",
            borderRadius: "5px",
            fontWeight: "bold"
          }}>
            {lastHandDetected ? "✅ HAND DETECTED" : "❌ NO HAND"}
          </div>
        )}
      </div>

      {/* Action Buttons */}
      <div style={{ marginBottom: "20px" }}>
        <button
          onClick={captureHandLandmarks}
          disabled={isModelLoading || !isDetecting}
          style={{
            fontSize: "18px",
            padding: "12px 24px",
            backgroundColor: (isModelLoading || !isDetecting) ? "#ccc" : "#28a745",
            color: "white",
            border: "none",
            borderRadius: "5px",
            cursor: (isModelLoading || !isDetecting) ? "not-allowed" : "pointer",
            marginRight: "10px"
          }}
        >
          📸 Capture Sample
        </button>

        <button
          onClick={downloadTrainingData}
          style={{
            fontSize: "18px",
            padding: "12px 24px",
            backgroundColor: "#007bff",
            color: "white",
            border: "none",
            borderRadius: "5px",
            cursor: "pointer"
          }}
        >
          💾 Download Training Data
        </button>
      </div>

      {/* Sample Count Summary */}
      <div style={{
        backgroundColor: "#f8f9fa",
        padding: "15px",
        borderRadius: "8px"
      }}>
        <h3>Samples Collected:</h3>
        <div style={{ 
          display: "grid", 
          gridTemplateColumns: "repeat(auto-fill, minmax(60px, 1fr))",
          gap: "10px"
        }}>
          {letters.map((letter) => (
            <div
              key={letter}
              style={{
                padding: "8px",
                backgroundColor: sampleCount[letter] ? "#d4edda" : "#fff",
                border: `2px solid ${currentLetter === letter ? "#007bff" : "#ccc"}`,
                borderRadius: "5px",
                textAlign: "center",
                fontSize: "14px"
              }}
            >
              <strong>{letter}</strong>
              <div>{sampleCount[letter] || 0}</div>
            </div>
          ))}
        </div>
        <div style={{ marginTop: "15px", fontSize: "16px", fontWeight: "bold" }}>
          Total Samples: {Object.values(sampleCount).reduce((a, b) => a + b, 0)}
        </div>
      </div>
    </div>
  );
}

export default DataCollection;