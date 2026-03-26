import { useState, useRef, useEffect } from "react";
import Webcam from "react-webcam";
import * as handpose from "@tensorflow-models/handpose";
import "@tensorflow/tfjs";

function HandTrackingDiagnostics() {
  const [model, setModel] = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [detectionStatus, setDetectionStatus] = useState("Waiting...");
  const [handDetected, setHandDetected] = useState(false);
  const [fps, setFps] = useState(0);
  const [lastDetectionTime, setLastDetectionTime] = useState(null);
  
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const fpsCounterRef = useRef({ count: 0, lastTime: Date.now() });

  // Load model
  useEffect(() => {
    const loadModel = async () => {
      try {
        console.log("Loading handpose model...");
        setDetectionStatus("Loading hand tracking model...");
        const loadedModel = await handpose.load();
        console.log("Model loaded successfully!");
        setModel(loadedModel);
        setIsModelLoading(false);
        setDetectionStatus("Model loaded! Show your hand to the camera.");
      } catch (error) {
        console.error("Error loading model:", error);
        setDetectionStatus("ERROR: Failed to load model. Check console.");
      }
    };
    loadModel();
  }, []);

  // Continuous detection
  useEffect(() => {
    let intervalId;
    
    const detectHand = async () => {
      if (!model || !webcamRef.current || !webcamRef.current.video) {
        return;
      }

      const video = webcamRef.current.video;
      
      if (video.readyState !== 4) {
        setDetectionStatus("Waiting for camera...");
        return;
      }

      try {
        // Detect hands
        const predictions = await model.estimateHands(video);
        
        // Update FPS
        fpsCounterRef.current.count++;
        const now = Date.now();
        if (now - fpsCounterRef.current.lastTime > 1000) {
          setFps(fpsCounterRef.current.count);
          fpsCounterRef.current.count = 0;
          fpsCounterRef.current.lastTime = now;
        }

        if (predictions.length > 0) {
          setHandDetected(true);
          setLastDetectionTime(new Date().toLocaleTimeString());
          setDetectionStatus(`✅ HAND DETECTED! (${predictions.length} hand${predictions.length > 1 ? 's' : ''})`);
          
          // Draw all detected hands
          predictions.forEach(prediction => {
            drawHand(prediction.landmarks);
          });
          
          // Log details to console
          console.log("Hand detected:", predictions[0]);
        } else {
          setHandDetected(false);
          setDetectionStatus("❌ No hand detected. Show your hand clearly.");
          
          // Clear canvas
          const canvas = canvasRef.current;
          if (canvas) {
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      } catch (error) {
        console.error("Detection error:", error);
        setDetectionStatus("ERROR during detection: " + error.message);
      }
    };

    if (!isModelLoading) {
      intervalId = setInterval(detectHand, 100); // Check every 100ms
    }

    return () => {
      if (intervalId) clearInterval(intervalId);
    };
  }, [model, isModelLoading]);

  // Draw hand landmarks
  const drawHand = (landmarks) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const video = webcamRef.current.video;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw landmarks (bigger and more visible)
    landmarks.forEach(([x, y], index) => {
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, 2 * Math.PI);
      ctx.fillStyle = index === 0 ? "yellow" : "red"; // Wrist is yellow
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.stroke();
      
      // Draw point numbers
      ctx.fillStyle = "white";
      ctx.font = "12px Arial";
      ctx.fillText(index, x + 10, y - 10);
    });

    // Draw connections (thicker lines)
    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],      // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],      // Index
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

  return (
    <div style={{ padding: "20px", maxWidth: "1200px", margin: "0 auto" }}>
      <h1>🔍 Hand Tracking Diagnostics</h1>

      {/* Status Panel */}
      <div style={{
        backgroundColor: handDetected ? "#d4edda" : "#f8d7da",
        border: `2px solid ${handDetected ? "#28a745" : "#dc3545"}`,
        padding: "20px",
        borderRadius: "8px",
        marginBottom: "20px"
      }}>
        <h2 style={{ margin: "0 0 10px 0" }}>
          {detectionStatus}
        </h2>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "15px", marginTop: "15px" }}>
          <div>
            <strong>Model Status:</strong> {isModelLoading ? "Loading..." : "✅ Ready"}
          </div>
          <div>
            <strong>FPS:</strong> {fps}
          </div>
          <div>
            <strong>Last Detection:</strong> {lastDetectionTime || "Never"}
          </div>
        </div>
      </div>

      {/* Troubleshooting Tips */}
      <div style={{
        backgroundColor: "#fff3cd",
        border: "2px solid #ffc107",
        padding: "15px",
        borderRadius: "8px",
        marginBottom: "20px"
      }}>
        <h3>💡 Troubleshooting Tips:</h3>
        <ul style={{ marginBottom: 0 }}>
          <li>✋ <strong>Hand position:</strong> Keep hand 1-2 feet from camera</li>
          <li>💡 <strong>Lighting:</strong> Ensure good, even lighting (avoid shadows)</li>
          <li>🖼️ <strong>Background:</strong> Use a plain, contrasting background</li>
          <li>👆 <strong>Hand visibility:</strong> Show all fingers clearly, don't overlap them</li>
          <li>📷 <strong>Camera:</strong> Make sure camera permission is granted</li>
          <li>🧤 <strong>Skin tone:</strong> Model works with all skin tones, but contrast helps</li>
        </ul>
      </div>

      {/* Webcam and Canvas */}
      <div style={{ position: "relative", marginBottom: "20px" }}>
        <Webcam
          ref={webcamRef}
          style={{
            width: "640px",
            height: "480px",
            border: `4px solid ${handDetected ? "#28a745" : "#dc3545"}`,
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
        
        {/* FPS Indicator */}
        <div style={{
          position: "absolute",
          top: "10px",
          left: "10px",
          backgroundColor: "rgba(0, 0, 0, 0.7)",
          color: "white",
          padding: "5px 10px",
          borderRadius: "5px",
          fontWeight: "bold"
        }}>
          FPS: {fps}
        </div>

        {/* Detection Indicator */}
        <div style={{
          position: "absolute",
          top: "10px",
          right: "10px",
          backgroundColor: handDetected ? "rgba(40, 167, 69, 0.9)" : "rgba(220, 53, 69, 0.9)",
          color: "white",
          padding: "10px 15px",
          borderRadius: "5px",
          fontWeight: "bold",
          fontSize: "16px"
        }}>
          {handDetected ? "✅ DETECTING" : "❌ NO HAND"}
        </div>
      </div>

      {/* Console Log Instructions */}
      <div style={{
        backgroundColor: "#d1ecf1",
        border: "2px solid #17a2b8",
        padding: "15px",
        borderRadius: "8px"
      }}>
        <h3>🔧 Developer Info:</h3>
        <p>
          Open browser console (F12) to see detailed detection logs.
          Each detection shows the hand landmarks array with 21 points.
        </p>
        <p style={{ marginBottom: 0 }}>
          <strong>Expected behavior:</strong> Green border + "DETECTING" when hand is visible.
          21 numbered points should appear on your hand joints.
        </p>
      </div>
    </div>
  );
}

export default HandTrackingDiagnostics;