import { useState, useRef, useEffect } from "react";
import Webcam from "react-webcam";
import * as handpose from "@tensorflow-models/handpose";
import "@tensorflow/tfjs";

function SignLanguageRecognizer() {
  const [model, setModel] = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [trainingData, setTrainingData] = useState([]);
  const [prediction, setPrediction] = useState("");
  const [confidence, setConfidence] = useState(0);
  const [status, setStatus] = useState("Loading model...");
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [isRecognizing, setIsRecognizing] = useState(false);
  const [sentenceBuilder, setSentenceBuilder] = useState("");
  const [handDetected, setHandDetected] = useState(false);
  const [debugInfo, setDebugInfo] = useState("");
  const [lastAddedLetter, setLastAddedLetter] = useState("");
  const [cooldownActive, setCooldownActive] = useState(false);
  
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);

  // Load handpose model
  useEffect(() => {
    const loadModel = async () => {
      try {
        console.log("Loading handpose model...");
        setStatus("Loading hand tracking model...");
        
        const loadedModel = await handpose.load({
          maxContinuousChecks: 5,
          detectionConfidence: 0.8,
          iouThreshold: 0.3,
          scoreThreshold: 0.5
        });
        
        console.log("Model loaded successfully!");
        setModel(loadedModel);
        setIsModelLoading(false);
        setStatus("✅ Model loaded! Upload training data to start.");
      } catch (error) {
        console.error("Error loading model:", error);
        setStatus("❌ Error loading model. Please refresh the page.");
      }
    };
    loadModel();
  }, []);

  // Load training data from file
  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const data = JSON.parse(e.target.result);
          setTrainingData(data);
          setStatus(`✅ Loaded ${data.length} samples! Click "Start Recognition".`);
          console.log(`Training data loaded: ${data.length} samples`);
        } catch (error) {
          console.error("Error parsing training data:", error);
          setStatus("❌ Error loading training data. Please check the file.");
        }
      };
      reader.readAsText(file);
    }
  };

  // Calculate Euclidean distance
  const calculateDistance = (keypoints1, keypoints2) => {
    let sum = 0;
    for (let i = 0; i < keypoints1.length; i++) {
      for (let j = 0; j < keypoints1[i].length; j++) {
        const diff = keypoints1[i][j] - keypoints2[i][j];
        sum += diff * diff;
      }
    }
    return Math.sqrt(sum);
  };

  // Normalize keypoints
  const normalizeKeypoints = (keypoints) => {
    let centerX = 0, centerY = 0, centerZ = 0;
    for (let point of keypoints) {
      centerX += point[0];
      centerY += point[1];
      centerZ += point[2];
    }
    centerX /= keypoints.length;
    centerY /= keypoints.length;
    centerZ /= keypoints.length;

    const centered = keypoints.map(point => [
      point[0] - centerX,
      point[1] - centerY,
      point[2] - centerZ
    ]);

    let maxDist = 0;
    for (let point of centered) {
      const dist = Math.sqrt(point[0]**2 + point[1]**2 + point[2]**2);
      if (dist > maxDist) maxDist = dist;
    }

    if (maxDist === 0) maxDist = 1;

    const normalized = centered.map(point => [
      point[0] / maxDist,
      point[1] / maxDist,
      point[2] / maxDist
    ]);

    return normalized;
  };

  // k-NN classification
  const classifyGesture = (keypoints) => {
    if (trainingData.length === 0) {
      return { letter: "", confidence: 0 };
    }

    const normalized = normalizeKeypoints(keypoints);
    const k = 7;

    const distances = trainingData.map(sample => ({
      letter: sample.letter,
      distance: calculateDistance(normalized, normalizeKeypoints(sample.keypoints))
    }));

    distances.sort((a, b) => a.distance - b.distance);
    const neighbors = distances.slice(0, k);

    const weightedVotes = {};
    neighbors.forEach((neighbor) => {
      const weight = 1 / (neighbor.distance + 0.001);
      weightedVotes[neighbor.letter] = (weightedVotes[neighbor.letter] || 0) + weight;
    });

    let maxWeight = 0;
    let predictedLetter = "";
    for (let letter in weightedVotes) {
      if (weightedVotes[letter] > maxWeight) {
        maxWeight = weightedVotes[letter];
        predictedLetter = letter;
      }
    }

    const totalWeight = Object.values(weightedVotes).reduce((a, b) => a + b, 0);
    const confidence = maxWeight / totalWeight;
    
    return { letter: predictedLetter, confidence: confidence };
  };

  // Smooth predictions
  const getStablePrediction = (newPrediction) => {
    const historyLength = 5;
    const updatedHistory = [...predictionHistory, newPrediction].slice(-historyLength);
    setPredictionHistory(updatedHistory);

    const counts = {};
    updatedHistory.forEach(pred => {
      if (pred.letter) {
        counts[pred.letter] = (counts[pred.letter] || 0) + 1;
      }
    });

    let maxCount = 0;
    let stableLetter = "";
    for (let letter in counts) {
      if (counts[letter] > maxCount) {
        maxCount = counts[letter];
        stableLetter = letter;
      }
    }

    if (maxCount >= 3) {
      const confidences = updatedHistory
        .filter(pred => pred.letter === stableLetter)
        .map(pred => pred.confidence);
      const avgConfidence = confidences.reduce((a, b) => a + b, 0) / confidences.length;
      return { letter: stableLetter, confidence: avgConfidence };
    }

    return { letter: "", confidence: 0 };
  };

  // Auto-add letter to sentence when detected
  useEffect(() => {
    if (prediction && confidence > 0.6 && !cooldownActive && prediction !== lastAddedLetter) {
      // Add letter automatically
      setSentenceBuilder(prev => prev + prediction);
      setLastAddedLetter(prediction);
      setCooldownActive(true);
      
      // Visual feedback
      setStatus(`✅ Added: ${prediction}`);
      
      // Cooldown to prevent duplicate additions (1.5 seconds)
      setTimeout(() => {
        setCooldownActive(false);
        setLastAddedLetter("");
      }, 1500);
    }
  }, [prediction, confidence, cooldownActive, lastAddedLetter]);

  // Automatic continuous recognition
  useEffect(() => {
    let intervalId;
    
    const recognizeGesture = async () => {
      if (!model || !webcamRef.current || !webcamRef.current.video || trainingData.length === 0) {
        return;
      }

      const video = webcamRef.current.video;
      if (video.readyState !== 4) {
        setStatus("⏳ Waiting for camera...");
        return;
      }

      try {
        const predictions = await model.estimateHands(video);

        if (predictions.length > 0) {
          setHandDetected(true);
          const hand = predictions[0];
          const landmarks = hand.landmarks;

          const rawPrediction = classifyGesture(landmarks);
          const stablePrediction = getStablePrediction(rawPrediction);
          
          setDebugInfo(`Raw: ${rawPrediction.letter} (${(rawPrediction.confidence * 100).toFixed(0)}%)`);

          if (stablePrediction.letter && stablePrediction.confidence > 0.5) {
            setPrediction(stablePrediction.letter);
            setConfidence(stablePrediction.confidence);
            if (!cooldownActive) {
              setStatus(`✅ Detecting: ${stablePrediction.letter} - Hold steady to add...`);
            }
          } else {
            setPrediction("");
            setConfidence(0);
            if (!cooldownActive) {
              setStatus("👀 Hand detected - Hold gesture steady...");
            }
          }

          drawHand(landmarks);
        } else {
          setHandDetected(false);
          setPrediction("");
          setConfidence(0);
          setPredictionHistory([]);
          setDebugInfo("No hand detected");
          if (!cooldownActive) {
            setStatus("👋 Show your hand to the camera");
          }
          
          const canvas = canvasRef.current;
          if (canvas) {
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      } catch (error) {
        console.error("Recognition error:", error);
        setStatus("❌ Error: " + error.message);
      }
    };

    if (!isModelLoading && trainingData.length > 0 && isRecognizing) {
      intervalId = setInterval(recognizeGesture, 100);
    }

    return () => {
      if (intervalId) clearInterval(intervalId);
    };
  }, [model, trainingData, isModelLoading, isRecognizing, predictionHistory, cooldownActive]);

  // Draw hand landmarks
  const drawHand = (landmarks) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const video = webcamRef.current.video;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    landmarks.forEach(([x, y], index) => {
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, 2 * Math.PI);
      ctx.fillStyle = index === 0 ? "yellow" : "red";
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.stroke();
    });

    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [0, 5], [5, 6], [6, 7], [7, 8],
      [0, 9], [9, 10], [10, 11], [11, 12],
      [0, 13], [13, 14], [14, 15], [15, 16],
      [0, 17], [17, 18], [18, 19], [19, 20],
    ];

    ctx.strokeStyle = "lime";
    ctx.lineWidth = 4;

    connections.forEach(([start, end]) => {
      ctx.beginPath();
      ctx.moveTo(landmarks[start][0], landmarks[start][1]);
      ctx.lineTo(landmarks[end][0], landmarks[end][1]);
      ctx.stroke();
    });
  };

  // Manual controls
  const addSpace = () => setSentenceBuilder(prev => prev + " ");
  const deleteLast = () => setSentenceBuilder(prev => prev.slice(0, -1));
  const clearSentence = () => setSentenceBuilder("");

  return (
    <div style={{ padding: "20px", maxWidth: "1200px", margin: "0 auto" }}>
      <h1>🤟 Auto-Print Sign Language Recognition</h1>

      {/* Instructions */}
      <div style={{ 
        backgroundColor: "#d4edda", 
        padding: "20px", 
        borderRadius: "8px", 
        marginBottom: "20px",
        border: "3px solid #28a745"
      }}>
        <h3>✨ AUTO-PRINT MODE - Letters add automatically!</h3>
        <ol style={{ marginBottom: 0, fontSize: "16px" }}>
          <li>📂 Upload your training-data.json file</li>
          <li>▶️ Click "Start Recognition"</li>
          <li>🤟 Make a gesture and <strong>hold it steady for 2 seconds</strong></li>
          <li>✅ Letter automatically adds to sentence!</li>
          <li>🔄 Change gesture to add next letter</li>
        </ol>
      </div>

      {/* Status Banner */}
      <div style={{ 
        padding: "15px", 
        backgroundColor: cooldownActive ? "#fff3cd" : (handDetected ? "#d4edda" : "#f8d7da"),
        border: `3px solid ${cooldownActive ? "#ffc107" : (handDetected ? "#28a745" : "#dc3545")}`,
        borderRadius: "8px", 
        marginBottom: "20px", 
        fontWeight: "bold",
        fontSize: "18px"
      }}>
        {status}
      </div>

      {/* File upload */}
      <div style={{ marginBottom: "20px" }}>
        <label style={{ fontSize: "18px", marginRight: "10px", fontWeight: "bold" }}>
          📂 Training Data:
        </label>
        <input
          type="file"
          accept=".json"
          onChange={handleFileUpload}
          style={{ fontSize: "16px", padding: "8px" }}
        />
        {trainingData.length > 0 && (
          <span style={{ marginLeft: "15px", color: "green", fontWeight: "bold" }}>
            ✓ {trainingData.length} samples loaded
          </span>
        )}
      </div>

      {/* Control button */}
      <div style={{ marginBottom: "20px" }}>
        <button
          onClick={() => {
            setIsRecognizing(!isRecognizing);
            if (!isRecognizing) {
              setPredictionHistory([]);
              setPrediction("");
              setSentenceBuilder("");
            }
          }}
          disabled={trainingData.length === 0 || isModelLoading}
          style={{
            fontSize: "22px",
            padding: "18px 36px",
            backgroundColor: isRecognizing ? "#dc3545" : "#28a745",
            color: "white",
            border: "none",
            borderRadius: "10px",
            cursor: trainingData.length === 0 || isModelLoading ? "not-allowed" : "pointer",
            fontWeight: "bold",
            boxShadow: "0 4px 6px rgba(0,0,0,0.1)"
          }}
        >
          {isRecognizing ? "⏸ Stop Recognition" : "▶ Start Recognition"}
        </button>
      </div>

      {/* Webcam and Canvas */}
      <div style={{ position: "relative", marginBottom: "20px" }}>
        <Webcam
          ref={webcamRef}
          style={{ 
            width: "640px", 
            height: "480px", 
            border: `5px solid ${isRecognizing ? (handDetected ? "#28a745" : "#dc3545") : "#6c757d"}`, 
            borderRadius: "12px",
            boxShadow: "0 4px 12px rgba(0,0,0,0.15)"
          }}
          mirrored={true}
          videoConstraints={{ width: 640, height: 480, facingMode: "user" }}
        />
        <canvas
          ref={canvasRef}
          style={{ position: "absolute", top: 0, left: 0, width: "640px", height: "480px", pointerEvents: "none" }}
        />
        
        {isRecognizing && (
          <>
            <div style={{
              position: "absolute",
              top: "15px",
              right: "15px",
              backgroundColor: handDetected ? "rgba(40, 167, 69, 0.95)" : "rgba(220, 53, 69, 0.95)",
              color: "white",
              padding: "12px 20px",
              borderRadius: "8px",
              fontWeight: "bold",
              fontSize: "18px",
              boxShadow: "0 2px 8px rgba(0,0,0,0.3)"
            }}>
              {handDetected ? "✅ HAND DETECTED" : "❌ NO HAND"}
            </div>
            
            <div style={{
              position: "absolute",
              bottom: "15px",
              left: "15px",
              backgroundColor: "rgba(0, 0, 0, 0.8)",
              color: "white",
              padding: "8px 12px",
              borderRadius: "5px",
              fontSize: "14px",
              fontFamily: "monospace"
            }}>
              {debugInfo}
            </div>
          </>
        )}
      </div>

      {/* Live Prediction Display */}
      {prediction && (
        <div style={{ 
          padding: "50px", 
          backgroundColor: cooldownActive ? "#28a745" : (confidence > 0.7 ? "#007bff" : "#ffc107"),
          color: "white",
          borderRadius: "15px", 
          textAlign: "center", 
          marginBottom: "20px",
          boxShadow: "0 6px 20px rgba(0,0,0,0.2)",
          border: "4px solid " + (cooldownActive ? "#1e7e34" : (confidence > 0.7 ? "#0056b3" : "#e0a800")),
          animation: cooldownActive ? "pulse 0.5s" : "none"
        }}>
          <div style={{ fontSize: "96px", fontWeight: "bold", margin: "0 0 20px 0" }}>
            {prediction}
          </div>
          <div style={{ fontSize: "28px", marginBottom: "10px" }}>
            {cooldownActive ? "✅ ADDED TO SENTENCE!" : `Confidence: ${(confidence * 100).toFixed(0)}%`}
          </div>
          {!cooldownActive && confidence > 0.6 && (
            <div style={{ fontSize: "20px", color: "#ffff00" }}>
              ⏱️ Hold steady to auto-add...
            </div>
          )}
        </div>
      )}

      {/* Sentence Display */}
      <div style={{ 
        backgroundColor: "#f8f9fa", 
        padding: "25px", 
        borderRadius: "12px", 
        marginBottom: "20px",
        border: "3px solid #007bff"
      }}>
        <h3>📝 Your Sentence:</h3>
        <div style={{
          backgroundColor: "white",
          padding: "25px",
          borderRadius: "8px",
          border: "3px solid #28a745",
          minHeight: "80px",
          fontSize: "36px",
          fontFamily: "Arial, sans-serif",
          marginBottom: "20px",
          wordBreak: "break-word",
          fontWeight: "bold"
        }}>
          {sentenceBuilder || <span style={{ color: "#999", fontWeight: "normal" }}>(Letters will appear here automatically)</span>}
        </div>
        <div style={{ display: "flex", gap: "12px", flexWrap: "wrap" }}>
          <button onClick={addSpace} style={{...buttonStyle, backgroundColor: "#007bff"}}>
            ⎵ Add Space
          </button>
          <button onClick={deleteLast} style={{...buttonStyle, backgroundColor: "#dc3545"}}>
            ⌫ Delete Last
          </button>
          <button onClick={clearSentence} style={{...buttonStyle, backgroundColor: "#6c757d"}}>
            🗑️ Clear All
          </button>
          <button 
            onClick={() => navigator.clipboard.writeText(sentenceBuilder)}
            style={{...buttonStyle, backgroundColor: "#17a2b8"}}
          >
            📋 Copy Text
          </button>
        </div>
      </div>

      {/* Tips */}
      <div style={{ 
        backgroundColor: "#fff3cd", 
        padding: "20px", 
        borderRadius: "10px",
        border: "2px solid #ffc107"
      }}>
        <h3>💡 How Auto-Print Works:</h3>
        <ul style={{ marginBottom: 0, lineHeight: "1.8" }}>
          <li>🎯 Make a gesture and <strong>hold it steady for 2 seconds</strong></li>
          <li>✅ Letter automatically adds when confidence is high</li>
          <li>⏱️ 1.5 second cooldown prevents duplicates</li>
          <li>🔄 Change to next gesture to add next letter</li>
          <li>⎵ Use "Add Space" button between words</li>
        </ul>
      </div>
    </div>
  );
}

const buttonStyle = {
  fontSize: "18px",
  padding: "12px 24px",
  color: "white",
  border: "none",
  borderRadius: "8px",
  cursor: "pointer",
  fontWeight: "bold",
  boxShadow: "0 2px 4px rgba(0,0,0,0.1)"
};

export default SignLanguageRecognizer;