const express = require('express');
const cors = require('cors');
const bodyParser = require('body-parser');
const fs = require('fs');
const path = require('path');

const app = express();
const PORT = 5000;

// Middleware
app.use(cors());
app.use(bodyParser.json({ limit: '50mb' }));
app.use(bodyParser.urlencoded({ extended: true, limit: '50mb' }));

// Create necessary directories
const uploadsDir = path.join(__dirname, 'uploads');
const trainingDataDir = path.join(__dirname, 'training-data');

if (!fs.existsSync(uploadsDir)) {
    fs.mkdirSync(uploadsDir);
}
if (!fs.existsSync(trainingDataDir)) {
    fs.mkdirSync(trainingDataDir);
}

// In-memory storage
let trainingData = [];

// Load existing training data
const dataFile = path.join(trainingDataDir, 'sign-language-data.json');
if (fs.existsSync(dataFile)) {
    const data = fs.readFileSync(dataFile, 'utf8');
    trainingData = JSON.parse(data);
    console.log(`📂 Loaded ${trainingData.length} training samples`);
}

// Routes

// Health check
app.get('/', (req, res) => {
    res.json({
        message: 'Sign Language API Server is Running!',
        timestamp: new Date().toISOString(),
        totalSamples: trainingData.length
    });
});

// Save keypoints from data collection
app.post('/api/save-keypoints', (req, res) => {
    try {
        const { letter, keypoints } = req.body;

        if (!letter || !keypoints) {
            return res.status(400).json({
                success: false,
                message: 'Letter and keypoints are required'
            });
        }

        const newData = {
            id: Date.now().toString(),
            letter: letter.toUpperCase(),
            keypoints: keypoints,
            timestamp: new Date().toISOString()
        };

        trainingData.push(newData);

        // Save to file
        fs.writeFileSync(dataFile, JSON.stringify(trainingData, null, 2));

        res.json({
            success: true,
            message: 'Keypoints saved successfully',
            totalSamples: trainingData.length,
            samplesForLetter: trainingData.filter(d => d.letter === letter.toUpperCase()).length
        });

    } catch (error) {
        console.error('Error saving keypoints:', error);
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

// Get all training data
app.get('/api/training-data', (req, res) => {
    res.json({
        success: true,
        count: trainingData.length,
        data: trainingData
    });
});

// Get training data for specific letter
app.get('/api/training-data/:letter', (req, res) => {
    const letter = req.params.letter.toUpperCase();
    const letterData = trainingData.filter(d => d.letter === letter);

    res.json({
        success: true,
        letter: letter,
        count: letterData.length,
        data: letterData
    });
});

// Download training data as JSON
app.get('/api/download-training-data', (req, res) => {
    const jsonData = JSON.stringify(trainingData, null, 2);
    res.setHeader('Content-Type', 'application/json');
    res.setHeader('Content-Disposition', 'attachment; filename=sign-language-training-data.json');
    res.send(jsonData);
});

// Recognize sign language
app.post('/api/recognize', (req, res) => {
    try {
        const { keypoints } = req.body;

        if (!keypoints) {
            return res.status(400).json({
                success: false,
                message: 'Keypoints are required'
            });
        }

        if (trainingData.length === 0) {
            return res.json({
                success: true,
                predictedLetter: 'No training data available',
                confidence: 0
            });
        }

        // Simple matching algorithm
        const prediction = findClosestMatch(keypoints);

        res.json({
            success: true,
            predictedLetter: prediction.letter,
            confidence: prediction.confidence
        });

    } catch (error) {
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

// Helper function: Find closest match
function findClosestMatch(inputKeypoints) {
    let bestMatch = { letter: 'Unknown', confidence: 0, distance: Infinity };

    for (const sample of trainingData) {
        const distance = calculateDistance(inputKeypoints, sample.keypoints);

        if (distance < bestMatch.distance) {
            bestMatch = {
                letter: sample.letter,
                confidence: Math.max(0, 1 - (distance / 10)),
                distance: distance
            };
        }
    }

    return bestMatch;
}

// Calculate distance between keypoint sets
function calculateDistance(kp1, kp2) {
    if (!Array.isArray(kp1) || !Array.isArray(kp2)) return Infinity;

    let sum = 0;
    const length = Math.min(kp1.length, kp2.length);

    for (let i = 0; i < length; i++) {
        const dx = (kp1[i].x || 0) - (kp2[i].x || 0);
        const dy = (kp1[i].y || 0) - (kp2[i].y || 0);
        sum += Math.sqrt(dx * dx + dy * dy);
    }

    return sum / length;
}

// Start server
app.listen(PORT, () => {
    console.log(`
╔════════════════════════════════════════╗
║   🚀 Server Running Successfully!     ║
╚════════════════════════════════════════╝

📍 URL: http://localhost:${PORT}
📊 Training Samples: ${trainingData.length}
📁 Data File: ${dataFile}
    `);
});