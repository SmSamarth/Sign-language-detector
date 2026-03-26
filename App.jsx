import { useState } from 'react'
import HandTracking from './HandTracking'
import DataCollection from './DataCollection'
import SignLanguageRecognizer from './SignLanguageRecognizer'
import HandTrackingDiagnostics from './HandTrackingDiagnostics'
import NeuralNetworkTrainer from './NeuralNetworkTrainer'

function App() {
  const [mode, setMode] = useState('tracking')

  return (
    <div>
      <nav className="bg-gray-800 p-4 flex justify-center gap-4">
        <button
          onClick={() => setMode('tracking')}
          className={`px-6 py-2 rounded-lg font-semibold ${
            mode === 'tracking' ? 'bg-green-600 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
          }`}
        >
          Hand Tracking
        </button>
        <button
          onClick={() => setMode('collection')}
          className={`px-6 py-2 rounded-lg font-semibold ${
            mode === 'collection' ? 'bg-blue-600 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
          }`}
        >
          Data Collection
        </button>
        <button
          onClick={() => setMode('recognition')}
          className={`px-6 py-2 rounded-lg font-semibold ${
            mode === 'recognition' ? 'bg-purple-600 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
          }`}
        >
          Recognition
        </button>
        <button
          onClick={() => setMode('trainer')}
          className={`px-6 py-2 rounded-lg font-semibold ${
            mode === 'trainer' ? 'bg-yellow-600 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
          }`}
        >
          🧠 Train ML
        </button>
        <button
          onClick={() => setMode('diagnostics')}
          className={`px-6 py-2 rounded-lg font-semibold ${
            mode === 'diagnostics' ? 'bg-orange-600 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
          }`}
        >
          🔍 Diagnostics
        </button>
      </nav>
      {mode === 'tracking' && <HandTracking />}
      {mode === 'collection' && <DataCollection />}
      {mode === 'recognition' && <SignLanguageRecognizer />}
      {mode === 'trainer' && <NeuralNetworkTrainer />}
      {mode === 'diagnostics' && <HandTrackingDiagnostics />}
    </div>
  )
}

export default App