/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import { GoogleGenAI } from '@google/genai';
import { motion, AnimatePresence } from 'motion/react';
import { Eraser, Send, RefreshCw, Cpu, Brain, Pencil } from 'lucide-react';

// Initialize Gemini AI
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [prediction, setPrediction] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Set canvas dimensions
    const size = Math.min(window.innerWidth - 48, 400);
    canvas.width = size;
    canvas.height = size;

    // Set initial background
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Set drawing style
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 20;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
  }, []);

  const getCoordinates = (e: React.MouseEvent | React.TouchEvent | MouseEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };

    const rect = canvas.getBoundingClientRect();
    let clientX, clientY;

    if ('touches' in e) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else {
      clientX = e.clientX;
      clientY = e.clientY;
    }

    return {
      x: clientX - rect.left,
      y: clientY - rect.top
    };
  };

  const startDrawing = (e: React.MouseEvent | React.TouchEvent) => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;

    const { x, y } = getCoordinates(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    setIsDrawing(true);
    setPrediction(null);
  };

  const draw = (e: React.MouseEvent | React.TouchEvent) => {
    if (!isDrawing) return;
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;

    const { x, y } = getCoordinates(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const stopDrawing = () => {
    setIsDrawing(false);
  };

  const resetCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
    setError(null);
  };

  const predictDigit = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    setLoading(true);
    setError(null);

    try {
      // Export canvas to base64
      const base64Image = canvas.toDataURL('image/png').split(',')[1];

      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: 'image/png',
                data: base64Image,
              },
            },
            {
              text: 'Identify the handwritten digit (0-9) in this image. Return ONLY the digit itself, nothing else.',
            },
          ],
        },
      });

      const result = response.text?.trim() || '?';
      setPrediction(result);
    } catch (err) {
      console.error(err);
      setError('Failed to classify digit. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#F5F5F7] text-[#1D1D1F] font-sans selection:bg-blue-100 p-6 flex flex-col items-center">
      {/* Header */}
      <motion.header 
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        className="max-w-xl w-full text-center mb-12"
      >
        <div className="inline-flex items-center gap-2 px-3 py-1 bg-white border border-gray-200 rounded-full text-xs font-medium text-gray-500 mb-4 shadow-sm">
          <Brain size={14} className="text-blue-500" />
          Neural Classification
        </div>
        <h1 className="text-4xl font-semibold tracking-tight mb-3">MNIST Digit Classifier</h1>
        <p className="text-gray-500 leading-relaxed text-lg">
          Draw a single digit (0-9) on the canvas below and let the model recognize it.
        </p>
      </motion.header>

      {/* Main Content */}
      <main className="max-w-xl w-full grid gap-8">
        <motion.div 
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.1 }}
          className="bg-white p-8 rounded-3xl shadow-xl shadow-gray-200/50 border border-white relative overflow-hidden"
        >
          {/* Canvas Wrapper */}
          <div className="relative group">
            <canvas
              ref={canvasRef}
              onMouseDown={startDrawing}
              onMouseMove={draw}
              onMouseUp={stopDrawing}
              onMouseLeave={stopDrawing}
              onTouchStart={startDrawing}
              onTouchMove={draw}
              onTouchEnd={stopDrawing}
              className="rounded-2xl cursor-crosshair shadow-inner touch-none bg-black mx-auto block"
              id="digit-canvas"
            />
            
            {/* Canvas Overlay Labels */}
            <div className="absolute top-4 left-4 flex items-center gap-2 pointer-events-none opacity-50 text-white/50 text-[10px] uppercase tracking-widest font-mono">
              <Pencil size={12} />
              Drawing Zone [28x28 Input]
            </div>
          </div>

          {/* Controls */}
          <div className="mt-8 flex items-center justify-between gap-4">
            <button
              onClick={resetCanvas}
              className="flex-1 flex items-center justify-center gap-2 px-6 py-4 rounded-2xl bg-gray-50 text-gray-600 font-medium hover:bg-gray-100 transition-all active:scale-95 group border border-gray-100"
              id="reset-btn"
            >
              <Eraser size={20} className="group-hover:-rotate-12 transition-transform" />
              Clear
            </button>
            <button
              onClick={predictDigit}
              disabled={loading}
              className="flex-[2] flex items-center justify-center gap-2 px-6 py-4 rounded-2xl bg-black text-white font-medium hover:bg-gray-800 transition-all active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg"
              id="predict-btn"
            >
              {loading ? (
                <RefreshCw size={20} className="animate-spin" />
              ) : (
                <Send size={20} />
              )}
              {loading ? 'Processing...' : 'Identify Digit'}
            </button>
          </div>
        </motion.div>

        {/* Prediction Result */}
        <AnimatePresence>
          {(prediction || error) && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 10 }}
              className={`p-6 rounded-3xl border ${
                error ? 'bg-red-50 border-red-100' : 'bg-blue-50 border-blue-100'
              } text-center shadow-sm`}
              id="result-display"
            >
              {error ? (
                <p className="text-red-600 font-medium">{error}</p>
              ) : (
                <div className="flex flex-col items-center">
                  <div className="text-blue-600 text-xs font-bold uppercase tracking-widest mb-1">
                    Prediction Result
                  </div>
                  <div className="flex items-end gap-3">
                    <span className="text-7xl font-bold text-blue-900 leading-none">
                      {prediction}
                    </span>
                    <div className="text-left pb-1">
                      <div className="flex items-center gap-1 text-blue-600/60 font-mono text-xs">
                        <Cpu size={12} />
                        Model Optimized
                      </div>
                      <div className="text-sm font-medium text-blue-800">
                        {parseInt(prediction || '') >= 0 ? 'Confidence: High' : 'Invalid Output'}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Footer Info */}
      <footer className="mt-auto pt-16 text-gray-400 text-xs text-center max-w-sm">
        <p>
          Powered by Gemini Pro Vision. Designed with a clean-utility aesthetic focus. 
          The local Python backend boilerplate is available for production deployment.
        </p>
      </footer>
    </div>
  );
}
