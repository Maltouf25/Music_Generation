# 🎶 Music Generation with RNNs (PyTorch)

## Overview
This project implements a **Recurrent Neural Network (RNN) with stacked LSTMs** in PyTorch to learn the musical style of Johann Sebastian Bach’s *Cello Suites* and generate new symbolic music sequences.  
Instead of training a language model on text, the network is trained on **MIDI data**, treating musical notes as tokens in a sequence. The model learns the statistical structure of Bach’s compositions and then generates new sequences in a Bach-inspired style.

---

## Objectives
- Convert **MIDI files** into symbolic representations (one-hot encoding of pitches).  
- Train a **language model** (RNN with LSTM layers) to predict the next note given a sequence of past notes.  
- Use the trained model to **generate new musical sequences** in an auto-regressive manner.  
- Export the generated sequences as **MIDI files** and render them into audio.  

---

## Dataset
- 36 MIDI files corresponding to Bach’s *Cello Suites*.  
- Each MIDI file encodes note pitch, timing, and duration.  
- For training, only pitch information is retained and converted into one-hot vectors.  

---

## Model Architecture
The language model is a **multi-layer LSTM** with dropout regularization:
- Three stacked LSTM layers (`param.model_n_a = 32` units each).  
- Dropout layers (rate = `0.3`) after the first two LSTM layers.  
- Linear + Tanh projection before final output.  
- Final Linear layer projecting to note vocabulary size (`param.n_x = 79`).  
- **Loss**: CrossEntropyLoss over predicted vs. actual next note.  
- **Optimizer**: Adam with learning rate `0.01`.  

---

## Workflow
1. **MIDI Conversion** → Parse MIDI files and convert them into one-hot-encoded note sequences.  
2. **Data Preparation** → Build input-output pairs for training (`X_train`, `Y_train`).  
3. **Training** → Train the RNN language model to minimize prediction error.  
4. **Generation** →  
   - Start with a random note.  
   - Iteratively predict the next note using the trained model.  
   - Sample notes using **softmax with temperature** or multinomial sampling.  
5. **Output** → Save generated notes into a **MIDI file** and synthesize audio.  

---

## Results
- The model successfully learns patterns from Bach’s *Cello Suites*.  
- Generated outputs include coherent note sequences with stylistic resemblance to Bach’s works.  
- The project demonstrates the principles of **sequence modeling** applied to symbolic music.  

---

## Requirements
Install dependencies with:  
```bash
pip install pretty_midi torch numpy matplotlib


