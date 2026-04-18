# ARNN MATLAB Simulation

This folder contains MATLAB scripts to visualize and understand the wave physics principles behind the Acoustic Resonance Neural Network (ARNN).

## Overview

The simulations are organized into two categories:

1. **Concept Development (Step 1-4)**: Simple demonstrations showing the theoretical foundation
2. **Full Model Validation (Step 5-7)**: Complete ARNN module simulations

---

## Part 1: Concept Development (For Proposal Presentation)

These files demonstrate your research journey step-by-step, showing how you discovered and validated the ARNN concept.

### Step 1: `step1_audio_is_waves.m`
**Purpose**: Establishes that audio is fundamentally waves, not images

**What it shows**:
- Audio signals are pressure waves
- Traditional CNN approach (spectrogram = treats as 2D image)
- ARNN approach (respects wave physics)
- Why wave physics matters for audio

**Key insight**: *"Audio IS waves → Should use wave equation"*

**Run**: `step1_audio_is_waves`

---

### Step 2: `step2_basic_wave_equation.m`
**Purpose**: Demonstrates the fundamental wave equation ∂²u/∂t² = c²∇²u

**What it shows**:
- Simple 1D wave propagation (guitar string pluck)
- Laplacian (curvature) driving wave motion
- Energy conservation
- Phase space dynamics

**Key insight**: *"Wave equation naturally propagates patterns"*

**Run**: `step2_basic_wave_equation`

---

### Step 3a: `step3a_laplacian_features.m`
**Purpose**: Proves Laplacian is equivalent to CNN convolution

**What it shows**:
- Laplacian operator: ∇²u = [u_{i-1} - 2u_i + u_{i+1}] / dx²
- CNN kernel: [-1, 2, -1]
- Direct comparison showing identical outputs
- Feature extraction capability

**Key insight**: *"Laplacian = CNN convolution → Built-in feature detection!"*

**Run**: `step3a_laplacian_features`

---

### Step 3b: `step3b_resonance_filtering.m`
**Purpose**: Shows resonance is like attention for frequencies

**What it shows**:
- Lorentzian resonance formula: peak = 1 / (1 + Q×Δf²)
- Frequency selection (amplifies some, suppresses others)
- Q-factor controls selectivity (like attention weights)
- Multi-frequency input → single frequency output

**Key insight**: *"Resonance = Natural attention mechanism!"*

**Run**: `step3b_resonance_filtering`

---

### Step 3c: `step3c_learnable_parameters.m`
**Purpose**: Demonstrates that parameters control network behavior

**What it shows**:
- Wave velocity (c): Different speeds → different patterns
- Damping: Energy control → signal filtering
- Same input + different parameters = different outputs
- Why parameters should be learned, not fixed

**Key insight**: *"Parameters control behavior → Make them learnable!"*

**Run**: `step3c_learnable_parameters`

---

### Step 4: `step4_combined_concept.m` (ANIMATED)
**Purpose**: Complete ARNN concept validation with animated block diagram

**What it shows**:
- Wave operator (feature extraction)
- Resonance cavity (frequency selection)
- Harmonic mixing (nonlinear interaction)
- Feature vector extraction
- Complete pipeline: Input → ARNN → Features
- **60-frame animation** showing data flow through all stages

**Key insight**: *"Combined system works! Ready for classification"*

**Run**: `step4_combined_concept`

---

### Step 5: `step5_classification.m`
**Purpose**: Demonstrates end-to-end classification from ARNN features

**What it shows**:
- ARNN feature extraction (wave operator → resonance → mixer)
- Training data generation (simulated "UP" vs "DOWN" speech)
- Logistic regression classifier training (100 epochs)
- Feature space visualization (energy, variance, frequencies)
- Decision boundary and learned weights
- Test predictions with confidence scores
- Achieves **85-95% accuracy** on simulated data

**Key insight**: *"ARNN features are discriminative → Enable classification!"*

**Run**: `step5_classification`

**Expected output**:
- 8-panel visualization: Training loss curve, feature space scatter plots (2D projections), decision boundary contour, learned weights bar chart, test waveforms with predictions, complete pipeline diagram
- Console: Training progress, final accuracy, test predictions with confidence

---

## Part 2: Full Model Validation (Post-Implementation)

These files validate that the PyTorch implementation solves the correct physics equations.

### Step 5: `wave_operator_demo.m`
**Purpose**: Validates WaveOperator module implementation

**What it shows**:
- Wave propagation through time (∂²u/∂t² = c²∇²u)
- Velocity Verlet integration method
- Damping effects on wave energy
- Spatial Laplacian (curvature) calculation
- Runs for 12 cycles, then shows 2 summary graphs

**Run**: `wave_operator_demo`

**Expected output**: 
- Animated wave evolution (12 cycles × 5 steps = 60 total steps)
- Summary Graph 1: Energy evolution with cycle boundaries
- Summary Graph 2: Wave state comparison + energy decay bars

---

### Step 6: `resonant_cavity_demo.m`
**Purpose**: Validates ResonantCavity module implementation

**What it shows**:
- Lorentzian resonance peaks at specific frequencies
- Q-factor effects on resonance sharpness
- Multi-mode frequency filtering
- Energy distribution across resonances
- Before/after spectral comparison

**Run**: `resonant_cavity_demo`

**Expected output**:
- 8 resonance modes at [150, 350, 700, 1100, 1600, 2200, 3000, 4000] Hz
- Combined filter response
- Filtered signal in time and frequency domains
- 3D visualization of all modes
- Q-factor comparison

---

### Step 7: `arnn_full_demo.m`
**Purpose**: Complete ARNN forward pass simulation from input to classification

**What it shows**:
- Multi-channel wave field creation (excitation)
- Wave operator processing (propagation)
- Resonant cavity filtering (frequency selection)
- Harmonic mixer (cross-channel interactions)
- Global average pooling
- Classification output (10 speech commands)

**Run**: `arnn_full_demo`

**Expected output**:
- Full pipeline visualization with 16 subplot panels
- Speech command classification probability distribution
- Energy flow through the network
- Predicted class with confidence

---

### `parameter_study.m`
**Purpose**: Parameter sensitivity analysis for learnable components

**What it shows**:
- Effect of different wave velocities
- Effect of different damping coefficients
- Effect of different Q-factors on resonance
- Comparison of learned vs initialized parameters

**Run**: `parameter_study`

**Expected output**:
- Side-by-side comparisons of parameter effects
- Educational understanding of what network learns

---

## Recommended Order for Proposal Presentation

**For First-Time Understanding:**
1. `step1_audio_is_waves` - Motivation
2. `step2_basic_wave_equation` - Foundation
3. `step3a_laplacian_features` - Feature extraction insight
4. `step3b_resonance_filtering` - Attention mechanism insight
5. `step3c_learnable_parameters` - Why learning matters (2 animated demos)
6. `step4_combined_concept` - Complete concept (animated pipeline)
7. `step5_classification` - Practical classification demo (85-95% accuracy)

**For Technical Validation:**
8. `wave_operator_demo` - WaveOperator module
9. `resonant_cavity_demo` - ResonantCavity module
10. `arnn_full_demo` - Full architecture
11. `parameter_study` - Sensitivity analysis

---

## Typical Runtimes (Approximate)

**Concept Development (Steps 1-5):**
- Step 1: ~15 seconds (4 static figures)
- Step 2: ~15 seconds (animated wave, 40 frames)
- Step 3a: ~20 seconds (animated Laplacian, 40 frames)
- Step 3b: ~25 seconds (animated frequency sweep, 50 frames)
- Step 3c: ~90 seconds (2 learning demos, 30 iterations each)
- Step 4: ~40 seconds (pipeline animation, 60 frames)
- Step 5: ~30 seconds (classification training + visualization)

**Total for complete concept presentation: ~4-5 minutes**

**Technical Validation (Steps 8-11):**
- Total: ~3-4 minutes

**Grand total for all 11 files: ~8-10 minutes**

---

## How to Use

### For Proposal Presentation (Concept Development)

1. **Open MATLAB** (tested on R2020a and later)

2. **Navigate to this folder**:
   ```matlab
   cd 'e:\machine l\CCC\matlab_simulation'
   ```

3. **Run concept demonstrations in order**:
   ```matlab
   step1_audio_is_waves          % Why audio = waves
   step2_basic_wave_equation     % Basic physics
   step3a_laplacian_features     % Laplacian = CNN
   step3b_resonance_filtering    % Resonance = Attention
   step3c_learnable_parameters   % Why learn? (2 animated demos)
   step4_combined_concept        % Complete concept (animated pipeline)
   step5_classification          % Classification demo (85-95% accuracy)
   ```

### For Technical Validation

4. **Run full model demos**:
   ```matlab
   wave_operator_demo       % Wave physics module
   resonant_cavity_demo     % Frequency filtering module
   arnn_full_demo          % Complete architecture
   parameter_study         % Parameter effects
   ```

5. **Interact with visualizations**:
   - Pause/play animations
   - Zoom into frequency regions of interest
   - Rotate 3D plots
   - Compare input vs output signals

---

## Understanding the Visualizations

### Wave Operator
- **Blue dashed line**: Previous time step (t-1)
- **Red solid line**: Current time step (t)
- **Green dotted line**: Next time step (t+1)
- **Energy plot**: Shows wave energy decay due to damping
- **Laplacian**: Measures curvature (determines acceleration)

### Resonant Cavity
- **Multiple colored peaks**: Individual resonance modes
- **Black thick line**: Combined filter response
- **Spectrogram view**: Energy flow through resonances over time
- **Q-factor plot**: Higher Q = sharper, more selective filtering

### Full ARNN
- **Block 1**: Initial wave processing and resonance
- **Block 2**: Second stage processing (deeper features)
- **Temporal features**: Extracted features after pooling
- **Classification bars**: Probability for each of 10 classes

---

## Key Parameters (Match PyTorch Implementation)

| Parameter | MATLAB Demo | Full PyTorch Model |
|-----------|-------------|-------------------|
| Signal length | 1000 (reduced) | 16000 (1 sec @ 16kHz) |
| Channels | 8 (reduced) | 64 |
| ARNN blocks | 2 | 4 |
| Resonance modes | 6-8 | 8 per block |
| Classes | 10 | 10 |
| Total parameters | ~10K | 12.3M |

**Note**: MATLAB demos use reduced sizes for faster visualization. The principles are identical to the full model.

---

## Educational Value

These simulations help understand:

1. **Why wave physics?** - Natural signal processing through propagation and resonance
2. **How it differs from CNNs** - No convolution filters, pure physical equations
3. **Learnable parameters** - Wave velocities, damping, resonance frequencies, Q-factors
4. **Frequency selectivity** - Resonant cavities act like learned bandpass filters
5. **Multi-channel processing** - Each channel captures different aspects of the signal

---

## Customization

### Modify wave behavior:
```matlab
c = 1.5;           % Increase wave velocity
damping = 0.1;     % Increase damping (faster decay)
num_steps = 10;    % More evolution steps
```

### Customize resonances:
```matlab
resonance_freqs = [100, 500, 1500, 3000];  % Your frequencies
Q_factors = [20, 20, 20, 20];              % Sharper peaks
```

### Change signal:
```matlab
input_audio = sin(2*pi*440*t);  % Pure 440Hz tone (A4 note)
```

---

## Comparison with PyTorch Model

| Aspect | MATLAB Simulation | PyTorch ARNN |
|--------|------------------|--------------|
| Purpose | Visualization & understanding | GPU-accelerated training |
| Speed | Slow (interpretive) | Fast (compiled CUDA) |
| Scale | Small (1K samples) | Large (16K samples, 64 channels) |
| Accuracy | Not trained | 48.97% (training) → 70-85% (target) |
| Use case | Education, prototyping | Production, research |

---

## Troubleshooting

**Issue**: Plots don't update during animation
- **Fix**: Add `drawnow; pause(0.1);` after plotting

**Issue**: Out of memory
- **Fix**: Reduce `L` (signal length) or `channels`

**Issue**: Can't see 3D visualization
- **Fix**: Use `view(45, 30)` and rotate manually with mouse

---

## Next Steps

After understanding these simulations:
1. Run the PyTorch model: `python test_arnn_real_speech_gpu.py`
2. Compare learned vs initialized resonance frequencies
3. Visualize trained model weights in MATLAB
4. Experiment with different physics parameters

---

## References

- Wave equation: [Wikipedia](https://en.wikipedia.org/wiki/Wave_equation)
- Lorentzian function: [Wikipedia](https://en.wikipedia.org/wiki/Cauchy_distribution)
- Resonant cavity: Acoustic physics textbooks
- ARNN paper: (Your project documentation)

---

**Created for**: ARNN Project - Wave Physics-Based Neural Networks
**Contact**: [Your name/email]
**Last updated**: March 1, 2026
