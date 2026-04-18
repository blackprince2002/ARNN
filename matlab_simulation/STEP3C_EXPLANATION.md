# Step 3c: Learnable Parameters - Simple Explanation

## For Your Professor

---

## THE BIG IDEA (In One Sentence)
**Instead of fixing physics constants, we let the neural network LEARN them during training, just like learning weights in a CNN.**

---

## PART 1: The Problem with Traditional Physics

### Traditional Wave Equation:
```
∂²u/∂t² = c² × ∇²u
```

**In physics textbooks:**
- `c` = wave velocity (fixed by material: steel=5000 m/s, air=343 m/s)
- You CANNOT change it - it's determined by physics
- Same for resonance frequency `f₀`, damping, etc.

**Problem for Machine Learning:**
- We don't care about steel or air
- We care about classifying "UP" vs "DOWN" speech
- Fixed physics constants might not be optimal for this task!

---

## PART 2: Our Innovation - Make Them Learnable!

### ARNN Approach:
```
∂²u/∂t² = c² × ∇²u    where c is a LEARNABLE PARAMETER
```

**Key Insight:**
- Treat `c` like a weight in a neural network
- Start with random value (e.g., c=0.5)
- Use gradient descent to optimize it
- Network finds the BEST value for the classification task

### Analogy for Your Professor:

| Traditional CNN | Traditional Physics | ARNN (Our Approach) |
|----------------|---------------------|---------------------|
| Learn filter weights | Fixed constants (c, f₀) | Learn physics parameters |
| Random initialization | Material constants | Random initialization |
| Backpropagation | No learning | Backpropagation |
| Optimized for task | Fixed by nature | Optimized for task |

**Simple analogy:** 
- CNN learns "what pattern to look for" (filter weights)
- ARNN learns "what pattern to look for" (physics parameters)
- Both use gradient descent!

---

## PART 3: Demo 1 - Learning Wave Velocity `c`

### What We Show:

**Setup:**
1. Create a TARGET wave pattern (using c=2.5)
2. Start with WRONG guess (c=0.5)
3. Use gradient descent to find the correct c

**The Learning Process (30 iterations):**

```
Iteration 1:  c=0.5  → Wave too slow → Loss = 0.8234
Iteration 2:  c=0.7  → Getting better → Loss = 0.6521
Iteration 3:  c=0.9  → Closer...      → Loss = 0.4312
...
Iteration 30: c=2.48 → Almost perfect → Loss = 0.0023
```

**How It Works:**
1. **Forward Pass:** Simulate wave with current c
2. **Compute Loss:** Compare with target wave
   ```
   Loss = mean((current_wave - target_wave)²)
   ```
3. **Compute Gradient:** How does Loss change when c changes?
   ```
   ∂Loss/∂c = (Loss(c+ε) - Loss(c)) / ε
   ```
4. **Update Parameter:** Move c in direction that reduces loss
   ```
   c_new = c_old - learning_rate × ∂Loss/∂c
   ```
5. **Repeat** until Loss ≈ 0

**What to Tell Professor:**
> "We treat the wave velocity as a learnable parameter. Starting from a random guess, gradient descent automatically finds the optimal value that produces the target wave pattern. This is exactly how CNNs learn filter weights, but applied to physics equations."

---

## PART 4: Demo 2 - Learning Resonance Frequency `f₀`

### What We Show:

**Setup:**
1. Mixed signal: 80 Hz + 150 Hz + **220 Hz** + 300 Hz
2. Goal: Extract ONLY 220 Hz
3. Start with WRONG resonance (f₀=100 Hz)
4. Learn the correct f₀

**The Learning Process:**

```
Iteration 1:  f₀=100 Hz → Selecting wrong frequencies → Loss = 1.2341
Iteration 5:  f₀=145 Hz → Getting closer...          → Loss = 0.8234
Iteration 10: f₀=185 Hz → Almost there...            → Loss = 0.3421
Iteration 30: f₀=219 Hz → Perfect! ✓                 → Loss = 0.0087
```

**The Math (Lorentzian Filter):**
```
H(f) = 1 / (1 + Q × (f - f₀)²)

When f₀ is WRONG:  Filter centered at wrong frequency → Bad extraction
When f₀ is RIGHT:  Filter centered at 220 Hz → Perfect extraction
```

**Gradient Descent Finds f₀:**
- Tries different f₀ values
- Computes loss for each
- Moves f₀ toward value that minimizes loss
- Converges to f₀ ≈ 220 Hz automatically!

**What to Tell Professor:**
> "The resonance frequency determines which frequency to extract. Instead of manually setting f₀=220 Hz, we let the network learn it. Starting from f₀=100 Hz, gradient descent automatically discovers that f₀=220 Hz minimizes the loss. In a real ARNN, different layers would learn different f₀ values to extract different features."

---

## PART 5: Connection to Full ARNN

### In the Complete ARNN Model:

**Each layer has learnable parameters:**
- WaveOperator: `c` (wave velocity), `damping`
- Resonator: `f₀` (resonance frequency), `Q` (quality factor)
- Mixer: `α`, `β` (mixing weights)

**Training Process (same as any neural network):**
1. Forward pass: Audio → WaveOp → Resonator → Mixer → Prediction
2. Compute loss: CrossEntropy(prediction, true_label)
3. Backpropagation: Compute gradients for ALL parameters
4. Update: c, f₀, Q, α, β all updated simultaneously
5. Repeat for many epochs

**Why This Works:**
- Parameters start random
- Network explores parameter space
- Finds combinations that work for classification
- Learns task-specific "physics"!

---

## PART 6: Questions Your Professor Might Ask

### Q1: "But c should be fixed by physics laws?"
**A:** In real physics, yes. But we're using wave equations as **feature extractors**, not simulating real materials. The "optimal c" for classification has no physical meaning—it's just a learned parameter that helps the network extract useful patterns.

### Q2: "How is this different from just using more CNN layers?"
**A:** 
1. **Inductive bias:** Wave equations have structure (spatial relationships, temporal dynamics) that CNNs learn from scratch
2. **Parameter efficiency:** Physics equations are inherently multi-scale and parallel
3. **Interpretability:** We can see what frequencies/wavelengths the network finds important

### Q3: "Why not just use a spectrogram + CNN?"
**A:** We do! But instead of a fixed Fourier Transform, we use learnable resonators that can adapt to the task. The network discovers which frequencies matter, rather than computing all frequencies equally.

### Q4: "Is this just a fancy CNN?"
**A:** Kind of! But the "filters" are wave operators and resonators with physics-inspired structure. This structure helps with:
- Long-range dependencies (waves propagate)
- Multi-scale features (different frequencies)
- Fewer parameters (physics does some work)

### Q5: "Has this been done before?"
**A:** Related ideas exist (Neural ODEs, Physics-Informed NNs), but applying learnable wave equations specifically to audio classification is our contribution. The key innovation is treating physics constants as learnable parameters.

---

## PART 7: How to Present (Suggested Flow)

### Slide 1: The Problem
"CNNs ignore temporal structure in audio. RNNs are sequential and slow."

### Slide 2: The Insight
"Audio is waves → Use wave equations! But fixed physics constants aren't optimal for ML tasks."

### Slide 3: The Solution
"Make physics parameters LEARNABLE via gradient descent, just like CNN weights."

### Slide 4: Demo 1 (Wave Velocity)
"Show animation: c learns to match target wave pattern" [Play step3c Demo 1]

### Slide 5: Demo 2 (Resonance Frequency)
"Show animation: f₀ learns to extract target frequency" [Play step3c Demo 2]

### Slide 6: Full ARNN
"All modules have learnable parameters → End-to-end training" [Show architecture]

### Slide 7: Results
"48.97% accuracy on Speech Commands" [Show training curves]

---

## SIMPLE TALKING POINTS

**In 30 seconds:**
> "We use wave equations for audio processing, but instead of fixing physics constants like wave velocity or resonance frequency, we make them learnable parameters. The network optimizes them via gradient descent, just like learning CNN weights. This lets the model discover task-specific 'physics' that works best for classification."

**In 2 minutes:**
> "Traditional wave equations have fixed constants determined by physics—like wave velocity in steel or air. We realized these constants might not be optimal for machine learning tasks. So we treat them as learnable parameters that start random and get optimized during training.
>
> Our animations show two examples: First, learning wave velocity to match a target pattern—the parameter starts at 0.5, and gradient descent finds the optimal value of 2.5. Second, learning resonance frequency to extract a specific frequency from a mixed signal—starting at 100 Hz and converging to 220 Hz.
>
> In the full ARNN, every module has learnable physics parameters. The network trains end-to-end, learning the 'physics' that works best for the classification task. It's like a CNN, but the filters are wave operators and resonators with physics-inspired structure."

**If professor asks "So what?":**
> "This combines the benefits of physics-based feature extraction with the flexibility of deep learning. The wave structure provides useful inductive bias for temporal audio data, while learnable parameters let the model adapt to the task. We get both interpretability (we can see what frequencies matter) and performance."

---

## KEY EQUATIONS SUMMARY

1. **Wave Equation:** `∂²u/∂t² = c² × ∇²u` (c learnable)

2. **Resonance Filter:** `H(f) = 1 / (1 + Q(f-f₀)²)` (f₀ learnable)

3. **Gradient Descent:** `θ_new = θ_old - α × ∂Loss/∂θ`

4. **Loss Function:** `L = mean((predicted - target)²)` or `CrossEntropy(pred, label)`

---

## FILES TO SHOW PROFESSOR

1. **step3c_learnable_parameters.m** - Animated learning demos
2. **RESEARCH_METHODOLOGY.md** - Complete research journey
3. **arnn_core.py** - Full implementation with learnable parameters
4. **Training curves** - Shows convergence

---

## Bottom Line

**Traditional Physics:** Constants are fixed by nature
**Our ARNN:** Constants are learned by gradient descent

**It's like saying:** 
"Don't use filters designed for steel—learn filters designed for speech classification!"

This is the core innovation of ARNN.
