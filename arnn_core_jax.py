"""
Acoustic Resonance Neural Networks (ARNN) - JAX Implementation
Pure functional wave equation dynamics with automatic GPU support

JAX advantages for ARNN:
- Pure functions (no nn.Module boilerplate)
- @jit compilation (faster even on CPU)
- Automatic GPU/TPU with same code
- Natural for physics-based operations
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
from jax import random
import numpy as np
from typing import Dict, Tuple
from functools import partial


def init_wave_operator(key, channels: int, signal_length: int, wave_steps: int = 5) -> Dict:
    """Initialize wave operator parameters"""
    key1, key2, key3 = random.split(key, 3)
    
    return {
        'wave_velocity': random.uniform(key1, (channels, 1), minval=0.1, maxval=0.6),
        'damping': jnp.ones((channels, 1)) * 0.05,
        'velocity_init': random.normal(key2, (channels, signal_length)) * 0.01,
        # Don't store wave_steps in params - use as constant
    }


@partial(jit, static_argnums=(2,))
def wave_operator(u_init: jnp.ndarray, params: Dict, wave_steps: int = 5) -> jnp.ndarray:
    """
    Pure wave equation solver: ∂²u/∂t² = c²∇²u - damping*∂u/∂t
    
    Args:
        u_init: [batch, channels, signal_length] - initial wave amplitude
        params: Dictionary with wave_velocity, damping, velocity_init, wave_steps
    
    Returns:
        Evolved wave field after wave_steps iterations
    """
    B, C, L = u_init.shape
    
    # Initialize fields
    u = u_init
    v = jnp.broadcast_to(params['velocity_init'][None, :, :], (B, C, L))
    
    dt = 0.1
    dx = 1.0
    
    # Evolve wave equation
    def step_fn(carry, _):
        u, v = carry
        
        # Compute spatial derivative (∇²u) using finite differences
        # Pad boundaries
        u_padded = jnp.pad(u, ((0, 0), (0, 0), (1, 1)), mode='edge')
        u_xx = (u_padded[:, :, :-2] + u_padded[:, :, 2:] - 2 * u) / (dx ** 2)
        
        # Wave equation: a = c² * u_xx - damping * v
        c_squared = params['wave_velocity'] ** 2
        acceleration = c_squared * u_xx - params['damping'] * v
        
        # Update (Velocity Verlet integration)
        v_new = v + acceleration * dt
        u_new = u + v_new * dt
        
        return (u_new, v_new), None
    
    (u_final, _), _ = jax.lax.scan(step_fn, (u, v), None, length=wave_steps)
    
    return u_final


def init_resonant_cavity(key, channels: int, signal_length: int, num_modes: int = 8) -> Dict:
    """Initialize resonant cavity parameters"""
    key1, key2 = random.split(key, 2)
    
    return {
        'resonant_freqs': jnp.linspace(0, jnp.pi, num_modes),
        'quality_factors': jnp.ones(num_modes) * 10.0,
        'mode_weights': random.normal(key1, (channels, num_modes)) * 0.1,
    }


@jit
def resonant_cavity(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    Apply resonant filtering - like tuning forks responding to frequencies
    
    Args:
        x: [batch, channels, signal_length]
        params: Dictionary with resonant parameters
    
    Returns:
        Resonance-filtered signal
    """
    B, C, L = x.shape
    
    # FFT to frequency domain
    x_fft = jnp.fft.rfft(x, axis=-1)
    freqs = jnp.fft.rfftfreq(L, d=1.0)
    
    # Compute resonance response (Lorentzian peaks at resonant frequencies)
    def compute_mode_response(mode_idx):
        f0 = params['resonant_freqs'][mode_idx]
        Q = params['quality_factors'][mode_idx]
        
        # Lorentzian resonance: 1 / (1 + Q * (f - f0)²)
        delta_f = freqs - f0
        peak = 1.0 / (1.0 + Q * delta_f ** 2)
        
        # Channel weights
        weights = params['mode_weights'][:, mode_idx].reshape(1, C, 1)
        
        return weights * peak.reshape(1, 1, -1)
    
    # Sum all mode responses
    num_modes = params['resonant_freqs'].shape[0]
    resonance_response = sum(compute_mode_response(i) for i in range(num_modes))
    
    # Apply filtering
    x_filtered = x_fft * resonance_response
    
    # Back to time domain
    x_out = jnp.fft.irfft(x_filtered, n=L, axis=-1)
    
    return x_out


def init_harmonic_mixer(key, channels: int) -> Dict:
    """Initialize harmonic mixer parameters"""
    return {
        'weights': random.normal(key, (channels, channels)) * jnp.sqrt(2.0 / channels),
        'bias': jnp.zeros(channels)
    }


@jit
def harmonic_mixer(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    Mix harmonics across channels
    
    Args:
        x: [batch, channels, signal_length]
        params: Dictionary with weights and bias
    
    Returns:
        Mixed signal with nonlinearity
    """
    # Transpose for einsum: [batch, signal_length, channels]
    x_T = jnp.transpose(x, (0, 2, 1))
    
    # Linear mixing: [batch, signal_length, channels] @ [channels, channels]
    mixed = jnp.einsum('bsc,cd->bsd', x_T, params['weights'])
    mixed = mixed + params['bias'].reshape(1, 1, -1)
    
    # Nonlinearity (smooth alternative to ReLU)
    mixed = jnp.tanh(mixed)
    
    # Transpose back: [batch, channels, signal_length]
    return jnp.transpose(mixed, (0, 2, 1))


def init_arnn_block(key, channels: int, signal_length: int) -> Dict:
    """Initialize one ARNN block (wave + resonance + mixer)"""
    k1, k2, k3 = random.split(key, 3)
    
    return {
        'wave': init_wave_operator(k1, channels, signal_length),
        'resonance': init_resonant_cavity(k2, channels, signal_length),
        'mixer': init_harmonic_mixer(k3, channels)
    }


@jit
def arnn_block(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """One ARNN block: wave propagation → resonance → harmonic mixing"""
    x = wave_operator(x, params['wave'], wave_steps=5)
    x = resonant_cavity(x, params['resonance'])
    x = harmonic_mixer(x, params['mixer'])
    return x


def init_arnn_model(key, input_length: int, num_classes: int, 
                    channels: int = 16, num_blocks: int = 3) -> Dict:
    """
    Initialize full ARNN model
    
    Architecture: Input → Expand → [ARNN Blocks] × N → Pool → Classify
    """
    keys = random.split(key, num_blocks + 3)
    
    # Input expansion (like CNN's first conv) - weights shape [channels]
    expand_params = {
        'weights': random.normal(keys[0], (channels,)) * 0.1,
        'bias': jnp.zeros(channels)
    }
    
    # ARNN blocks
    blocks = [init_arnn_block(keys[i+1], channels, input_length) 
              for i in range(num_blocks)]
    
    # Classifier head
    classifier_params = {
        'weights': random.normal(keys[-1], (channels, num_classes)) * jnp.sqrt(2.0 / channels),
        'bias': jnp.zeros(num_classes)
    }
    
    return {
        'expand': expand_params,
        'blocks': blocks,
        'classifier': classifier_params,
    }


@jit
def arnn_model(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    Full ARNN forward pass
    
    Args:
        x: [batch, signal_length] - raw input signals
        params: Full model parameters
    
    Returns:
        [batch, num_classes] - logits
    """
    # Expand to channels: [batch, signal_length] → [batch, channels, signal_length]
    # Broadcast: [batch, 1, signal] * [channels] → [batch, channels, signal]
    x_expanded = x[:, None, :] * params['expand']['weights'][None, :, None]
    x_expanded = x_expanded + params['expand']['bias'][None, :, None]
    
    # Apply ARNN blocks
    x_features = x_expanded
    for block_params in params['blocks']:
        x_features = arnn_block(x_features, block_params)
    
    # Global average pooling: [batch, channels, signal_length] → [batch, channels]
    x_pooled = jnp.mean(x_features, axis=-1)
    
    # Classifier: [batch, channels] → [batch, num_classes]
    logits = jnp.dot(x_pooled, params['classifier']['weights']) + params['classifier']['bias']
    
    return logits


# Loss function
@jit
def cross_entropy_loss(params: Dict, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Cross-entropy loss for classification"""
    logits = arnn_model(x, params)
    # Ensure y is treated as non-differentiable integer labels
    y = jax.lax.stop_gradient(y).astype(jnp.int32)
    num_classes = logits.shape[-1]
    one_hot_labels = jax.nn.one_hot(y, num_classes).astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    loss = -jnp.mean(jnp.sum(one_hot_labels * log_probs, axis=-1))
    return loss


# Accuracy metric
@jit
def accuracy(params: Dict, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Compute classification accuracy"""
    logits = arnn_model(x, params)
    predictions = jnp.argmax(logits, axis=-1)
    return jnp.mean(predictions == y)


# Training step
@jit
def train_step(params: Dict, opt_state, x: jnp.ndarray, y: jnp.ndarray, learning_rate: float):
    """Single training step with gradient descent"""
    # Use argnums=0 to only differentiate w.r.t. params (not x or y)
    # allow_int=True to allow integer labels
    loss, grads = jax.value_and_grad(cross_entropy_loss, argnums=0, allow_int=True)(params, x, y)
    
    # Simple SGD update  
    # Skip float0 gradients (from integer values like 'num_blocks')
    def update_leaf(p, g):
        # Check if gradient is float0 (gradient of integer)
        if hasattr(g, 'dtype') and str(g.dtype) == 'float0':
            return p  # Don't update non-differentiable params
        return p - learning_rate * g
    
    params_new = jax.tree_util.tree_map(update_leaf, params, grads)
    
    return params_new, loss


# Utility: count parameters
def count_parameters(params: Dict) -> int:
    """Count total trainable parameters"""
    return sum(x.size for x in jax.tree_util.tree_leaves(params) 
               if isinstance(x, jnp.ndarray))


# Create model factory (similar to PyTorch's function)
def create_arnn_small(input_length: int, num_classes: int, seed: int = 42) -> Dict:
    """
    Create small ARNN model (similar to arnn_small in PyTorch version)
    
    Args:
        input_length: Signal length
        num_classes: Number of output classes
        seed: Random seed
    
    Returns:
        Initialized model parameters
    """
    key = random.PRNGKey(seed)
    params = init_arnn_model(key, input_length, num_classes, channels=16, num_blocks=3)
    
    num_params = count_parameters(params)
    print(f"ARNN JAX Model: {num_params:,} parameters")
    
    return params


if __name__ == "__main__":
    # Test the model
    print("Testing ARNN JAX implementation...")
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print()
    
    # Create model
    params = create_arnn_small(input_length=1024, num_classes=10)
    
    # Test forward pass
    key = random.PRNGKey(0)
    x_test = random.normal(key, (4, 1024))  # Batch of 4 signals
    y_test = jnp.array([0, 1, 2, 3])
    
    print("\nTesting forward pass...")
    logits = arnn_model(x_test, params)
    print(f"Input shape: {x_test.shape}")
    print(f"Output shape: {logits.shape}")
    
    print("\nTesting loss...")
    loss_val = cross_entropy_loss(params, x_test, y_test)
    print(f"Loss: {loss_val:.4f}")
    
    print("\nTesting accuracy...")
    acc_val = accuracy(params, x_test, y_test)
    print(f"Accuracy: {acc_val:.2%}")
    
    print("\n✓ JAX ARNN implementation working!")
    print("\n🚀 Advantages over PyTorch:")
    print("  - Pure functions (no nn.Module boilerplate)")
    print("  - @jit compilation (faster execution)")
    print("  - Same code works on GPU/TPU")
    print("  - Natural for physics-based operations")
