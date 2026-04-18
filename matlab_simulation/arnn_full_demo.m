% Complete ARNN Forward Pass Simulation
% Demonstrates the full architecture: Input → Wave Processing → Resonance → Classification
% This simulates what happens when ARNN processes a speech command

clear all; close all; clc;

%% Parameters
L = 1000;                  % Signal length (reduced from 16000 for speed)
channels = 8;              % Number of wave channels (reduced from 64)
num_blocks = 2;            % Number of ARNN blocks
num_modes = 6;             % Resonance modes per block
fs = 16000;                % Sampling rate

%% Create synthetic "speech command" input
% Simulating a spoken word with formant structure
t = linspace(0, 1, L);
% Formants typical of vowels
F1 = 700;   % First formant
F2 = 1220;  % Second formant
F3 = 2600;  % Third formant

input_audio = sin(2*pi*F1*t) .* exp(-t*1.5) + ...
              0.7*sin(2*pi*F2*t) .* exp(-t*1.2) + ...
              0.4*sin(2*pi*F3*t) .* exp(-t*1.0) + ...
              0.1*randn(1,L);
input_audio = input_audio / max(abs(input_audio));

%% Initialize visualization
figure('Position', [50, 50, 1600, 1000]);
sgtitle('ARNN Forward Pass: Speech Command Processing', 'FontSize', 16, 'FontWeight', 'bold');

% Plot 1: Original input
subplot(4,4,1)
plot(t, input_audio, 'b-', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Amplitude');
title('Input: Speech Command');
grid on;

subplot(4,4,2)
X_input = fft(input_audio);
freq = linspace(0, fs/2, floor(L/2));
plot(freq, abs(X_input(1:floor(L/2))), 'b-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Magnitude');
title('Input Spectrum');
grid on; xlim([0, 4000]);

%% Step 1: Multi-channel excitation (initial wave field creation)
wave_field = zeros(channels, L);
channel_gains = randn(channels, 1) * 0.5 + 1;  % Learnable gains
channel_phases = randn(channels, 1) * 0.1;      % Learnable phases

for ch = 1:channels
    wave_field(ch, :) = input_audio * channel_gains(ch) + channel_phases(ch);
end

subplot(4,4,3)
imagesc(t, 1:channels, wave_field);
xlabel('Time (s)'); ylabel('Channel');
title('Multi-Channel Wave Field');
colormap(jet); colorbar;

subplot(4,4,4)
plot(1:channels, channel_gains, 'ro-', 'MarkerFaceColor', 'r', 'LineWidth', 2);
xlabel('Channel'); ylabel('Gain');
title('Channel Gains (Learnable)');
grid on;

%% ARNN Block Processing
for block = 1:num_blocks
    fprintf('Processing ARNN Block %d/%d...\n', block, num_blocks);
    
    % Wave Operator: Propagate waves
    wave_velocity = 1.0 + 0.1*block;  % Increases with depth
    damping = 0.03 + 0.01*block;
    dt = 0.1;
    num_steps = 3;
    
    wave_field_processed = zeros(channels, L);
    
    for ch = 1:channels
        u_prev = wave_field(ch, :);
        u_curr = u_prev;
        
        for step = 1:num_steps
            % Compute Laplacian
            laplacian = zeros(1, L);
            for i = 2:L-1
                laplacian(i) = u_curr(i+1) - 2*u_curr(i) + u_curr(i-1);
            end
            
            % Wave equation step
            u_next = 2*u_curr - u_prev + wave_velocity^2 * dt^2 * laplacian;
            u_next = u_next * (1 - damping);
            
            u_prev = u_curr;
            u_curr = u_next;
        end
        
        wave_field_processed(ch, :) = u_curr;
    end
    
    % Plot wave processing result
    subplot(4,4,4+block)
    imagesc(t, 1:channels, wave_field_processed);
    xlabel('Time (s)'); ylabel('Channel');
    title(sprintf('After Wave Op (Block %d)', block));
    colormap(jet); colorbar;
    
    % Resonant Cavity: Frequency filtering
    resonance_freqs = [200, 500, 1000, 1500, 2500, 3500] + block*100;
    Q_factors = [12, 15, 10, 8, 6, 5];
    
    wave_field_resonant = zeros(channels, L);
    
    for ch = 1:channels
        X_wave = fft(wave_field_processed(ch, :));
        resonance_filter = zeros(1, floor(L/2));
        
        for mode = 1:num_modes
            f0 = resonance_freqs(mode);
            Q = Q_factors(mode);
            lorentzian = 1 ./ (1 + Q * (freq - f0).^2);
            resonance_filter = resonance_filter + lorentzian;
        end
        
        % Apply filter
        X_filtered = X_wave;
        % Both X_wave and resonance_filter are row vectors, multiply directly
        X_filtered(1:floor(L/2)) = X_wave(1:floor(L/2)) .* resonance_filter;
        X_filtered(floor(L/2)+2:end) = conj(X_filtered(floor(L/2):-1:2));
        
        wave_field_resonant(ch, :) = real(ifft(X_filtered));
    end
    
    % Plot resonance result
    subplot(4,4,8+block)
    imagesc(t, 1:channels, wave_field_resonant);
    xlabel('Time (s)'); ylabel('Channel');
    title(sprintf('After Resonance (Block %d)', block));
    colormap(jet); colorbar;
    
    % Harmonic Mixer: Cross-channel interactions
    wave_field_mixed = zeros(channels, L);
    mix_matrix = randn(channels, channels) * 0.1 + eye(channels);  % Learnable
    
    for ch = 1:channels
        for ch_src = 1:channels
            wave_field_mixed(ch, :) = wave_field_mixed(ch, :) + ...
                mix_matrix(ch, ch_src) * wave_field_resonant(ch_src, :);
        end
        wave_field_mixed(ch, :) = tanh(wave_field_mixed(ch, :));  % Nonlinearity
    end
    
    % Plot mixing result
    subplot(4,4,12+block)
    imagesc(t, 1:channels, wave_field_mixed);
    xlabel('Time (s)'); ylabel('Channel');
    title(sprintf('After Harmonic Mix (Block %d)', block));
    colormap(jet); colorbar;
    
    % Update for next block
    wave_field = wave_field_mixed;
end

%% Global pooling and classification
% Average across time and channels
temporal_features = mean(wave_field, 2);  % [channels x 1]
global_feature = mean(temporal_features);  % Single value

subplot(4,4,15)
bar(1:channels, temporal_features, 'FaceColor', [0.4 0.7 0.3]);
xlabel('Channel'); ylabel('Feature Value');
title('Temporal Features (Pooled)');
grid on;

% Simulate classification (10 classes for speech commands)
num_classes = 10;
class_names = {'yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go'};
W_classify = randn(num_classes, channels) * 0.5;  % Classification weights
b_classify = randn(num_classes, 1) * 0.1;

logits = W_classify * temporal_features + b_classify;
probabilities = exp(logits) / sum(exp(logits));  % Softmax

[max_prob, predicted_class] = max(probabilities);

subplot(4,4,16)
bar(1:num_classes, probabilities, 'FaceColor', [0.9 0.4 0.2]);
xlabel('Class'); ylabel('Probability');
title(sprintf('Classification Output\nPredicted: %s (%.1f%%)', ...
    class_names{predicted_class}, max_prob*100));
set(gca, 'XTick', 1:num_classes, 'XTickLabel', class_names, 'XTickLabelRotation', 45);
grid on;

%% Summary visualization - Energy flow
figure('Position', [100, 100, 1200, 400]);

subplot(1,3,1)
% Input energy spectrum
plot(freq, abs(X_input(1:floor(L/2))).^2, 'b-', 'LineWidth', 2);
xlabel('Frequency (Hz)'); ylabel('Energy');
title('Input Energy Distribution');
grid on; xlim([0, 4000]);

subplot(1,3,2)
% Channel energy after processing
channel_energy = sum(wave_field.^2, 2);
bar(1:channels, channel_energy, 'FaceColor', [0.5 0.5 0.8]);
xlabel('Channel'); ylabel('Total Energy');
title('Energy per Channel (After ARNN)');
grid on;

subplot(1,3,3)
% Classification confidence
bar(1:num_classes, probabilities, 'FaceColor', [0.8 0.3 0.3]);
hold on;
plot([predicted_class predicted_class], [0 max_prob], 'g--', 'LineWidth', 3);
xlabel('Class'); ylabel('Probability');
title(sprintf('Prediction Confidence\n%s: %.1f%%', ...
    class_names{predicted_class}, max_prob*100));
set(gca, 'XTick', 1:num_classes, 'XTickLabel', class_names, 'XTickLabelRotation', 45);
grid on;

fprintf('\n=== ARNN Forward Pass Complete ===\n');
fprintf('Input: Speech-like signal with formants at %d, %d, %d Hz\n', F1, F2, F3);
fprintf('Processed through %d ARNN blocks\n', num_blocks);
fprintf('Final prediction: "%s" with %.1f%% confidence\n', ...
    class_names{predicted_class}, max_prob*100);
fprintf('Total parameters (this demo): ~%d\n', channels*L + num_classes*channels);
fprintf('Full model (PyTorch): 12,317,002 parameters\n');
