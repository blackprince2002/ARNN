% Resonant Cavity Simulation - ARNN Frequency Filtering
% Demonstrates how ARNN uses Lorentzian resonance peaks for filtering
% This is what happens inside the ResonantCavity module

clear all; close all; clc;

%% Parameters (matching PyTorch implementation)
L = 1000;                % Signal length
num_modes = 8;           % Number of resonance peaks
fs = 16000;              % Sampling frequency (Hz)

%% Generate input signal (speech-like)
t = linspace(0, 1, L);
% Mix of multiple frequencies (simulating formants in speech)
input_signal = sin(2*pi*100*t) + 0.7*sin(2*pi*300*t) + ...
               0.5*sin(2*pi*600*t) + 0.3*sin(2*pi*1200*t) + ...
               0.2*randn(1,L);
input_signal = input_signal / max(abs(input_signal));

%% Resonance parameters (learnable in ARNN)
resonance_freqs = [150, 350, 700, 1100, 1600, 2200, 3000, 4000];  % Hz
Q_factors = [10, 15, 12, 20, 18, 10, 8, 6];  % Quality factors

%% FFT of input
X = fft(input_signal);
freq = linspace(0, fs/2, floor(L/2));

%% Create Lorentzian resonance filters
figure('Position', [100, 100, 1400, 900]);

% Plot 1: Input signal
subplot(3,3,1)
plot(t, input_signal, 'b-', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Amplitude');
title('Input Signal (Speech-like)');
grid on;

% Plot 2: Input spectrum
subplot(3,3,2)
plot(freq, abs(X(1:floor(L/2))), 'b-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Magnitude');
title('Input Spectrum');
grid on; xlim([0, 5000]);

% Plot 3: Resonance peaks
subplot(3,3,3)
hold on;
colors = jet(num_modes);
resonance_filter = zeros(1, floor(L/2));
for mode = 1:num_modes
    f0 = resonance_freqs(mode);
    Q = Q_factors(mode);
    
    % Lorentzian peak: L(f) = 1 / (1 + Q * (f-f0)²) - matching PyTorch
    lorentzian = 1 ./ (1 + Q * (freq - f0).^2);
    resonance_filter = resonance_filter + lorentzian;
    
    plot(freq, lorentzian, 'Color', colors(mode,:), 'LineWidth', 2);
end
plot(freq, resonance_filter, 'k-', 'LineWidth', 3);
xlabel('Frequency (Hz)'); ylabel('Filter Response');
title('Resonant Cavity - Lorentzian Peaks');
legend(['Modes 1-' num2str(num_modes), 'Combined Filter'], 'Location', 'best');
grid on; xlim([0, 5000]);

% Plot 4: Filtered spectrum
subplot(3,3,4)
X_filtered = X;
% Both X and resonance_filter are row vectors, multiply directly
X_filtered(1:floor(L/2)) = X(1:floor(L/2)) .* resonance_filter;
X_filtered(floor(L/2)+2:end) = conj(X_filtered(floor(L/2):-1:2));
plot(freq, abs(X_filtered(1:floor(L/2))), 'r-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Magnitude');
title('Filtered Spectrum (After Resonance)');
grid on; xlim([0, 5000]);

% Plot 5: Output signal (inverse FFT)
subplot(3,3,5)
output_signal = real(ifft(X_filtered));
plot(t, output_signal, 'r-', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Amplitude');
title('Output Signal (After Resonant Filtering)');
grid on;

% Plot 6: Input vs Output comparison
subplot(3,3,6)
plot(t, input_signal, 'b-', 'LineWidth', 1.5); hold on;
plot(t, output_signal, 'r-', 'LineWidth', 1.5);
legend('Input', 'Output');
xlabel('Time (s)'); ylabel('Amplitude');
title('Before vs After Resonant Cavity');
grid on;

% Plot 7: 3D visualization of resonances
subplot(3,3,[7,8,9])
[F, M] = meshgrid(freq, 1:num_modes);
resonance_3d = zeros(num_modes, length(freq));
for mode = 1:num_modes
    f0 = resonance_freqs(mode);
    Q = Q_factors(mode);
    resonance_3d(mode, :) = 1 ./ (1 + Q^2 * ((freq - f0) / f0).^2);
end
surf(F, M, resonance_3d, 'EdgeColor', 'none');
xlabel('Frequency (Hz)'); ylabel('Mode Number');
zlabel('Response');
title('3D View: All Resonant Modes');
colormap(jet); colorbar;
view(45, 30);
xlim([0, 5000]);

%% Energy analysis
figure('Position', [100, 100, 800, 600]);

subplot(2,2,1)
% Spectrogram-style view
time_steps = 10;
for i = 1:time_steps
    phase_mod = exp(1j * 2*pi * rand());
    % Apply filter to positive frequencies only
    X_mod = X;
    X_mod(1:floor(L/2)) = X(1:floor(L/2)) .* resonance_filter * abs(phase_mod);
    energy_in_mode(i,:) = abs(X_mod(1:floor(L/2)));
end
imagesc(freq, 1:time_steps, energy_in_mode);
xlabel('Frequency (Hz)'); ylabel('Time Step');
title('Energy Flow Through Resonances');
colormap(hot); colorbar;
xlim([0, 5000]);

subplot(2,2,2)
% Q-factor effect
Q_values = [5, 10, 20, 50];
f0_test = 1000;  % Test frequency
hold on;
for q_idx = 1:length(Q_values)
    Q = Q_values(q_idx);
    lorentz = 1 ./ (1 + Q^2 * ((freq - f0_test) / f0_test).^2);
    plot(freq, lorentz, 'LineWidth', 2, 'DisplayName', ['Q = ' num2str(Q)]);
end
xlabel('Frequency (Hz)'); ylabel('Response');
title('Effect of Q-Factor on Resonance Sharpness');
legend('Location', 'best');
grid on; xlim([500, 1500]);

subplot(2,2,3)
% Energy per mode
energy_per_mode = zeros(1, num_modes);
for mode = 1:num_modes
    f0 = resonance_freqs(mode);
    Q = Q_factors(mode);
    lorentzian = 1 ./ (1 + Q^2 * ((freq - f0) / f0).^2);
    filtered = abs(X(1:floor(L/2))) .* lorentzian';
    energy_per_mode(mode) = sum(filtered.^2);
end
bar(1:num_modes, energy_per_mode, 'FaceColor', [0.3 0.6 0.9]);
xlabel('Mode Number'); ylabel('Energy');
title('Energy Captured by Each Resonance Mode');
grid on;

subplot(2,2,4)
% Cumulative frequency response
cumsum_response = cumsum(resonance_filter) / sum(resonance_filter);
plot(freq, cumsum_response, 'b-', 'LineWidth', 2);
xlabel('Frequency (Hz)'); ylabel('Cumulative Response');
title('Cumulative Frequency Coverage');
grid on; xlim([0, 5000]);

disp('Resonant Cavity Simulation Complete!');
disp('This shows how ARNN filters signals using physical resonance.');
fprintf('Peak frequencies: %s\n', mat2str(resonance_freqs));
fprintf('Q-factors: %s\n', mat2str(Q_factors));
