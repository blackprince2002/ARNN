% Parameter Comparison Study - Understanding Learnable Parameters
% Shows how different wave physics parameters affect signal processing
% This helps understand what ARNN learns during training

clear all; close all; clc;

%% Test signal (speech-like)
L = 1000;
t = linspace(0, 1, L);
input_signal = sin(2*pi*200*t) + 0.5*sin(2*pi*800*t) + ...
               0.3*sin(2*pi*1500*t) + 0.1*randn(1,L);
input_signal = input_signal / max(abs(input_signal));

%% Test 1: Wave Velocity Comparison
figure('Position', [50, 50, 1400, 900]);
velocities = [0.5, 1.0, 2.0, 5.0];

for v_idx = 1:length(velocities)
    c = velocities(v_idx);
    u_prev = input_signal;
    u_curr = input_signal;
    dt = 0.1;
    damping = 0.05;
    
    % Evolve for 5 steps
    for step = 1:5
        laplacian = zeros(1, L);
        for i = 2:L-1
            laplacian(i) = u_curr(i+1) - 2*u_curr(i) + u_curr(i-1);
        end
        u_next = 2*u_curr - u_prev + c^2 * dt^2 * laplacian;
        u_next = u_next * (1 - damping);
        u_prev = u_curr;
        u_curr = u_next;
    end
    
    subplot(3,4,v_idx)
    plot(t, input_signal, 'b--', 'LineWidth', 1); hold on;
    plot(t, u_curr, 'r-', 'LineWidth', 2);
    title(sprintf('Wave Velocity c = %.1f', c));
    xlabel('Time'); ylabel('Amplitude');
    legend('Input', 'Output', 'Location', 'best');
    grid on; ylim([-2, 2]);
end

%% Test 2: Damping Comparison
dampings = [0, 0.05, 0.15, 0.3];

for d_idx = 1:length(dampings)
    damp = dampings(d_idx);
    u_prev = input_signal;
    u_curr = input_signal;
    c = 1.0;
    dt = 0.1;
    
    for step = 1:5
        laplacian = zeros(1, L);
        for i = 2:L-1
            laplacian(i) = u_curr(i+1) - 2*u_curr(i) + u_curr(i-1);
        end
        u_next = 2*u_curr - u_prev + c^2 * dt^2 * laplacian;
        u_next = u_next * (1 - damp);
        u_prev = u_curr;
        u_curr = u_next;
    end
    
    subplot(3,4,4+d_idx)
    plot(t, input_signal, 'b--', 'LineWidth', 1); hold on;
    plot(t, u_curr, 'r-', 'LineWidth', 2);
    title(sprintf('Damping = %.2f', damp));
    xlabel('Time'); ylabel('Amplitude');
    legend('Input', 'Output', 'Location', 'best');
    grid on; ylim([-2, 2]);
end

%% Test 3: Q-factor (Resonance Sharpness) Comparison
fs = 16000;
freq = linspace(0, fs/2, floor(L/2));
f0 = 1000;  % Resonance frequency
Q_values = [5, 10, 20, 50];

for q_idx = 1:length(Q_values)
    Q = Q_values(q_idx);
    
    % Create Lorentzian filter - matching PyTorch formula
    lorentzian = 1 ./ (1 + Q * (freq - f0).^2);
    
    % Apply filter
    X = fft(input_signal);
    X_filtered = X;
    % Both X and lorentzian are row vectors, so multiply directly
    X_filtered(1:floor(L/2)) = X(1:floor(L/2)) .* lorentzian;
    X_filtered(floor(L/2)+2:end) = conj(X_filtered(floor(L/2):-1:2));
    output_signal = real(ifft(X_filtered));
    
    subplot(3,4,8+q_idx)
    plot(t, input_signal, 'b--', 'LineWidth', 1); hold on;
    plot(t, output_signal, 'r-', 'LineWidth', 2);
    title(sprintf('Q-factor = %d', Q));
    xlabel('Time'); ylabel('Amplitude');
    legend('Input', 'Output', 'Location', 'best');
    grid on; ylim([-2, 2]);
end

sgtitle('Parameter Sensitivity Study - Learnable Parameters in ARNN', ...
    'FontSize', 14, 'FontWeight', 'bold');

%% Figure 2: Frequency Response Comparison
figure('Position', [100, 100, 1400, 700]);

% Different resonance frequency placements
subplot(2,3,1)
resonance_sets = {
    [500, 1000, 1500, 2000],      % Evenly spaced
    [300, 800, 1500, 2800],        % Speech formants
    [200, 600, 1800, 4000],        % Wide spread
    [800, 1000, 1200, 1400]        % Clustered
};
colors = lines(4);
hold on;
for set_idx = 1:length(resonance_sets)
    freqs = resonance_sets{set_idx};
    combined = zeros(1, length(freq));
    for f_idx = 1:length(freqs)
        lorentz = 1 ./ (1 + 10 * (freq - freqs(f_idx)).^2);
        combined = combined + lorentz;
    end
    plot(freq, combined, 'Color', colors(set_idx,:), 'LineWidth', 2);
end
xlabel('Frequency (Hz)'); ylabel('Response');
title('Different Resonance Frequency Placements');
legend('Evenly Spaced', 'Speech Formants', 'Wide Spread', 'Clustered');
grid on; xlim([0, 5000]);

% Number of modes comparison
subplot(2,3,2)
num_modes_list = [2, 4, 8, 16];
base_freq = 500;
hold on;
for n_idx = 1:length(num_modes_list)
    n_modes = num_modes_list(n_idx);
    freqs = linspace(200, 4000, n_modes);
    combined = zeros(1, length(freq));
    for f_idx = 1:n_modes
        lorentz = 1 ./ (1 + 10 * (freq - freqs(f_idx)).^2);
        combined = combined + lorentz;
    end
    plot(freq, combined, 'LineWidth', 2, 'DisplayName', sprintf('%d modes', n_modes));
end
xlabel('Frequency (Hz)'); ylabel('Response');
title('Effect of Number of Resonance Modes');
legend('Location', 'best');
grid on; xlim([0, 5000]);

% Wave velocity effect on frequency
subplot(2,3,3)
velocities = [0.5, 1.0, 2.0, 4.0];
hold on;
for v_idx = 1:length(velocities)
    c = velocities(v_idx);
    % Simulate wave operator frequency response (approximate)
    wave_response = 1 ./ (1 + (freq / (c * 1000)).^2);
    plot(freq, wave_response, 'LineWidth', 2, 'DisplayName', sprintf('c = %.1f', c));
end
xlabel('Frequency (Hz)'); ylabel('Response');
title('Wave Velocity Effect on Frequency Response');
legend('Location', 'best');
grid on; xlim([0, 5000]);

% Mix: Low vs High Q-factors
subplot(2,3,4)
Q_low = 5;
Q_high = 50;
freqs_test = [500, 1500, 2500];
combined_low = zeros(1, length(freq));
combined_high = zeros(1, length(freq));
for f_idx = 1:length(freqs_test)
    lorentz_low = 1 ./ (1 + Q_low * (freq - freqs_test(f_idx)).^2);
    lorentz_high = 1 ./ (1 + Q_high * (freq - freqs_test(f_idx)).^2);
    combined_low = combined_low + lorentz_low;
    combined_high = combined_high + lorentz_high;
end
plot(freq, combined_low, 'b-', 'LineWidth', 2); hold on;
plot(freq, combined_high, 'r-', 'LineWidth', 2);
xlabel('Frequency (Hz)'); ylabel('Response');
title('Broad vs Sharp Resonances');
legend(sprintf('Low Q (%d)', Q_low), sprintf('High Q (%d)', Q_high));
grid on; xlim([0, 4000]);

% Energy distribution
subplot(2,3,5)
X_input = fft(input_signal);
test_resonances = [500, 1000, 2000];
energies = zeros(1, length(test_resonances));
for r_idx = 1:length(test_resonances)
    f0 = test_resonances(r_idx);
    Q = 15;
    lorentz = 1 ./ (1 + Q * (freq - f0).^2);
    % Both are row vectors, multiply directly
    X_filt = abs(X_input(1:floor(L/2))) .* lorentz;
    energies(r_idx) = sum(X_filt.^2);
end
bar(test_resonances, energies, 'FaceColor', [0.4 0.6 0.8]);
xlabel('Resonance Frequency (Hz)'); ylabel('Captured Energy');
title('Energy Captured by Different Resonances');
grid on;

% Combined effect visualization
subplot(2,3,6)
% Simulate "learned" vs "initialized" parameters
init_freqs = linspace(200, 4000, 8);
learned_freqs = [300, 700, 1200, 1800, 2400, 3100, 3800, 4500];  % Speech-optimized

combined_init = zeros(1, length(freq));
combined_learned = zeros(1, length(freq));
for f_idx = 1:8
    lorentz_init = 1 ./ (1 + 10 * (freq - init_freqs(f_idx)).^2);
    lorentz_learned = 1 ./ (1 + 15 * (freq - learned_freqs(f_idx)).^2);
    combined_init = combined_init + lorentz_init;
    combined_learned = combined_learned + lorentz_learned;
end
plot(freq, combined_init, 'k--', 'LineWidth', 2); hold on;
plot(freq, combined_learned, 'g-', 'LineWidth', 3);
xlabel('Frequency (Hz)'); ylabel('Response');
title('Initialized vs Learned Resonances');
legend('Initialized (uniform)', 'Learned (speech-optimized)', 'Location', 'best');
grid on; xlim([0, 5000]);

sgtitle('Frequency Response Analysis - Understanding Learnable Resonances', ...
    'FontSize', 14, 'FontWeight', 'bold');

%% Summary table
fprintf('\n=== ARNN Learnable Parameters Summary ===\n\n');
fprintf('1. WAVE OPERATOR:\n');
fprintf('   - Wave velocity (c): Controls propagation speed\n');
fprintf('     Higher c → Faster wave spread → Broader frequency response\n');
fprintf('   - Damping coefficient: Controls energy decay\n');
fprintf('     Higher damping → Faster signal decay → Low-pass effect\n\n');

fprintf('2. RESONANT CAVITY:\n');
fprintf('   - Resonance frequencies: Which frequencies to amplify\n');
fprintf('     Speech: typically 300-3500 Hz (formant regions)\n');
fprintf('   - Q-factors: How sharp/selective each resonance is\n');
fprintf('     Low Q (5-10) → Broad, forgiving\n');
fprintf('     High Q (20-50) → Sharp, selective\n\n');

fprintf('3. HARMONIC MIXER:\n');
fprintf('   - Mix matrix: How channels interact\n');
fprintf('     Diagonal → Independent channels\n');
fprintf('     Off-diagonal → Cross-channel coupling\n\n');

fprintf('What ARNN learns during training:\n');
fprintf('- Optimal resonance frequencies for each class\n');
fprintf('- Q-factors that balance selectivity vs robustness\n');
fprintf('- Wave velocities that capture temporal patterns\n');
fprintf('- Channel mixing patterns for feature combinations\n\n');

fprintf('Run this script to see how each parameter affects signal processing!\n');
