% STEP 3b: Resonance as Frequency Filter (ANIMATED)
% Shows that resonance = attention mechanism for frequencies
% Animated resonance frequency sweeping demonstration

clear all; close all; clc;

fprintf('=== STEP 3b: Resonance = Attention for Frequencies (ANIMATED) ===\n');
fprintf('Watch resonance select different frequencies!\n\n');

%% Parameters
L = 1000;              % Signal length
fs = 1000;             % Sampling rate (Hz)
t = (0:L-1) / fs;      % Time vector

%% Create input signal: Mix of multiple frequencies
f1 = 50;   % Low frequency
f2 = 150;  % Target frequency (will resonate)
f3 = 200;  % High frequency
f4 = 300;  % Very high frequency

input_signal = sin(2*pi*f1*t) + ...
               sin(2*pi*f2*t) + ...
               sin(2*pi*f3*t) + ...
               sin(2*pi*f4*t) + ...
               0.2*randn(1,L);  % Noise

input_signal = input_signal / max(abs(input_signal));

%% FFT of input
X = fft(input_signal);
freq = (0:L-1) * (fs/L);  % Frequency axis

%% Setup figure for animation
figure('Position', [100, 100, 1400, 900]);

%% Animation: Resonance frequency sweeping from 50 to 350 Hz
num_steps = 50;  % Animation steps
f0_sweep = linspace(50, 350, num_steps);  % Sweep resonant frequency
Q = 8;  % Lower Q for animation (broader filter = always visible output)

fprintf('Animating resonance frequency sweep...\n');

for step = 1:num_steps
    f0 = f0_sweep(step);
    
    %% Compute Lorentzian filter at current f0
    delta_f = freq - f0;
    lorentzian_filter = 1 ./ (1 + Q * delta_f.^2);
    
    % Normalize to sum=1 (proper attention weights)
    lorentzian_filter = lorentzian_filter / sum(lorentzian_filter);
    
    %% Apply filter
    X_filtered = X .* lorentzian_filter;
    filtered_signal = real(ifft(X_filtered));
    
    % Normalize filtered signal for visibility
    if max(abs(filtered_signal)) > 0
        filtered_signal = filtered_signal / max(abs(filtered_signal)) * 0.8;
    end
    
    %% Compute energy at each input frequency
    energy_f1 = sum(abs(X_filtered(abs(freq - f1) < 5)));
    energy_f2 = sum(abs(X_filtered(abs(freq - f2) < 5)));
    energy_f3 = sum(abs(X_filtered(abs(freq - f3) < 5)));
    energy_f4 = sum(abs(X_filtered(abs(freq - f4) < 5)));
    
    %% Visualization
    
    % Input spectrum with moving resonance filter
    subplot(3,3,[1,2])
    plot(freq(1:500), abs(X(1:500)), 'b-', 'LineWidth', 1.5); hold on;
    plot(freq(1:500), lorentzian_filter(1:500)*max(abs(X(1:500)))*0.8, 'r-', 'LineWidth', 3);
    
    % Mark input frequencies
    xline(f1, 'k--', sprintf('%dHz', f1), 'LineWidth', 1);
    xline(f2, 'k--', sprintf('%dHz', f2), 'LineWidth', 1);
    xline(f3, 'k--', sprintf('%dHz', f3), 'LineWidth', 1);
    xline(f4, 'k--', sprintf('%dHz', f4), 'LineWidth', 1);
    
    % Mark current resonance
    plot(f0, max(abs(X(1:500)))*0.8, 'ro', 'MarkerSize', 15, 'MarkerFaceColor', 'r');
    hold off;
    
    xlabel('Frequency (Hz)', 'FontSize', 11);
    ylabel('Magnitude', 'FontSize', 11);
    title(sprintf('Resonance at f₀ = %.1f Hz (Step %d/%d)', f0, step, num_steps), 'FontSize', 12, 'FontWeight', 'bold');
    legend('Input Spectrum', 'Resonance Filter', 'Location', 'northeast', 'FontSize', 9);
    grid on;
    xlim([0, 400]);
    
    % Output spectrum (after filtering)
    subplot(3,3,3)
    plot(freq(1:500), abs(X_filtered(1:500)), 'r-', 'LineWidth', 2);
    xlabel('Frequency (Hz)', 'FontSize', 11);
    ylabel('Magnitude', 'FontSize', 11);
    title('Filtered Spectrum', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    xlim([0, 400]);
    ylim([0, max(abs(X_filtered))*1.2]);
    text(250, max(abs(X_filtered))*1.1, sprintf('Peak at %.1f Hz', f0), 'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold');
    
    % Time domain signals comparison
    subplot(3,3,[4,5])
    plot(t(1:200), input_signal(1:200), 'b-', 'LineWidth', 1.5); hold on;
    plot(t(1:200), filtered_signal(1:200), 'r-', 'LineWidth', 2);
    hold off;
    xlabel('Time (s)', 'FontSize', 11);
    ylabel('Amplitude', 'FontSize', 11);
    title('Time Domain: Input vs Filtered', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Input (mixed)', 'Output (filtered)', 'Location', 'best', 'FontSize', 9);
    grid on;
    
    % Energy bar chart (attention weights)
    subplot(3,3,6)
    energies = [energy_f1, energy_f2, energy_f3, energy_f4];
    bar([f1, f2, f3, f4], energies, 'FaceColor', [0.8 0.3 0.3]);
    xlabel('Frequency (Hz)', 'FontSize', 11);
    ylabel('Selected Energy', 'FontSize', 11);
    title('Attention Weights (Energy per Frequency)', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    xlim([0, 350]);
    % Highlight which frequency is most selected
    [max_energy, max_idx] = max(energies);
    freq_list = [f1, f2, f3, f4];
    text(200, max_energy*1.1, sprintf('Most attended: %.0f Hz', freq_list(max_idx)), ...
        'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
    
    % Lorentzian formula visualization
    subplot(3,3,7)
    freq_range = linspace(0, 400, 1000);
    delta_f_range = freq_range - f0;
    lorentz_curve = 1 ./ (1 + Q * delta_f_range.^2);
    lorentz_curve = lorentz_curve / sum(lorentz_curve) * 1000;  % Normalize and scale for visibility
    plot(freq_range, lorentz_curve, 'r-', 'LineWidth', 3);
    xlabel('Frequency (Hz)', 'FontSize', 11);
    ylabel('Attention Weight', 'FontSize', 11);
    title('Lorentzian Filter (Normalized)', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    text(200, max(lorentz_curve)*0.9, sprintf('H = 1/(1+Q×Δf²)'), 'FontSize', 10, 'Color', 'blue', 'FontWeight', 'bold');
    text(200, max(lorentz_curve)*0.75, sprintf('Normalized: ∑H = 1'), 'FontSize', 10, 'Color', 'magenta', 'FontWeight', 'bold');
    text(200, max(lorentz_curve)*0.6, sprintf('Q = %d', Q), 'FontSize', 10, 'Color', 'blue');
    
    % Progress indicator
    subplot(3,3,8)
    progress = (step / num_steps) * 100;
    barh(1, progress, 'FaceColor', [0.8 0.3 0.3]); hold on;
    barh(1, 100-progress, 'FaceColor', [0.9, 0.9, 0.9]);
    hold off;
    xlim([0, 100]);
    ylim([0.5, 1.5]);
    set(gca, 'YTick', []);
    xlabel('Progress (%)', 'FontSize', 11);
    title(sprintf('Frequency Sweep: %.1f%%', progress), 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    text(50, 1, sprintf('f₀ = %.1f Hz', f0), 'HorizontalAlignment', 'center', 'FontWeight', 'bold');
    
    % Key insight
    subplot(3,3,9)
    axis off;
    text(0.05, 0.95, 'RESONANCE =', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'blue');
    text(0.05, 0.82, 'ATTENTION!', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'red');
    
    text(0.05, 0.65, '• Selects f₀', 'FontSize', 10);
    text(0.05, 0.53, '• Suppresses others', 'FontSize', 10);
    text(0.05, 0.41, '• Q = selectivity', 'FontSize', 10);
    
    text(0.05, 0.25, 'LEARNABLE:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'magenta');
    text(0.08, 0.15, '→ f₀ (what freq)', 'FontSize', 9);
    text(0.08, 0.05, '→ Q (how sharp)', 'FontSize', 9);
    
    sgtitle(sprintf('STEP 3b: Resonance as Frequency-Selective Attention (Frame %d/%d)', step, num_steps), ...
        'FontSize', 15, 'FontWeight', 'bold');
    
    drawnow;
    pause(0.1);  % Animation speed
end

fprintf('Animation complete! Showing final analysis...\n');
pause(1.0);

fprintf('Animation complete! Showing final analysis...\n');
pause(1.0);

%% Final analysis: Resonance tuned to f2 = 150Hz
f0_final = 150;  % Target frequency
Q_values = [5, 20, 50];  % Different Q factors

figure('Position', [150, 150, 1400, 800]);

% Input spectrum
subplot(2,4,1)
plot(freq(1:500), abs(X(1:500)), 'b-', 'LineWidth', 2);
hold on;
xline(f1, 'k--', sprintf('%dHz', f1), 'LineWidth', 1);
xline(f2, 'g--', sprintf('%dHz', f2), 'LineWidth', 2);
xline(f3, 'k--', sprintf('%dHz', f3), 'LineWidth', 1);
xline(f4, 'k--', sprintf('%dHz', f4), 'LineWidth', 1);
hold off;
xlabel('Frequency (Hz)', 'FontSize', 11);
ylabel('Magnitude', 'FontSize', 11);
title('Input: 4 Frequencies Mixed', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(250, max(abs(X(1:500)))*0.9, 'All frequencies present', 'FontSize', 9, 'Color', 'blue', 'FontWeight', 'bold');

% Q factor comparison
subplot(2,4,[2,3])
hold on;
colors = {'b-', 'g-', 'r-'};
for q_idx = 1:length(Q_values)
    Q_current = Q_values(q_idx);
    delta_f_plot = freq - f0_final;
    lorentz_plot = 1 ./ (1 + Q_current * delta_f_plot.^2);
    
    % Normalize to sum=1 (proper attention distribution)
    lorentz_plot = lorentz_plot / sum(lorentz_plot);
    
    plot(freq(1:500), lorentz_plot(1:500), colors{q_idx}, 'LineWidth', 2.5, ...
        'DisplayName', sprintf('Q=%d', Q_current));
end
xline(f0_final, 'g--', sprintf('f₀=%dHz', f0_final), 'LineWidth', 2);
hold off;
xlabel('Frequency (Hz)', 'FontSize', 11);
ylabel('Normalized Attention Weight', 'FontSize', 11);
title('Effect of Q Factor (Selectivity)', 'FontSize', 12, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 10);
grid on;
text(250, 0.9*max(ylim), '✓ All Q normalized: ∑weight = 1', 'FontSize', 10, 'Color', 'magenta', 'FontWeight', 'bold');
text(250, 0.8*max(ylim), 'Higher Q = Sharper selection', 'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold');

% Filtered outputs with different Q
subplot(2,4,4)
% Compute filtered signals for each Q
filtered_signals = cell(1, 3);
energies_matrix = zeros(3, 4);  % 3 Q values, 4 frequencies

for q_idx = 1:length(Q_values)
    Q_current = Q_values(q_idx);
    delta_f_tmp = freq - f0_final;
    lorentz_tmp = 1 ./ (1 + Q_current * delta_f_tmp.^2);
    
    % Normalize to sum=1 (each Q gets same total energy)
    lorentz_tmp = lorentz_tmp / sum(lorentz_tmp);
    
    X_filt_tmp = X .* lorentz_tmp;
    filtered_signals{q_idx} = real(ifft(X_filt_tmp));
    
    % Compute energy at each frequency
    energies_matrix(q_idx, 1) = sum(abs(X_filt_tmp(abs(freq - f1) < 5)));
    energies_matrix(q_idx, 2) = sum(abs(X_filt_tmp(abs(freq - f2) < 5)));
    energies_matrix(q_idx, 3) = sum(abs(X_filt_tmp(abs(freq - f3) < 5)));
    energies_matrix(q_idx, 4) = sum(abs(X_filt_tmp(abs(freq - f4) < 5)));
end

% Plot time domain comparison
plot(t(1:200), filtered_signals{1}(1:200), 'b-', 'LineWidth', 1.5); hold on;
plot(t(1:200), filtered_signals{2}(1:200), 'g-', 'LineWidth', 1.5);
plot(t(1:200), filtered_signals{3}(1:200), 'r-', 'LineWidth', 1.5);
hold off;
xlabel('Time (s)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
title('Filtered Signals (Different Q)', 'FontSize', 12, 'FontWeight', 'bold');
legend(sprintf('Q=%d', Q_values(1)), sprintf('Q=%d', Q_values(2)), sprintf('Q=%d', Q_values(3)), ...
    'Location', 'best', 'FontSize', 9);
grid on;

% Attention weights (energy distribution) - Q=20
subplot(2,4,5)
Q_display = 20;
delta_f_display = freq - f0_final;
lorentz_display = 1 ./ (1 + Q_display * delta_f_display.^2);

% Normalize to sum=1 (proper attention distribution)
lorentz_display = lorentz_display / sum(lorentz_display);

X_filt_display = X .* lorentz_display;

energy_display = [
    sum(abs(X_filt_display(abs(freq - f1) < 5))), ...
    sum(abs(X_filt_display(abs(freq - f2) < 5))), ...
    sum(abs(X_filt_display(abs(freq - f3) < 5))), ...
    sum(abs(X_filt_display(abs(freq - f4) < 5)))
];

bar([f1, f2, f3, f4], energy_display, 'FaceColor', [0.2 0.6 0.8]);
xlabel('Frequency (Hz)', 'FontSize', 11);
ylabel('Energy (Attention Weight)', 'FontSize', 11);
title(sprintf('Attention Distribution (Q=%d, f₀=%dHz)', Q_display, f0_final), 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(f2, energy_display(2)*1.15, sprintf('%.1f%% energy', 100*energy_display(2)/sum(energy_display)), ...
    'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'Color', 'green');

% Selectivity analysis
subplot(2,4,6)
% Normalize energies to show selectivity
energies_normalized = energies_matrix ./ sum(energies_matrix, 2);
bar(energies_normalized');
set(gca, 'XTickLabel', {sprintf('%dHz', f1), sprintf('%dHz', f2), sprintf('%dHz', f3), sprintf('%dHz', f4)});
xlabel('Frequency', 'FontSize', 11);
ylabel('Normalized Energy', 'FontSize', 11);
title('Selectivity: Higher Q → More Focused', 'FontSize', 12, 'FontWeight', 'bold');
legend(sprintf('Q=%d', Q_values(1)), sprintf('Q=%d', Q_values(2)), sprintf('Q=%d', Q_values(3)), ...
    'Location', 'best', 'FontSize', 9);
grid on;

% Final filtered signal (Q=20, f0=150Hz)
subplot(2,4,7)
final_filtered = filtered_signals{2};  % Q=20
plot(t(1:300), input_signal(1:300), 'b-', 'LineWidth', 1.5); hold on;
plot(t(1:300), final_filtered(1:300), 'r-', 'LineWidth', 2.5);
hold off;
xlabel('Time (s)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
title('Before & After Resonance', 'FontSize', 12, 'FontWeight', 'bold');
legend('Input (mixed)', 'Output (150Hz)', 'Location', 'best', 'FontSize', 9);
grid on;
text(0.15, max(final_filtered)*0.9, '✓ Selected 150Hz!', 'FontSize', 10, 'Color', 'green', 'FontWeight', 'bold');

% Key insight panel
subplot(2,4,8)
axis off;
text(0.05, 0.95, 'PROOF:', 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'blue');
text(0.05, 0.82, 'Resonance = Attention', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'red');

text(0.05, 0.65, 'Physics:', 'FontSize', 11, 'FontWeight', 'bold');
text(0.08, 0.54, '• Amplifies f₀', 'FontSize', 9);
text(0.08, 0.45, '• Suppresses others', 'FontSize', 9);
text(0.08, 0.36, '• Q = selectivity', 'FontSize', 9);

text(0.05, 0.22, 'Neural Networks:', 'FontSize', 11, 'FontWeight', 'bold');
text(0.08, 0.11, '• Focus on important', 'FontSize', 9);
text(0.08, 0.02, '• Ignore irrelevant', 'FontSize', 9);
text(0.08, -0.07, '• Weights = importance', 'FontSize', 9);

sgtitle('Final Summary: Resonance as Frequency-Selective Attention', 'FontSize', 15, 'FontWeight', 'bold');

%% Quantitative analysis
fprintf('\n=== QUANTITATIVE ANALYSIS ===\n');
fprintf('Resonance at f₀ = %d Hz, Q = %d\n', f0_final, Q_display);
fprintf('✓ All filters normalized: ∑weight = 1 (proper attention)\n\n');

fprintf('Energy distribution (attention weights):\n');
fprintf('  %d Hz: %.2f%% (suppressed)\n', f1, 100*energy_display(1)/sum(energy_display));
fprintf('  %d Hz: %.2f%% (SELECTED!) ← Resonance\n', f2, 100*energy_display(2)/sum(energy_display));
fprintf('  %d Hz: %.2f%% (suppressed)\n', f3, 100*energy_display(3)/sum(energy_display));
fprintf('  %d Hz: %.2f%% (suppressed)\n', f4, 100*energy_display(4)/sum(energy_display));

fprintf('\nSelectivity ratio (f₂ energy / others): %.2f:1\n', ...
    energy_display(2) / mean([energy_display(1), energy_display(3), energy_display(4)]));

fprintf('\n✓ Step 3b complete!\n');
fprintf('Key finding: Resonance ≡ Attention for frequency domain\n');
fprintf('   → Lorentzian filter selectively amplifies frequencies\n');
fprintf('   → f₀ and Q can be LEARNABLE parameters\n\n');
fprintf('Next: Step 3c - Learnable parameters\n');
