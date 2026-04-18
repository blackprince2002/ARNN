% STEP 1: Audio is Fundamentally Waves
% Demonstrates that audio signals are wave phenomena
% Shows the limitation of treating audio as images (spectrograms)

clear all; close all; clc;

fprintf('=== STEP 1: Audio is Waves ===\n');
fprintf('Demonstrating the wave nature of sound\n\n');

%% Create a simple audio signal (synthetic speech-like)
fs = 16000;  % Sampling rate (Hz)
duration = 0.5;  % 0.5 seconds
t = 0:1/fs:duration;

% Simulate a speech-like signal: fundamental + harmonics
f0 = 150;  % Fundamental frequency (Hz) - typical male voice
audio = sin(2*pi*f0*t) + ...           % Fundamental
        0.5*sin(2*pi*2*f0*t) + ...     % 2nd harmonic
        0.3*sin(2*pi*3*f0*t) + ...     % 3rd harmonic
        0.2*sin(2*pi*4*f0*t);          % 4th harmonic

% Add some amplitude modulation (like speech envelope)
envelope = 0.5 + 0.5*sin(2*pi*5*t);
audio = audio .* envelope;

% Normalize
audio = audio / max(abs(audio));

%% Visualization
figure('Position', [100, 100, 1200, 700]);

% Plot 1: Time domain - This IS a wave!
subplot(3,2,1)
plot(t(1:800), audio(1:800), 'b-', 'LineWidth', 2);
xlabel('Time (seconds)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
title('Audio Signal = Pressure Wave', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(0.02, 0.7, '← This is a WAVE!', 'FontSize', 11, 'Color', 'red', 'FontWeight', 'bold');

% Plot 2: Zoomed in - Show wave oscillations
subplot(3,2,2)
zoom_samples = 1:400;
plot(t(zoom_samples), audio(zoom_samples), 'b-', 'LineWidth', 2.5);
xlabel('Time (seconds)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
title('Zoomed: Clear Wave Oscillations', 'FontSize', 12, 'FontWeight', 'bold');
grid on;

% Plot 3: Traditional CNN approach - Spectrogram (treats as image)
subplot(3,2,3)
window = hamming(256);
noverlap = 128;
nfft = 512;
[S, F, T] = spectrogram(audio, window, noverlap, nfft, fs);
imagesc(T, F, 10*log10(abs(S)));
axis xy;
colormap('jet');
colorbar;
xlabel('Time (seconds)', 'FontSize', 11);
ylabel('Frequency (Hz)', 'FontSize', 11);
title('CNN Method: Spectrogram (2D Image)', 'FontSize', 12, 'FontWeight', 'bold');
text(0.02, 6000, '❌ Treats audio as IMAGE', 'FontSize', 10, 'Color', 'white', 'FontWeight', 'bold', 'BackgroundColor', 'red');

% Plot 4: Wave physics approach - Wave equation
subplot(3,2,4)
plot(t(1:800), audio(1:800), 'r-', 'LineWidth', 2.5);
hold on;
% Show wave velocity concept
dt = 100;
plot(t(1:800-dt), audio(1+dt:800), 'g--', 'LineWidth', 1.5);
hold off;
xlabel('Time (seconds)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
title('ARNN Method: Respects Wave Physics', 'FontSize', 12, 'FontWeight', 'bold');
legend('Original Wave', 'Propagated Wave', 'Location', 'best');
grid on;
text(0.02, 0.7, '✓ Treats audio as WAVE', 'FontSize', 10, 'Color', 'white', 'FontWeight', 'bold', 'BackgroundColor', 'green');

% Plot 5: Frequency content
subplot(3,2,5)
freq_axis = linspace(0, fs/2, length(audio)/2);
audio_fft = fft(audio);
plot(freq_axis(1:1000), abs(audio_fft(1:1000)), 'b-', 'LineWidth', 2);
xlabel('Frequency (Hz)', 'FontSize', 11);
ylabel('Magnitude', 'FontSize', 11);
title('Frequency Content (FFT)', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
% Mark harmonics
hold on;
for h = 1:4
    xline(h*f0, 'r--', sprintf('%dHz', h*f0), 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');
end
hold off;

% Plot 6: The key insight
subplot(3,2,6)
axis off;
text(0.1, 0.9, 'KEY INSIGHT:', 'FontSize', 14, 'FontWeight', 'bold', 'Color', 'blue');
text(0.1, 0.75, '• Audio = Pressure waves in air', 'FontSize', 11);
text(0.1, 0.65, '• Waves follow: ∂²u/∂t² = c²∇²u', 'FontSize', 11);
text(0.1, 0.55, '• CNNs ignore wave physics', 'FontSize', 11);
text(0.1, 0.45, '• ARNNs respect wave physics', 'FontSize', 11);
text(0.1, 0.30, 'WHY THIS MATTERS:', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'red');
text(0.1, 0.18, '→ Wave equation has built-in', 'FontSize', 10);
text(0.12, 0.10, 'feature extraction (Laplacian)', 'FontSize', 10);
text(0.1, 0.02, '→ Can learn physics parameters!', 'FontSize', 10);

sgtitle('STEP 1: Why Audio Should Be Treated as Waves, Not Images', 'FontSize', 15, 'FontWeight', 'bold');

fprintf('✓ Step 1 complete!\n');
fprintf('Key finding: Audio is waves → Should use wave physics\n\n');
fprintf('Next: Step 2 - Basic wave equation demonstration\n');
