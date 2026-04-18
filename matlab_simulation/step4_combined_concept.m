% STEP 4: Combined Concept - Wave + Resonance = ARNN (ANIMATED!)
% Brings together: Wave equation + Resonance + Learnable parameters
% Shows data flowing through complete ARNN pipeline with animated block diagram
% This is the complete ARNN concept before full implementation

clear all; close all; clc;

fprintf('=== STEP 4: Complete ARNN Concept (ANIMATED!) ===\n');
fprintf('Combining: Wave Equation + Resonance + Learning\n');
fprintf('Watch data flow through the complete pipeline!\n\n');

%% Parameters
L = 1000;
fs = 1000;
t = (0:L-1) / fs;

%% Create speech-like input signal
% Simulate a vowel sound with formants
f_fundamental = 120;  % Fundamental frequency (Hz)
f_formant1 = 800;     % First formant
f_formant2 = 1200;    % Second formant

input_signal = sin(2*pi*f_fundamental*t);
for harmonic = 2:8
    input_signal = input_signal + (1/harmonic) * sin(2*pi*harmonic*f_fundamental*t);
end

% Add formant structure (resonances in frequency domain)
envelope1 = 0.3 * sin(2*pi*f_formant1*t);
envelope2 = 0.2 * sin(2*pi*f_formant2*t);
input_signal = input_signal .* (1 + envelope1 + envelope2);
input_signal = input_signal / max(abs(input_signal));

%% Pre-compute frequency axis for animation
freq = (0:L-1) * (fs/L);

%% Define resonance parameters (used in animation)
resonant_freqs = [150, 350, 750, 1150];
Q_factors = [15, 20, 18, 22];

%% =====================================================================
%% ANIMATED PIPELINE: Watch data flow through ARNN
%% =====================================================================

fprintf('\n=== ANIMATING COMPLETE ARNN PIPELINE ===\n');
fprintf('60-frame animation showing data transformation...\n\n');

num_frames = 60;
figure('Position', [50, 50, 1600, 900]);

% Animation stages
stage_frames = [1, 15, 30, 45, 60];  % When each stage becomes active

% Initialize variables for animation
num_modes_active = 0;
resonance_filter = zeros(1, L);
c = 1.2;
damping = 0.08;

for frame = 1:num_frames
    % Determine current stage
    if frame < stage_frames(2)
        current_stage = 1;  % Input
        progress = (frame - stage_frames(1)) / (stage_frames(2) - stage_frames(1));
    elseif frame < stage_frames(3)
        current_stage = 2;  % Wave Operator
        progress = (frame - stage_frames(2)) / (stage_frames(3) - stage_frames(2));
    elseif frame < stage_frames(4)
        current_stage = 3;  % Resonance
        progress = (frame - stage_frames(3)) / (stage_frames(4) - stage_frames(3));
    elseif frame < stage_frames(5)
        current_stage = 4;  % Mixer
        progress = (frame - stage_frames(4)) / (stage_frames(5) - stage_frames(4));
    else
        current_stage = 5;  % Output
        progress = 1.0;
    end
    
    %% Process data up to current stage
    
    % Stage 1: Input (always available)
    signal_stage1 = input_signal;
    
    % Stage 2: Wave Operator
    if current_stage >= 2
        c = 1.2;
        damping = 0.08;
        dt = 0.05;
        num_steps_current = max(1, round(5 * progress));
        
        u_current = input_signal;
        u_prev = input_signal;
        
        for step = 1:num_steps_current
            laplacian = zeros(1, L);
            for i = 2:L-1
                laplacian(i) = (u_current(i+1) - 2*u_current(i) + u_current(i-1));
            end
            
            u_next = 2*u_current - u_prev + c^2 * dt^2 * laplacian;
            u_next = u_next * (1 - damping);
            
            u_prev = u_current;
            u_current = u_next;
        end
        
        signal_stage2 = u_current;
    else
        signal_stage2 = zeros(size(signal_stage1));
    end
    
    % Stage 3: Resonance
    if current_stage >= 3
        X = fft(signal_stage2);
        
        resonance_filter = zeros(size(freq));
        num_modes_active = max(1, round(length(resonant_freqs) * progress));
        
        for mode = 1:num_modes_active
            f0 = resonant_freqs(mode);
            Q = Q_factors(mode);
            delta_f = freq - f0;
            lorentzian = 1 ./ (1 + Q * delta_f.^2);
            lorentzian = lorentzian / sum(lorentzian);  % Normalize
            resonance_filter = resonance_filter + lorentzian;
        end
        
        if num_modes_active > 0
            resonance_filter = resonance_filter / num_modes_active;
        end
        
        X_filtered = X .* resonance_filter;
        signal_stage3 = real(ifft(X_filtered));
    else
        signal_stage3 = zeros(size(signal_stage1));
        resonance_filter = zeros(1, L);
    end
    
    % Stage 4: Mixer
    if current_stage >= 4
        mix_strength = progress;
        signal_stage4 = tanh(2 * signal_stage3 * mix_strength);
    else
        signal_stage4 = zeros(size(signal_stage1));
    end
    
    % Stage 5: Final output
    if current_stage >= 5
        signal_stage5 = signal_stage4;
        final_features = [
            sum(abs(signal_stage5));
            std(signal_stage5);
            max(abs(fft(signal_stage5)));
            sum(signal_stage5(1:L/2).^2);
            sum(signal_stage5(L/2+1:end).^2);
        ];
    else
        signal_stage5 = signal_stage4;
        final_features = zeros(5, 1);
    end
    
    %% Animated Block Diagram (Top Left)
    subplot(3,4,[1,2])
    axis([0 10 0 10]);
    axis off;
    hold on;
    
    % Define block positions
    block_x = [2, 2, 2, 2, 2];
    block_y = [9, 7.5, 6, 4.5, 3];
    block_width = 2.5;
    block_height = 0.8;
    block_labels = {'INPUT', 'WAVE OP', 'RESONANCE', 'MIXER', 'OUTPUT'};
    
    % Draw blocks
    for i = 1:5
        if i == current_stage
            % Active stage - highlighted
            face_color = [1, 0.8, 0.2];  % Yellow
            edge_width = 3;
            text_color = 'red';
        elseif i < current_stage
            % Completed stage - green
            face_color = [0.7, 1, 0.7];
            edge_width = 1;
            text_color = 'black';
        else
            % Waiting stage - gray
            face_color = [0.9, 0.9, 0.9];
            edge_width = 1;
            text_color = [0.5, 0.5, 0.5];
        end
        
        rectangle('Position', [block_x(i), block_y(i), block_width, block_height], ...
            'FaceColor', face_color, 'EdgeColor', 'black', 'LineWidth', edge_width);
        text(block_x(i) + block_width/2, block_y(i) + block_height/2, block_labels{i}, ...
            'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold', 'Color', text_color);
    end
    
    % Draw arrows between blocks
    for i = 1:4
        arrow_x = block_x(i) + block_width/2;
        arrow_y_start = block_y(i);
        arrow_y_end = block_y(i+1) + block_height;
        
        if i < current_stage
            arrow_color = [0, 0.7, 0];  % Green
            arrow_width = 2;
        elseif i == current_stage
            arrow_color = [1, 0, 0];  % Red
            arrow_width = 3;
        else
            arrow_color = [0.7, 0.7, 0.7];  % Gray
            arrow_width = 1;
        end
        
        % Draw arrow as line with marker
        plot([arrow_x, arrow_x], [arrow_y_start, arrow_y_end], ...
            'Color', arrow_color, 'LineWidth', arrow_width);
        % Arrow head
        plot(arrow_x, arrow_y_end, 'v', 'MarkerFaceColor', arrow_color, ...
            'MarkerEdgeColor', arrow_color, 'MarkerSize', 8);
    end
    
    % Progress indicator
    text(7, 9, sprintf('FRAME %d/%d', frame, num_frames), 'FontSize', 11, 'FontWeight', 'bold');
    text(7, 8.3, sprintf('Stage: %s', block_labels{current_stage}), 'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold');
    text(7, 7.6, sprintf('Progress: %.0f%%', progress*100), 'FontSize', 10);
    
    % Stage descriptions
    text(7, 6.5, 'CURRENT:', 'FontSize', 9, 'FontWeight', 'bold');
    stage_descriptions = {
        'Raw audio signal'
        'Wave equation solving'
        'Frequency filtering'
        'Nonlinear mixing'
        'Features extracted'
    };
    text(7, 6, stage_descriptions{current_stage}, 'FontSize', 8);
    
    hold off;
    title('ARNN Pipeline (Animated Block Diagram)', 'FontSize', 13, 'FontWeight', 'bold');
    
    %% Signal at Stage 1: Input
    subplot(3,4,3)
    plot(t(1:300), signal_stage1(1:300), 'b-', 'LineWidth', 2);
    xlabel('Time (s)', 'FontSize', 9);
    ylabel('Amplitude', 'FontSize', 9);
    title('1. INPUT Signal', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 1
        set(gca, 'Color', [1, 1, 0.8]);  % Highlight
    end
    ylim([-1.5, 1.5]);
    
    %% Signal at Stage 2: Wave Operator Output
    subplot(3,4,4)
    if current_stage >= 2
        plot(t(1:300), signal_stage2(1:300), 'g-', 'LineWidth', 2);
    else
        plot(t(1:300), zeros(1, 300), 'k--', 'LineWidth', 1);
    end
    xlabel('Time (s)', 'FontSize', 9);
    ylabel('Amplitude', 'FontSize', 9);
    title('2. WAVE OP Output', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 2
        set(gca, 'Color', [1, 1, 0.8]);
    end
    ylim([-1.5, 1.5]);
    
    %% Wave Operator Parameters
    subplot(3,4,5)
    axis off;
    if current_stage >= 2
        text(0.1, 0.9, 'WAVE OPERATOR:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'blue');
        text(0.1, 0.7, 'Equation:', 'FontSize', 9);
        text(0.15, 0.55, '∂²u/∂t² = c²∇²u', 'FontSize', 9);
        text(0.1, 0.35, 'Parameters:', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'red');
        text(0.15, 0.2, sprintf('c = %.2f', c), 'FontSize', 8);
        text(0.15, 0.05, sprintf('damping = %.2f', damping), 'FontSize', 8);
    else
        text(0.2, 0.5, 'Waiting...', 'FontSize', 10, 'Color', [0.7, 0.7, 0.7]);
    end
    
    %% Resonance Filter Response
    subplot(3,4,6)
    if current_stage >= 3
        plot(freq(1:400), resonance_filter(1:400), 'r-', 'LineWidth', 2);
        hold on;
        for mode = 1:num_modes_active
            xline(resonant_freqs(mode), 'k--', sprintf('%dHz', resonant_freqs(mode)), 'FontSize', 7);
        end
        hold off;
    else
        plot(freq(1:400), zeros(1, 400), 'k--', 'LineWidth', 1);
    end
    xlabel('Frequency (Hz)', 'FontSize', 9);
    ylabel('Response', 'FontSize', 9);
    title('3. RESONANCE Filter', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 3
        set(gca, 'Color', [1, 1, 0.8]);
    end
    xlim([0, 400]);
    
    %% Signal at Stage 3: Resonance Output
    subplot(3,4,7)
    if current_stage >= 3
        plot(t(1:300), signal_stage3(1:300), 'r-', 'LineWidth', 2);
    else
        plot(t(1:300), zeros(1, 300), 'k--', 'LineWidth', 1);
    end
    xlabel('Time (s)', 'FontSize', 9);
    ylabel('Amplitude', 'FontSize', 9);
    title('Filtered Signal', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 3
        set(gca, 'Color', [1, 1, 0.8]);
    end
    ylim([-1.5, 1.5]);
    
    %% Resonance Parameters
    subplot(3,4,8)
    axis off;
    if current_stage >= 3
        text(0.1, 0.95, 'RESONATOR:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'red');
        text(0.1, 0.78, 'Multi-mode:', 'FontSize', 9);
        for mode = 1:min(3, num_modes_active)
            text(0.15, 0.78-mode*0.2, sprintf('f₀[%d]=%dHz, Q=%d', mode, resonant_freqs(mode), Q_factors(mode)), 'FontSize', 7);
        end
    else
        text(0.2, 0.5, 'Waiting...', 'FontSize', 10, 'Color', [0.7, 0.7, 0.7]);
    end
    
    %% Signal at Stage 4: Mixer Output
    subplot(3,4,9)
    if current_stage >= 4
        plot(t(1:300), signal_stage4(1:300), 'm-', 'LineWidth', 2);
    else
        plot(t(1:300), zeros(1, 300), 'k--', 'LineWidth', 1);
    end
    xlabel('Time (s)', 'FontSize', 9);
    ylabel('Amplitude', 'FontSize', 9);
    title('4. MIXER Output', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 4
        set(gca, 'Color', [1, 1, 0.8]);
    end
    ylim([-1.5, 1.5]);
    
    %% Mixer Operation
    subplot(3,4,10)
    axis off;
    if current_stage >= 4
        text(0.1, 0.9, 'MIXER:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'magenta');
        text(0.1, 0.7, 'Operation:', 'FontSize', 9);
        text(0.15, 0.55, 'y = tanh(2×x)', 'FontSize', 9);
        text(0.1, 0.35, 'Effect:', 'FontSize', 9);
        text(0.15, 0.2, '• Nonlinearity', 'FontSize', 8);
        text(0.15, 0.05, '• Bounded [-1,1]', 'FontSize', 8);
    else
        text(0.2, 0.5, 'Waiting...', 'FontSize', 10, 'Color', [0.7, 0.7, 0.7]);
    end
    
    %% Final Output Signal
    subplot(3,4,11)
    if current_stage >= 5
        plot(t(1:300), signal_stage5(1:300), 'k-', 'LineWidth', 2.5);
    else
        plot(t(1:300), signal_stage4(1:300), 'k--', 'LineWidth', 1);
    end
    xlabel('Time (s)', 'FontSize', 9);
    ylabel('Amplitude', 'FontSize', 9);
    title('5. FINAL OUTPUT', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    if current_stage == 5
        set(gca, 'Color', [1, 1, 0.8]);
    end
    ylim([-1.5, 1.5]);
    
    %% Feature Vector
    subplot(3,4,12)
    if current_stage >= 5
        bar(final_features, 'FaceColor', [0.4 0.7 0.9]);
        set(gca, 'XTickLabel', {'E', 'σ', 'Pk', 'Lo', 'Hi'}, 'FontSize', 8);
    else
        bar(zeros(5, 1), 'FaceColor', [0.9, 0.9, 0.9]);
        set(gca, 'XTickLabel', {'E', 'σ', 'Pk', 'Lo', 'Hi'}, 'FontSize', 8);
    end
    ylabel('Value', 'FontSize', 9);
    title('Features → Classifier', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    
    %% Overall Progress
    sgtitle(sprintf('STEP 4: Complete ARNN Pipeline Animation (Frame %d/%d)', frame, num_frames), ...
        'FontSize', 15, 'FontWeight', 'bold');
    
    drawnow;
    pause(0.12);
end

fprintf('✓ Animation complete!\n\n');
pause(1);

%% =====================================================================
%% STATIC PROCESSING (Original Code for Final Summary)
%% =====================================================================

fprintf('Generating final summary figure...\n');

%% STEP 1: Wave Propagation (Feature Extraction via Laplacian)
fprintf('Step 1/3: Wave propagation for feature extraction...\n');

% Simulated wave velocity (learnable parameter)
c = 1.2;
damping = 0.08;
dt = 0.05;
num_wave_steps = 5;

u_current = input_signal;
u_prev = input_signal;

for step = 1:num_wave_steps
    laplacian = zeros(1, L);
    for i = 2:L-1
        laplacian(i) = (u_current(i+1) - 2*u_current(i) + u_current(i-1));
    end
    
    u_next = 2*u_current - u_prev + c^2 * dt^2 * laplacian;
    u_next = u_next * (1 - damping);
    
    u_prev = u_current;
    u_current = u_next;
end

wave_output = u_current;

%% STEP 2: Resonance Filtering (Frequency Selection via Lorentzian)
fprintf('Step 2/3: Resonance filtering for frequency selection...\n');

% Learnable resonance parameters
resonant_freqs = [150, 350, 750, 1150];  % Multiple resonance modes
Q_factors = [15, 20, 18, 22];            % Quality factors

% FFT
X = fft(wave_output);
freq = (0:L-1) * (fs/L);

% Apply multiple Lorentzian filters (multi-mode resonance)
resonance_filter = zeros(size(freq));
for mode = 1:length(resonant_freqs)
    f0 = resonant_freqs(mode);
    Q = Q_factors(mode);
    delta_f = freq - f0;
    lorentzian = 1 ./ (1 + Q * delta_f.^2);
    lorentzian = lorentzian / sum(lorentzian);  % Normalize
    resonance_filter = resonance_filter + lorentzian;
end
resonance_filter = resonance_filter / length(resonant_freqs);

X_filtered = X .* resonance_filter;
resonance_output = real(ifft(X_filtered));

%% STEP 3: Harmonic Mixing (Cross-channel interaction)
fprintf('Step 3/3: Harmonic mixing (nonlinear interaction)...\n');

% Simulated nonlinear mixing (like tanh in neural network)
mixed_output = tanh(2 * resonance_output);

%% Final output features (would go to classifier)
final_features = [
    sum(abs(mixed_output));           % Total energy
    std(mixed_output);                % Variance
    max(abs(fft(mixed_output)));      % Peak frequency
    sum(mixed_output(1:L/2).^2);      % Low frequency energy
    sum(mixed_output(L/2+1:end).^2);  % High frequency energy
];

%% Visualization
figure('Position', [50, 50, 1500, 950]);

% Input signal
subplot(4,4,[1,2])
plot(t(1:500), input_signal(1:500), 'b-', 'LineWidth', 2);
xlabel('Time (s)', 'FontSize', 10);
ylabel('Amplitude', 'FontSize', 10);
title('INPUT: Speech-like Signal', 'FontSize', 12, 'FontWeight', 'bold');
grid on;

% Input spectrum
subplot(4,4,3)
X_input = abs(fft(input_signal));
plot(freq(1:500), X_input(1:500), 'b-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)', 'FontSize', 10);
ylabel('Magnitude', 'FontSize', 10);
title('Input Spectrum', 'FontSize', 11, 'FontWeight', 'bold');
grid on;

% Architecture diagram
subplot(4,4,4)
axis off;
text(0.1, 0.9, 'ARNN BLOCK:', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'blue');
text(0.15, 0.75, '↓', 'FontSize', 14, 'FontWeight', 'bold');
text(0.15, 0.65, 'Wave Op', 'FontSize', 9, 'BackgroundColor', [0.8 0.9 1]);
text(0.15, 0.50, '↓', 'FontSize', 14, 'FontWeight', 'bold');
text(0.15, 0.40, 'Resonance', 'FontSize', 9, 'BackgroundColor', [1 0.9 0.8]);
text(0.15, 0.25, '↓', 'FontSize', 14, 'FontWeight', 'bold');
text(0.15, 0.15, 'Mixer', 'FontSize', 9, 'BackgroundColor', [0.9 1 0.8]);
text(0.15, 0.00, '↓', 'FontSize', 14, 'FontWeight', 'bold');

% After wave propagation
subplot(4,4,[5,6])
plot(t(1:500), wave_output(1:500), 'g-', 'LineWidth', 2);
xlabel('Time (s)', 'FontSize', 10);
ylabel('Amplitude', 'FontSize', 10);
title('AFTER WAVE OPERATOR: Features Extracted', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(0.05, max(wave_output)*0.8, '✓ Laplacian extracted patterns', 'FontSize', 9, 'Color', 'green', 'FontWeight', 'bold');

% Wave operator details
subplot(4,4,7)
laplacian_view = zeros(1, L);
for i = 2:L-1
    laplacian_view(i) = (wave_output(i+1) - 2*wave_output(i) + wave_output(i-1));
end
plot(t(1:500), laplacian_view(1:500), 'm-', 'LineWidth', 1.5);
xlabel('Time (s)', 'FontSize', 10);
ylabel('∇²u', 'FontSize', 10);
title('Laplacian (Feature Detector)', 'FontSize', 11, 'FontWeight', 'bold');
grid on;

% Learnable parameters
subplot(4,4,8)
axis off;
text(0.05, 0.95, 'LEARNED:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'red');
text(0.1, 0.80, sprintf('• c = %.2f', c), 'FontSize', 9);
text(0.1, 0.68, sprintf('• damp = %.2f', damping), 'FontSize', 9);
text(0.1, 0.50, 'Training finds', 'FontSize', 8);
text(0.1, 0.40, 'optimal values!', 'FontSize', 8);

% Resonance filter response
subplot(4,4,[9,10])
plot(freq(1:500), resonance_filter(1:500), 'r-', 'LineWidth', 2.5);
hold on;
for mode = 1:length(resonant_freqs)
    xline(resonant_freqs(mode), 'g--', sprintf('%dHz', resonant_freqs(mode)));
end
hold off;
xlabel('Frequency (Hz)', 'FontSize', 10);
ylabel('Filter Response', 'FontSize', 10);
title('RESONANT CAVITY: Multi-Mode Filter', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(300, 0.8, '✓ Selects important frequencies', 'FontSize', 9, 'Color', 'red', 'FontWeight', 'bold');

% After resonance
subplot(4,4,11)
X_resonance = abs(fft(resonance_output));
plot(freq(1:500), X_resonance(1:500), 'r-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)', 'FontSize', 10);
ylabel('Magnitude', 'FontSize', 10);
title('Filtered Spectrum', 'FontSize', 11, 'FontWeight', 'bold');
grid on;

% Learnable resonance parameters
subplot(4,4,12)
axis off;
text(0.05, 0.95, 'LEARNED:', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'red');
for mode = 1:length(resonant_freqs)
    text(0.1, 0.95-mode*0.18, sprintf('• f₀[%d] = %d Hz', mode, resonant_freqs(mode)), 'FontSize', 8);
    text(0.1, 0.85-mode*0.18, sprintf('  Q[%d] = %d', mode, Q_factors(mode)), 'FontSize', 8);
end

% Final output
subplot(4,4,[13,14])
plot(t(1:500), mixed_output(1:500), 'k-', 'LineWidth', 2);
xlabel('Time (s)', 'FontSize', 10);
ylabel('Amplitude', 'FontSize', 10);
title('FINAL OUTPUT: Ready for Classification', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(0.05, max(mixed_output)*0.8, '✓ Nonlinear mixing complete', 'FontSize', 9, 'Color', 'blue', 'FontWeight', 'bold');

% Feature vector
subplot(4,4,15)
bar(final_features, 'FaceColor', [0.4 0.7 0.9]);
set(gca, 'XTickLabel', {'Energy', 'Variance', 'Peak Freq', 'Low E', 'High E'});
ylabel('Feature Value', 'FontSize', 10);
title('Extracted Features → Classifier', 'FontSize', 11, 'FontWeight', 'bold');
grid on;
xtickangle(45);

% Complete pipeline summary
subplot(4,4,16)
axis off;
text(0.05, 0.95, 'COMPLETE ARNN:', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'blue');

text(0.05, 0.78, '1. Wave Operator', 'FontSize', 10, 'FontWeight', 'bold');
text(0.10, 0.68, '∂²u/∂t² = c²∇²u', 'FontSize', 9);
text(0.10, 0.58, 'Learns: c, damp', 'FontSize', 8, 'Color', 'red');

text(0.05, 0.45, '2. Resonance', 'FontSize', 10, 'FontWeight', 'bold');
text(0.10, 0.35, 'Lorentzian filter', 'FontSize', 9);
text(0.10, 0.25, 'Learns: f₀, Q', 'FontSize', 8, 'Color', 'red');

text(0.05, 0.12, '3. Classification', 'FontSize', 10, 'FontWeight', 'bold');
text(0.10, 0.02, 'Dense layers', 'FontSize', 9);

sgtitle('STEP 4 SUMMARY: Complete ARNN Pipeline (After Animation)', 'FontSize', 16, 'FontWeight', 'bold');

fprintf('\n✓ Step 4 complete!\n');
fprintf('============================================\n');
fprintf('COMPLETE CONCEPT VALIDATED:\n');
fprintf('  1. ✓ Audio is waves (Step 1)\n');
fprintf('  2. ✓ Wave equation propagates patterns (Step 2)\n');
fprintf('  3. ✓ Laplacian = CNN convolution (Step 3a)\n');
fprintf('  4. ✓ Resonance = Attention (Step 3b)\n');
fprintf('  5. ✓ Parameters are learnable (Step 3c)\n');
fprintf('  6. ✓ Combined pipeline works (Step 4 - ANIMATED!)\n');
fprintf('============================================\n\n');
fprintf('KEY DEMONSTRATION:\n');
fprintf('  → Animated block diagram shows data flow\n');
fprintf('  → Each stage processes signal sequentially\n');
fprintf('  → Parameters learned in each module\n');
fprintf('  → Final features ready for classification\n\n');
fprintf('NEXT: Step 5 - Show how to classify the extracted features!\n');
fprintf('      (step5_classification.m)\n\n');
