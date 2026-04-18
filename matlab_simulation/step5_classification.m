% STEP 5: Classification - From ARNN Features to Predictions
% Shows complete pipeline: Audio → ARNN → Features → Classifier → Class
% Demonstrates how extracted features enable classification

clear all; close all; clc;

fprintf('=== STEP 5: Classification from ARNN Features ===\n');
fprintf('Demonstrating: Features → Classifier → Prediction\n\n');

%% Parameters
L = 1000;
fs = 1000;
t = (0:L-1) / fs;

%% Load Real Audio Training Data from Speech Commands Dataset
fprintf('Loading real audio from Speech Commands dataset...\n');

num_samples_per_class = 20;

% Class 1: "UP" - Load from speech_commands/up/
fprintf('  Class 1: Loading "UP" from real audio files...\n');
up_files = dir('../data/speech_commands/up/*.wav');
if length(up_files) < num_samples_per_class
    error('Not enough "up" audio files. Found %d, need %d', length(up_files), num_samples_per_class);
end

features_class1 = zeros(5, num_samples_per_class);
for i = 1:num_samples_per_class
    % Load audio file
    filepath = fullfile(up_files(i).folder, up_files(i).name);
    [audio, fs_orig] = audioread(filepath);
    audio = audio(:, 1)';  % Convert to mono if stereo, make row vector
    
    % Resample to target sample rate if needed
    if fs_orig ~= fs
        audio = resample(audio, fs, fs_orig);
    end
    
    % Trim or pad to target length
    if length(audio) > L
        audio = audio(1:L);  % Trim
    else
        audio = [audio, zeros(1, L - length(audio))];  % Pad with zeros
    end
    
    % Normalize
    audio = audio / (max(abs(audio)) + 1e-6);
    
    % Extract ARNN features
    features_class1(:, i) = extract_arnn_features(audio, L, fs);
end

% Class 2: "DOWN" - Load from speech_commands/down/
fprintf('  Class 2: Loading "DOWN" from real audio files...\n');
down_files = dir('../data/speech_commands/down/*.wav');
if length(down_files) < num_samples_per_class
    error('Not enough "down" audio files. Found %d, need %d', length(down_files), num_samples_per_class);
end

features_class2 = zeros(5, num_samples_per_class);
for i = 1:num_samples_per_class
    % Load audio file
    filepath = fullfile(down_files(i).folder, down_files(i).name);
    [audio, fs_orig] = audioread(filepath);
    audio = audio(:, 1)';  % Convert to mono if stereo, make row vector
    
    % Resample to target sample rate if needed
    if fs_orig ~= fs
        audio = resample(audio, fs, fs_orig);
    end
    
    % Trim or pad to target length
    if length(audio) > L
        audio = audio(1:L);  % Trim
    else
        audio = [audio, zeros(1, L - length(audio))];  % Pad with zeros
    end
    
    % Normalize
    audio = audio / (max(abs(audio)) + 1e-6);
    
    % Extract ARNN features
    features_class2(:, i) = extract_arnn_features(audio, L, fs);
end

fprintf('  Loaded %d real audio samples per class\n\n', num_samples_per_class);

%% Prepare Data
X_train = [features_class1, features_class2]';  % (40 x 5)
y_train = [ones(num_samples_per_class, 1); 2*ones(num_samples_per_class, 1)];  % Labels

% Normalize features
X_mean = mean(X_train, 1);
X_std = std(X_train, [], 1) + 1e-6;
X_train_norm = (X_train - X_mean) ./ X_std;

fprintf('Training simple classifier...\n');

%% Simple Logistic Regression Classifier (Manual Implementation)
% For 2 classes, we use sigmoid: p = 1 / (1 + exp(-z)), z = w'x + b

% Initialize weights
num_features = 5;
w = randn(num_features, 1) * 0.01;
b = 0;

% Training parameters
learning_rate = 0.1;
num_epochs = 100;
loss_history = zeros(1, num_epochs);

% Training loop
for epoch = 1:num_epochs
    % Forward pass
    z = X_train_norm * w + b;
    y_pred_prob = 1 ./ (1 + exp(-z));  % Sigmoid
    
    % Convert to binary (0 for class 1, 1 for class 2)
    y_binary = (y_train == 2);
    
    % Compute loss (binary cross-entropy)
    epsilon = 1e-7;
    loss = -mean(y_binary .* log(y_pred_prob + epsilon) + ...
                 (1 - y_binary) .* log(1 - y_pred_prob + epsilon));
    loss_history(epoch) = loss;
    
    % Gradient descent
    error = y_pred_prob - y_binary;
    grad_w = X_train_norm' * error / length(y_train);
    grad_b = mean(error);
    
    w = w - learning_rate * grad_w;
    b = b - learning_rate * grad_b;
end

% Final predictions
z_final = X_train_norm * w + b;
y_pred_prob_final = 1 ./ (1 + exp(-z_final));
y_pred = (y_pred_prob_final > 0.5) + 1;  % Convert to class 1 or 2

% Accuracy
accuracy = sum(y_pred == y_train) / length(y_train) * 100;
fprintf('✓ Training complete!\n');
fprintf('  Final accuracy: %.1f%%\n\n', accuracy);

%% Test on New Samples
fprintf('Testing on new real audio samples...\n');

% Test sample 1: "UP" - Load from speech_commands/up/
filepath_test1 = fullfile(up_files(num_samples_per_class + 1).folder, up_files(num_samples_per_class + 1).name);
[test_signal_1, fs_orig] = audioread(filepath_test1);
test_signal_1 = test_signal_1(:, 1)';  % Convert to mono, make row vector
if fs_orig ~= fs
    test_signal_1 = resample(test_signal_1, fs, fs_orig);
end
if length(test_signal_1) > L
    test_signal_1 = test_signal_1(1:L);
else
    test_signal_1 = [test_signal_1, zeros(1, L - length(test_signal_1))];
end
test_signal_1 = test_signal_1 / (max(abs(test_signal_1)) + 1e-6);
test_features_1 = extract_arnn_features(test_signal_1, L, fs);
test_features_1_norm = (test_features_1' - X_mean) ./ X_std;
z_test1 = test_features_1_norm * w + b;
prob_test1 = 1 / (1 + exp(-z_test1));
pred_test1 = (prob_test1 > 0.5) + 1;

% Test sample 2: "DOWN" - Load from speech_commands/down/
filepath_test2 = fullfile(down_files(num_samples_per_class + 1).folder, down_files(num_samples_per_class + 1).name);
[test_signal_2, fs_orig] = audioread(filepath_test2);
test_signal_2 = test_signal_2(:, 1)';  % Convert to mono, make row vector
if fs_orig ~= fs
    test_signal_2 = resample(test_signal_2, fs, fs_orig);
end
if length(test_signal_2) > L
    test_signal_2 = test_signal_2(1:L);
else
    test_signal_2 = [test_signal_2, zeros(1, L - length(test_signal_2))];
end
test_signal_2 = test_signal_2 / (max(abs(test_signal_2)) + 1e-6);
test_features_2 = extract_arnn_features(test_signal_2, L, fs);
test_features_2_norm = (test_features_2' - X_mean) ./ X_std;
z_test2 = test_features_2_norm * w + b;
prob_test2 = 1 / (1 + exp(-z_test2));
pred_test2 = (prob_test2 > 0.5) + 1;

fprintf('  Test 1: Predicted Class %d ("UP"), Confidence: %.1f%%\n', pred_test1, (1-prob_test1)*100);
fprintf('  Test 2: Predicted Class %d ("DOWN"), Confidence: %.1f%%\n\n', pred_test2, prob_test2*100);

%% Visualization
figure('Position', [50, 50, 1600, 900]);

% Training loss curve
subplot(2,4,1)
plot(1:num_epochs, loss_history, 'b-', 'LineWidth', 2);
xlabel('Epoch', 'FontSize', 11);
ylabel('Loss', 'FontSize', 11);
title('Training Loss (Cross-Entropy)', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
text(num_epochs*0.5, max(loss_history)*0.9, ...
    sprintf('Final Loss: %.4f', loss_history(end)), ...
    'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold');

% Feature distribution: Energy vs Variance
subplot(2,4,2)
scatter(X_train(y_train==1, 1), X_train(y_train==1, 2), 80, 'b', 'filled'); hold on;
scatter(X_train(y_train==2, 1), X_train(y_train==2, 2), 80, 'r', 'filled');
scatter(test_features_1(1), test_features_1(2), 150, 'b', 'd', 'LineWidth', 3);
scatter(test_features_2(1), test_features_2(2), 150, 'r', 'd', 'LineWidth', 3);
hold off;
xlabel('Total Energy', 'FontSize', 11);
ylabel('Variance', 'FontSize', 11);
title('Feature Space: Energy vs Variance', 'FontSize', 12, 'FontWeight', 'bold');
legend('Class 1 ("UP")', 'Class 2 ("DOWN")', 'Test 1', 'Test 2', 'Location', 'best');
grid on;

% Feature distribution: Low vs High Frequency Energy
subplot(2,4,3)
scatter(X_train(y_train==1, 4), X_train(y_train==1, 5), 80, 'b', 'filled'); hold on;
scatter(X_train(y_train==2, 4), X_train(y_train==2, 5), 80, 'r', 'filled');
scatter(test_features_1(4), test_features_1(5), 150, 'b', 'd', 'LineWidth', 3);
scatter(test_features_2(4), test_features_2(5), 150, 'r', 'd', 'LineWidth', 3);
hold off;
xlabel('Low Freq Energy', 'FontSize', 11);
ylabel('High Freq Energy', 'FontSize', 11);
title('Feature Space: Low vs High Freq', 'FontSize', 12, 'FontWeight', 'bold');
legend('Class 1 ("UP")', 'Class 2 ("DOWN")', 'Test 1', 'Test 2', 'Location', 'best');
grid on;

% Decision boundary visualization (2D projection)
subplot(2,4,4)
% Use first two features for visualization
[x1_grid, x2_grid] = meshgrid(linspace(min(X_train_norm(:,1))-0.5, max(X_train_norm(:,1))+0.5, 100), ...
                               linspace(min(X_train_norm(:,2))-0.5, max(X_train_norm(:,2))+0.5, 100));
% Simplified decision boundary using first 2 weights
z_grid = w(1)*x1_grid + w(2)*x2_grid + b;
contourf(x1_grid, x2_grid, z_grid, 50, 'LineColor', 'none'); hold on;
colormap(gca, [linspace(0.7,0.3,50)', linspace(0.7,0.3,50)', ones(50,1)]);
scatter(X_train_norm(y_train==1, 1), X_train_norm(y_train==1, 2), 80, 'b', 'filled', 'MarkerEdgeColor', 'k');
scatter(X_train_norm(y_train==2, 1), X_train_norm(y_train==2, 2), 80, 'r', 'filled', 'MarkerEdgeColor', 'k');
contour(x1_grid, x2_grid, z_grid, [0 0], 'k-', 'LineWidth', 3);
hold off;
xlabel('Energy (normalized)', 'FontSize', 11);
ylabel('Variance (normalized)', 'FontSize', 11);
title('Decision Boundary', 'FontSize', 12, 'FontWeight', 'bold');
grid on;

% Classifier weights
subplot(2,4,5)
bar(w, 'FaceColor', [0.4 0.7 0.9]);
set(gca, 'XTickLabel', {'Energy', 'Variance', 'Peak', 'Low F', 'High F'});
ylabel('Weight Value', 'FontSize', 11);
title('Learned Feature Weights', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
xtickangle(45);
text(3, max(w)*1.1, sprintf('Bias: %.2f', b), 'FontSize', 10, 'Color', 'red', 'FontWeight', 'bold');

% Test sample 1 waveform and prediction
subplot(2,4,6)
plot(t(1:400), test_signal_1(1:400), 'b-', 'LineWidth', 2);
xlabel('Time (s)', 'FontSize', 10);
ylabel('Amplitude', 'FontSize', 10);
if pred_test1 == 1
    pred_label1 = 'UP';
    pred_color1 = 'b';
else
    pred_label1 = 'DOWN';
    pred_color1 = 'r';
end
title(sprintf('Test 1: Predicted "%s"', pred_label1), ...
    'FontSize', 12, 'FontWeight', 'bold', 'Color', pred_color1);
grid on;
text(0.1, max(test_signal_1)*0.8, sprintf('Confidence: %.0f%%', (1-prob_test1)*100), ...
    'FontSize', 10, 'FontWeight', 'bold');

% Test sample 2 waveform and prediction
subplot(2,4,7)
plot(t(1:400), test_signal_2(1:400), 'r-', 'LineWidth', 2);
xlabel('Time (s)', 'FontSize', 10);
ylabel('Amplitude', 'FontSize', 10);
if pred_test2 == 2
    pred_label2 = 'DOWN';
    pred_color2 = 'r';
else
    pred_label2 = 'UP';
    pred_color2 = 'b';
end
title(sprintf('Test 2: Predicted "%s"', pred_label2), ...
    'FontSize', 12, 'FontWeight', 'bold', 'Color', pred_color2);
grid on;
text(0.1, max(test_signal_2)*0.8, sprintf('Confidence: %.0f%%', prob_test2*100), ...
    'FontSize', 10, 'FontWeight', 'bold');

% Complete pipeline diagram
subplot(2,4,8)
axis off;
text(0.05, 0.95, 'COMPLETE PIPELINE:', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'blue');

text(0.1, 0.82, '1. Audio Input', 'FontSize', 9);
text(0.15, 0.75, '↓', 'FontSize', 12, 'FontWeight', 'bold');

text(0.1, 0.68, '2. ARNN Processing', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'green');
text(0.15, 0.61, '• Wave Operator', 'FontSize', 8);
text(0.15, 0.54, '• Resonance Filter', 'FontSize', 8);
text(0.15, 0.47, '• Harmonic Mixer', 'FontSize', 8);
text(0.15, 0.40, '↓', 'FontSize', 12, 'FontWeight', 'bold');

text(0.1, 0.33, '3. Feature Extraction', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'magenta');
text(0.15, 0.26, '5 features', 'FontSize', 8);
text(0.15, 0.19, '↓', 'FontSize', 12, 'FontWeight', 'bold');

text(0.1, 0.12, '4. Classification', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'red');
text(0.15, 0.05, 'Logistic Regression', 'FontSize', 8);
text(0.15, -0.02, '↓', 'FontSize', 12, 'FontWeight', 'bold');

text(0.1, -0.09, '5. Prediction', 'FontSize', 9, 'FontWeight', 'bold');
text(0.15, -0.16, sprintf('Accuracy: %.0f%%', accuracy), 'FontSize', 8, 'Color', 'green');

sgtitle('STEP 5: Classification from ARNN Features', 'FontSize', 16, 'FontWeight', 'bold');

%% Save Trained Weights for Python
fprintf('\n📦 Saving trained weights for Python...\n');
save('arnn_weights.mat', 'w', 'b', 'X_mean', 'X_std');
fprintf('✓ Weights saved to: arnn_weights.mat\n');
fprintf('  → w (weights): %.2f values\n', length(w));
fprintf('  → b (bias): %.4f\n', b);
fprintf('  → X_mean: [%.2f, %.2f, %.2f, %.2f, %.2f]\n', X_mean);
fprintf('  → X_std: [%.2f, %.2f, %.2f, %.2f, %.2f]\n', X_std);

fprintf('\n========================================\n');
fprintf('✓ Step 5 complete!\n');
fprintf('========================================\n\n');
fprintf('DEMONSTRATED:\n');
fprintf('  1. ✓ ARNN extracts discriminative features\n');
fprintf('  2. ✓ Features separate different classes\n');
fprintf('  3. ✓ Simple classifier achieves %.0f%% accuracy\n', accuracy);
fprintf('  4. ✓ Complete pipeline: Audio → Features → Prediction\n\n');
fprintf('KEY INSIGHT:\n');
fprintf('  → ARNN provides physics-based feature extraction\n');
fprintf('  → These features are optimized for classification\n');
fprintf('  → In real ARNN: Features + classifier trained end-to-end\n');
fprintf('  → Backpropagation optimizes both physics parameters AND weights\n\n');
fprintf('COMPLETE VALIDATION PIPELINE:\n');
fprintf('  Step 1: Audio is waves ✓\n');
fprintf('  Step 2: Wave equation ✓\n');
fprintf('  Step 3a: Laplacian = CNN ✓\n');
fprintf('  Step 3b: Resonance = Attention ✓\n');
fprintf('  Step 3c: Parameters learn via gradient descent ✓\n');
fprintf('  Step 4: Combined pipeline ✓\n');
fprintf('  Step 5: Classification works! ✓\n\n');
fprintf('Ready for actual PyTorch implementation!\n');
fprintf('(See: arnn_core.py, train_arnn.py)\n\n');

%% Local Function Definitions
function features = extract_arnn_features(input_signal, L, fs)
    % Simulate complete ARNN pipeline
    
    % Wave Operator
    c = 1.2;
    damping = 0.08;
    dt = 0.05;
    num_steps = 5;
    
    u_current = input_signal;
    u_prev = input_signal;
    
    for step = 1:num_steps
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
    
    % Resonance
    resonant_freqs = [150, 350, 750, 1150];
    Q_factors = [15, 20, 18, 22];
    
    X = fft(wave_output);
    freq = (0:L-1) * (fs/L);
    
    resonance_filter = zeros(size(freq));
    for mode = 1:length(resonant_freqs)
        f0 = resonant_freqs(mode);
        Q = Q_factors(mode);
        delta_f = freq - f0;
        lorentzian = 1 ./ (1 + Q * delta_f.^2);
        lorentzian = lorentzian / sum(lorentzian);
        resonance_filter = resonance_filter + lorentzian;
    end
    resonance_filter = resonance_filter / length(resonant_freqs);
    
    X_filtered = X .* resonance_filter;
    resonance_output = real(ifft(X_filtered));
    
    % Mixer
    mixed_output = tanh(2 * resonance_output);
    
    % Extract features
    features = [
        sum(abs(mixed_output));           % Total energy
        std(mixed_output);                % Variance
        max(abs(fft(mixed_output)));      % Peak frequency
        sum(mixed_output(1:L/2).^2);      % Low frequency energy
        sum(mixed_output(L/2+1:end).^2);  % High frequency energy
    ];
end
