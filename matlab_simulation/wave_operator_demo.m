% Wave Operator Simulation - ARNN Core Component
% Demonstrates wave equation solving: d²u/dt² = c²∇²u
% This is what happens inside the WaveOperator module
% Runs for 12 cycles, then shows summary graphs

clear all; close all; clc;

%% Parameters (matching PyTorch implementation)
L = 1000;              % Signal length (reduced for visualization)
dt = 0.1;              % Time step
c = 1.0;               % Wave velocity
damping = 0.05;        % Damping coefficient
num_steps = 5;         % Wave evolution steps per cycle
num_cycles = 12;       % Total cycles to run

%% Setup figure for animation
fig = figure('Position', [100, 100, 1200, 800]);
fprintf('=== WAVE PROPAGATION DEMO (12 Cycles) ===\n');
fprintf('Watch how waves evolve over %d cycles!\n\n', num_cycles);

%% Initialize tracking variables
energy_history = [];
step_counter = 0;
wave_states = [];  % Store wave states for analysis

%% Run for 12 cycles
for cycle = 1:num_cycles
    %% Initialize/Reset input signal for each cycle
    x = linspace(0, 1, L);
    % Create a complex input signal (like speech)
    u_current = sin(2*pi*5*x) + 0.5*sin(2*pi*10*x) + 0.3*randn(1,L);
    u_current = u_current / max(abs(u_current));  % Normalize
    
    % Previous state (at t-dt)
    u_prev = u_current;
    
    fprintf('Cycle %d: Running 5-step wave evolution...\n', cycle);
    
    %% Evolve wave equation for 5 steps
    for step = 1:num_steps
        step_counter = step_counter + 1;
        
        % Compute Laplacian (spatial derivative)
        laplacian = zeros(1, L);
        for i = 2:L-1
            laplacian(i) = (u_current(i+1) - 2*u_current(i) + u_current(i-1));
        end
        
        % Wave equation: u_next = 2*u_current - u_prev + c²*dt²*∇²u - damping
        u_next = 2*u_current - u_prev + c^2 * dt^2 * laplacian;
        u_next = u_next * (1 - damping);  % Apply damping
        
        % Visualization
        subplot(3,2,[1,2])
        plot(x, u_prev, 'b--', 'LineWidth', 1.5); hold on;
        plot(x, u_current, 'r-', 'LineWidth', 2);
        plot(x, u_next, 'g:', 'LineWidth', 1.5); hold off;
        legend('Previous (t-1)', 'Current (t)', 'Next (t+1)', 'Location', 'best');
        xlabel('Position'); ylabel('Amplitude');
        title(sprintf('🌊 Wave Propagation - Cycle %d, Step %d/%d', cycle, step, num_steps), 'FontSize', 12);
        grid on; ylim([-2, 2]);
        
        % Energy plot
        subplot(3,2,3)
        energy = sum(u_current.^2);
        energy_history = [energy_history, energy];
        if length(energy_history) > 50
            plot(energy_history(end-50:end), 'ro-', 'MarkerSize', 6, 'MarkerFaceColor', 'r', 'LineWidth', 1.5);
        else
            plot(energy_history, 'ro-', 'MarkerSize', 6, 'MarkerFaceColor', 'r', 'LineWidth', 1.5);
        end
        xlabel('Step (Last 50)'); ylabel('Energy');
        title('Wave Energy Over Time');
        grid on;
        
        % Frequency spectrum
        subplot(3,2,4)
        U = fft(u_current);
        freq = linspace(0, 1, L);
        plot(freq(1:L/2), abs(U(1:L/2)), 'b-', 'LineWidth', 1.5);
        xlabel('Frequency (normalized)'); ylabel('Magnitude');
        title('Frequency Spectrum');
        grid on;
        
        % Laplacian visualization
        subplot(3,2,5)
        plot(x, laplacian, 'm-', 'LineWidth', 1.5);
        xlabel('Position'); ylabel('∇²u');
        title('Spatial Laplacian (Curvature)');
        grid on;
        
        % Wave velocity field
        subplot(3,2,6)
        velocity = (u_current - u_prev) / dt;
        plot(x, velocity, 'c-', 'LineWidth', 1.5);
        xlabel('Position'); ylabel('∂u/∂t');
        title('Wave Velocity Field');
        grid on;
        
        % Add overall title
        sgtitle(sprintf('ARNN Wave Operator - Continuous Demo (Total Steps: %d)', step_counter), ...
            'FontSize', 14, 'FontWeight', 'bold');
        
        drawnow;
        pause(0.5);  % Pause to see animation
        
        % Update states (Velocity Verlet integration)
        u_prev = u_current;
        u_current = u_next;
    end
    
    % Store final wave state from this cycle
    wave_states = [wave_states; u_current];
    
    % Brief pause between cycles
    pause(1.0);
    fprintf('  Cycle %d complete!\n\n', cycle);
end

fprintf('\n=== All 12 cycles complete! ===\n');
fprintf('Generating summary graphs...\n\n');

%% Summary Graph 1: Energy Evolution Over All Steps
figure('Position', [150, 150, 800, 500]);
plot(1:length(energy_history), energy_history, 'b-', 'LineWidth', 2);
hold on;
% Mark cycle boundaries
for c = 1:num_cycles
    xline(c*num_steps, 'r--', 'LineWidth', 1.5);
end
hold off;
xlabel('Time Step', 'FontSize', 12);
ylabel('Total Energy', 'FontSize', 12);
title('Energy Evolution Over 12 Cycles (60 Steps)', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
legend('Energy', 'Cycle Boundary', 'Location', 'best');

%% Summary Graph 2: Wave State Evolution (Cycle Comparison)
figure('Position', [200, 200, 900, 600]);

% Plot wave states from selected cycles
subplot(2,1,1)
hold on;
plot(x, wave_states(1,:), 'b-', 'LineWidth', 2, 'DisplayName', 'Cycle 1');
plot(x, wave_states(4,:), 'g-', 'LineWidth', 2, 'DisplayName', 'Cycle 4');
plot(x, wave_states(8,:), 'r-', 'LineWidth', 2, 'DisplayName', 'Cycle 8');
plot(x, wave_states(12,:), 'm-', 'LineWidth', 2, 'DisplayName', 'Cycle 12');
hold off;
xlabel('Position', 'FontSize', 12);
ylabel('Amplitude', 'FontSize', 12);
title('Wave State Comparison (Selected Cycles)', 'FontSize', 13, 'FontWeight', 'bold');
legend('Location', 'best');
grid on;

% Energy decay pattern
subplot(2,1,2)
cycle_energies = zeros(1, num_cycles);
for c = 1:num_cycles
    cycle_energies(c) = sum(wave_states(c,:).^2);
end
bar(1:num_cycles, cycle_energies, 'FaceColor', [0.2, 0.6, 0.8]);
xlabel('Cycle Number', 'FontSize', 12);
ylabel('Energy', 'FontSize', 12);
title('Energy Per Cycle (Shows Damping Effect)', 'FontSize', 13, 'FontWeight', 'bold');
grid on;

sgtitle('12-Cycle Wave Evolution Summary', 'FontSize', 15, 'FontWeight', 'bold');

fprintf('Summary graphs displayed!\n');
