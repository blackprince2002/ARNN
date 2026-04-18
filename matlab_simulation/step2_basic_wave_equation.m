% STEP 2: Basic Wave Equation Demonstration
% Shows the fundamental wave equation: ∂²u/∂t² = c²∇²u
% Simplest case: 1D string vibration

clear all; close all; clc;

fprintf('=== STEP 2: The Wave Equation ===\n');
fprintf('Demonstrating: ∂²u/∂t² = c²∇²u\n\n');

%% Parameters
L = 500;               % Spatial points
dx = 1.0;              % Spatial step
dt = 0.1;              % Time step
c = 1.0;               % Wave velocity
num_steps = 50;        % Animation steps

%% Initial condition: Wave pulse with initial rightward velocity
x = linspace(0, L*dx, L);

% Create initial displacement (Gaussian pulse)
pulse_center = 150;  % Start left of center
pulse_width = 25;
u_current = zeros(1, L);
for i = 1:L
    % Gaussian pulse shape (smooth wave packet)
    u_current(i) = exp(-((i - pulse_center) / pulse_width)^2);
end

% Create u_prev by shifting the entire pulse LEFT (so wave moves RIGHT)
% For rightward motion: u_prev should be where the wave WAS (to the left)
velocity_shift = 5;  % Grid points shift (controls initial speed)
u_prev = zeros(1, L);
for i = 1:L
    i_prev = i + velocity_shift;  % Look to the RIGHT in u_current
    if i_prev >= 1 && i_prev <= L
        u_prev(i) = u_current(i_prev);  % u_prev gets value from right
    end
end

% This creates: u_prev has peak at position (150-5=145)
%               u_current has peak at position 150
% So wave moved from 145→150, meaning rightward velocity!

%% Setup figure
figure('Position', [100, 100, 1200, 800]);

fprintf('Simulating wave propagation...\n');

%% Time evolution
for step = 1:num_steps
    %% Compute Laplacian (∇²u)
    laplacian = zeros(1, L);
    for i = 2:L-1
        % Central difference: (u[i-1] - 2u[i] + u[i+1]) / dx²
        laplacian(i) = (u_current(i+1) - 2*u_current(i) + u_current(i-1)) / dx^2;
    end
    % Fixed boundary conditions
    laplacian(1) = 0;
    laplacian(L) = 0;
    
    %% Wave equation: ∂²u/∂t² = c²∇²u
    % Using Velocity Verlet integration:
    u_next = 2*u_current - u_prev + c^2 * dt^2 * laplacian;
    
    % Enforce boundary conditions (fixed ends)
    u_next(1) = 0;
    u_next(L) = 0;
    
    %% Visualization
    subplot(3,2,[1,2])
    plot(x, u_current, 'b-', 'LineWidth', 3);
    hold on;
    plot(x, u_prev, 'r--', 'LineWidth', 1.5, 'Color', [0.7 0.7 0.7]);
    plot([x(1), x(end)], [0, 0], 'k-', 'LineWidth', 1);
    hold off;
    xlabel('Position (x)', 'FontSize', 12);
    ylabel('Displacement u(x,t)', 'FontSize', 12);
    title(sprintf('Wave Propagation - Step %d/%d', step, num_steps), 'FontSize', 13, 'FontWeight', 'bold');
    legend('Current wave', 'Previous step', 'Location', 'northeast');
    grid on;
    ylim([-1, 1.2]);
    
    % Show the equation
    subplot(3,2,3)
    axis off;
    text(0.1, 0.9, 'THE WAVE EQUATION:', 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'blue');
    text(0.1, 0.70, '∂²u/∂t² = c²∇²u', 'FontSize', 16, 'FontWeight', 'bold');
    text(0.1, 0.50, 'Components:', 'FontSize', 12, 'FontWeight', 'bold');
    text(0.15, 0.38, '• u = displacement (wave height)', 'FontSize', 10);
    text(0.15, 0.28, '• c = wave velocity (speed)', 'FontSize', 10);
    text(0.15, 0.18, '• ∇²u = Laplacian (curvature)', 'FontSize', 10);
    text(0.1, 0.05, '→ Curvature drives acceleration', 'FontSize', 11, 'Color', 'red', 'FontWeight', 'bold');
    
    % Plot Laplacian
    subplot(3,2,4)
    plot(x, laplacian, 'm-', 'LineWidth', 2.5);
    hold on;
    plot([x(1), x(end)], [0, 0], 'k--');
    hold off;
    xlabel('Position (x)', 'FontSize', 12);
    ylabel('∇²u (Laplacian)', 'FontSize', 12);
    title('Spatial Laplacian = Curvature', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    text(50, max(laplacian)*0.7, '← Positive = Accelerate UP', 'FontSize', 9, 'Color', 'green');
    text(350, min(laplacian)*0.7, '← Negative = Accelerate DOWN', 'FontSize', 9, 'Color', 'red');
    
    % Energy conservation
    subplot(3,2,5)
    kinetic_energy = sum((u_current - u_prev).^2) / (2*dt^2);
    potential_energy = sum(u_current.^2) / 2;
    total_energy = kinetic_energy + potential_energy;
    
    if step == 1
        energy_history = total_energy;
        ke_history = kinetic_energy;
        pe_history = potential_energy;
    else
        energy_history = [energy_history, total_energy];
        ke_history = [ke_history, kinetic_energy];
        pe_history = [pe_history, potential_energy];
    end
    
    plot(1:step, energy_history, 'k-', 'LineWidth', 2.5); hold on;
    plot(1:step, ke_history, 'r--', 'LineWidth', 1.5);
    plot(1:step, pe_history, 'b--', 'LineWidth', 1.5);
    hold off;
    xlabel('Time Step', 'FontSize', 11);
    ylabel('Energy', 'FontSize', 11);
    title('Energy Conservation', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Total', 'Kinetic', 'Potential', 'Location', 'best');
    grid on;
    
    % Phase space (position vs velocity)
    subplot(3,2,6)
    velocity = (u_current - u_prev) / dt;
    plot(u_current, velocity, 'ro', 'MarkerSize', 4, 'MarkerFaceColor', 'r');
    xlabel('Displacement u', 'FontSize', 11);
    ylabel('Velocity ∂u/∂t', 'FontSize', 11);
    title('Phase Space Portrait', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    axis equal;
    xlim([-1, 1]);
    ylim([-5, 5]);
    
    sgtitle('STEP 2: Wave Equation Solving (∂²u/∂t² = c²∇²u)', 'FontSize', 15, 'FontWeight', 'bold');
    
    drawnow;
    pause(0.1);
    
    %% Update for next iteration
    u_prev = u_current;
    u_current = u_next;
end

fprintf('\n✓ Step 2 complete!\n');
fprintf('Key finding: Wave equation naturally propagates patterns\n');
fprintf('   → Laplacian (∇²u) acts as spatial feature detector\n\n');
fprintf('Next: Step 3a - Laplacian as feature extractor\n');
