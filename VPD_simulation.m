clear; close all; clc

%% ---------------- User parameters ----------------
nu     = 1e-1;
x0     = [0.2; 0.1];
t_end  = 50;           % long enough to settle
base_h = 1e-3;
Nt     = round(t_end / base_h) + 1;
tspan  = linspace(0, t_end, Nt);
opts   = odeset('RelTol',1e-9,'AbsTol',1e-12);

%% ---------------- Step A: integrate long to reach the limit cycle
[t_all, X_all] = ode15s(@(tt,xx) vdp_rhs(tt,xx,nu), tspan, x0, opts);
x_all = X_all(:,1);

%% ---------------- Step B: estimate period from peaks late in time
late_mask = t_all > (t_end*0.5);   % only look after we've (hopefully) settled
t_late    = t_all(late_mask);
X_late    = X_all(late_mask,:);
x_late    = X_late(:,1);

% find local maxima in x_late
idx_peak = [];
for i = 2:(length(x_late)-1)
    if x_late(i) > x_late(i-1) && x_late(i) > x_late(i+1)
        idx_peak(end+1) = i; %#ok<AGROW>
    end
end
idx_peak = unique(idx_peak,'stable');

if numel(idx_peak) < 2
    error('Not enough peaks found to estimate period.');
end

% estimate period P from the last two peaks
t1 = t_late(idx_peak(end-1));
t2 = t_late(idx_peak(end));
P  = t2 - t1;
fprintf('Estimated period P ≈ %.6f\n', P);

% keep late peaks only (drop the very last one)
idx_all = idx_peak(1:end-1);
max_peaks = 40;
if numel(idx_all) > max_peaks
    idx_all = idx_all(end-max_peaks+1:end);
end

% --- Random selection from peaks ---
num_peak_samples = min(20, numel(idx_all));   % adjust as desired
rng(0);                                       % reproducible
idx_peak_rand = idx_all(randperm(numel(idx_all), num_peak_samples));

% --- Random points anywhere on the late trajectory ---
num_rand_traj = 10;                           % adjust as desired
idx_traj_rand = randi([1, length(X_late)], num_rand_traj, 1);

% --- Combine and finalize ---
idx_use = unique([idx_peak_rand(:); idx_traj_rand(:)]);
num_samples = numel(idx_use);                 % FIX: define num_samples
x_starts    = X_late(idx_use,:);

fprintf('Randomly selected %d peak-based and %d trajectory points (total %d)\n', ...
    num_peak_samples, num_rand_traj, num_samples);

%% ---------------- Step C: for each starting state, one-period monodromy
mu_all = zeros(num_samples, 2);  % Floquet multipliers (eigs of Phi(P))

for k = 1:num_samples
    x_star = x_starts(k,:).';   % column vec [x;y] at that sample

    % integrate the nonlinear system for one full period P starting at x_star
    [t_seg, X_seg] = ode15s(@(tt,xx) vdp_rhs(tt,xx,nu), [0 P], x_star, opts);

    % safety fallback if solver returns <2 points (rare)
    if numel(t_seg) < 2
        t_seg = [0; P];
        X_seg = [x_star.'; (x_star.' + P * vdp_rhs(0,x_star,nu).')];
    end

    % interpolant x(τ) so we can evaluate Jacobian along the orbit
    x_of_tau = @(tau) interp1(t_seg, X_seg, tau, 'linear').';

    % ODE for Phi: d/dτ Phi = Df(x(τ)) Phi,  Phi(0)=I (2x2)
    Phi0      = eye(2);
    Phi0_flat = Phi0(:);  % flatten (4x1)

    rhs_Phi = @(tau, Phi_flat) ...
        reshape(vdp_jacobian(x_of_tau(tau), nu),2,2) * reshape(Phi_flat,2,2);

    % integrate variational eqn over [0,P]
    [t_phi, Phi_sol] = ode15s(@(tau,phi_flat) rhs_vec(tau,phi_flat,rhs_Phi), ...
                              [0 P], Phi0_flat, opts);

    % take Phi(P)
    Phi_P = reshape(Phi_sol(end,:).', 2,2);

    % eigenvalues -> Floquet multipliers μ
    ee = eig(Phi_P);
    mu_all(k,:) = ee.';
end

%% ---------------- Step D: histogram of |μ|
mag_all = abs(mu_all);

figure(1); clf
histogram(mag_all(:,1), 'BinWidth', 0.001, 'FaceAlpha',0.6, 'EdgeColor','none'); hold on
histogram(mag_all(:,2), 'BinWidth', 0.001, 'FaceAlpha',0.6, 'EdgeColor','none');
xlabel('|μ|');
ylabel('count');
title(sprintf('Distribution of Floquet multipliers (P ≈ %.3f)', P));
legend('|μ_1|','|μ_2|','Location','best');
grid on;

% quick stats
fprintf('Mean |μ_1| = %.6f,  Mean |μ_2| = %.6f\n', ...
    mean(mag_all(:,1)), mean(mag_all(:,2)));

%% ---------------- Step E: phase portrait + sampled points
figure(2); clf
plot(X_all(:,1), X_all(:,2), 'k-', 'LineWidth', 1.5); hold on     % full traj in black
scatter(X_late(idx_peak_rand,1), X_late(idx_peak_rand,2), 40, 'b', 'filled'); % peaks (blue)
scatter(X_late(idx_traj_rand,1), X_late(idx_traj_rand,2), 40, 'r', 'filled'); % random traj (red)
xlabel('x'); ylabel('y');
title('Limit-cycle trajectory (black) with peak (blue) and random (red) samples');
legend('trajectory','peak samples','random samples','Location','best');
grid on; axis equal

%% ---------------- Helper functions ----------------
function dphi_dt = rhs_vec(tau, phi_flat, rhs_Phi_handle)
    % reshape phi_flat (4x1) -> 2x2, apply linear ODE rhs, then flatten back
    M = rhs_Phi_handle(tau, phi_flat); % 2x2
    dphi_dt = M(:);                    % return 4x1
end

function dxdt = vdp_rhs(~, x, nu)
    % Van der Pol–type system:
    %  dx/dt = -1 - x + 8 y^3
    %  dy/dt = (1/nu) * (-x + y - y^3)
    dx = -1 - x(1) + 8*x(2)^3;
    dy = (1/nu) * (-x(1) + x(2) - x(2)^3);
    dxdt = [dx; dy];
end

function J = vdp_jacobian(z, nu)
    % Jacobian of vdp_rhs at state z = [x;y]
    y = z(2);
    df1_dx = -1;
    df1_dy = 24*y^2;
    df2_dx = -(1/nu);
    df2_dy = (1/nu)*(1 - 3*y^2);
    J = [ df1_dx, df1_dy;
          df2_dx, df2_dy ];
end
