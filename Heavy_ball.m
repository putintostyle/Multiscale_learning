%% Heavy-Ball (Polyak momentum) via semi-implicit discretization
%   v_{k+1} = (1 - gamma*h) * v_k - h * grad f(x_k)
%   x_{k+1} = x_k + h * v_{k+1}
% Mapping to two-step HB: s = h^2, beta = 1 - gamma*h

clear; close all; clc

%% --- Problem: convex quadratic f(x) = 0.5 * x' * Q * x
% Choose an ill-conditioned Q to visualize acceleration
L   = 25;                  % largest eigenvalue
mu  = 1;                   % smallest eigenvalue
Q   = diag([L, mu]);       % SPD matrix
f   = @(x) 0.5 * (x.' * (Q * x));
g   = @(x) Q * x;          % gradient

x_star = [0;0];            % minimizer

%% --- Discretization parameters
h      = 1e-2;             % time step (requested)
gamma  = 10;               % damping (=> beta = 1 - gamma*h = 0.9)
beta   = 1 - gamma*h;      % momentum coefficient (0 <= beta < 1)
s      = h^2;              % equivalent gradient step in two-step HB
fprintf('h = %.2e, gamma = %.3g  =>  beta = %.3f,  s = h^2 = %.2e\n', h, gamma, beta, s);

%% --- Simulation setup
K      = 1e+5;             % total iterations
x0     = [2; -1];          % initial point
v0     = [0; 0];           % start from rest (standard)
x      = x0;
v      = v0;

% For logging
hist_x  = zeros(2, K+1); hist_x(:,1) = x;
hist_f  = zeros(1, K+1); hist_f(1)   = f(x);
hist_gn = zeros(1, K+1); hist_gn(1)  = norm(g(x));

%% --- Iterate (heavy-ball, symplectic Euler)
for k = 1:K
    v = (1 - gamma*h) * v - h * g(x);  % velocity update
    x = x + h * v;                     % position update

    hist_x(:,k+1) = x;
    hist_f(k+1)   = f(x);
    hist_gn(k+1)  = norm(g(x));
end

%% --- Two-step HB equivalence check (optional)
% x_{k+1} = x_k - s * grad f(x_k) + beta * (x_k - x_{k-1})
% Uncomment to sanity-check numerically by re-running with this form.
% {
x_ts    = x0;
x_prev  = x0;
% kick-off step equals "start from rest":
x_ts    = x_ts - s * g(x_ts);    % x1
for k = 2:K+1
    x_next = x_ts - s * g(x_ts) + beta * (x_ts - x_prev);
    x_prev = x_ts;
    x_ts   = x_next;
end
fprintf('Two-step/HB vs symplectic final mismatch: %.3e\n', norm(x - x_ts));
% }

%% --- Plots
figure(1); clf
subplot(1,2,1);
semilogy(0:K, hist_f - f(x_star) + eps, 'LineWidth', 1.5);
xlabel('iteration k'); ylabel('f(x_k) - f(x^\ast)');
title('Function value decay (HB, h=1e-2, \beta=0.9)'); grid on

subplot(1,2,2); 
plot(hist_x(1,:), hist_x(2,:), '-', 'LineWidth', 1.5); hold on
plot(x0(1), x0(2), 'o', 'MarkerSize', 6, 'DisplayName','x_0');
plot(0,0,'r*','MarkerSize',8,'DisplayName','x^\ast');
xlabel('x^{(1)}'); ylabel('x^{(2)}'); axis equal; grid on
title('Trajectory in parameter space'); legend('Location','best')

%% --- Print a small summary
fprintf('Final f(x_K) - f(x^*): %.3e\n', hist_f(end) - f(x_star));
fprintf('Final ||grad f(x_K)||: %.3e\n', hist_gn(end));
