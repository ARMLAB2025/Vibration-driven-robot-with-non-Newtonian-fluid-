# Vibration-driven-robot-with-non-Newtonian-fluid-
%% Optimization and Parametric Study for Non-Newtonian Damping Robot
clear; clc; close all;

%% ------------------- Parameter bounds -------------------
bounds.M     = [0.10, 0.20];   % kg
bounds.m     = [0.008,0.020];  % kg
bounds.k     = [60, 200];      % N/m
bounds.omega = [20, 150];      % rad/s
bounds.c0    = [0.5, 2.0];     % N*s/m
bounds.beta  = [0.01, 0.2];    % -
bounds.n     = [0.5, 2.0];     % shear thinning/thickening

d = 0.15; L = 0.015; g = 9.81; phi0 = pi/2; alpha = 0;
mu_f = 0.1; % friction coefficient
tspan = [0 15]; opts = odeset('RelTol',1e-6,'AbsTol',1e-8);

%% ------------------- Latin Hypercube Sampling -------------------
Nsamp = 40; % number of design points
Xlhs = lhsdesign(Nsamp,7); % normalized [0,1]

% Scale to bounds
scale = @(x,lo,hi) lo + (hi-lo).*x;
params = table;
params.M     = scale(Xlhs(:,1),bounds.M(1),bounds.M(2));
params.m     = scale(Xlhs(:,2),bounds.m(1),bounds.m(2));
params.k     = scale(Xlhs(:,3),bounds.k(1),bounds.k(2));
params.omega = scale(Xlhs(:,4),bounds.omega(1),bounds.omega(2));
params.c0    = scale(Xlhs(:,5),bounds.c0(1),bounds.c0(2));
params.beta  = scale(Xlhs(:,6),bounds.beta(1),bounds.beta(2));
params.n     = scale(Xlhs(:,7),bounds.n(1),bounds.n(2));

%% ------------------- Simulations -------------------
metrics = table('Size',[Nsamp 5], ...
    'VariableTypes',{'double','double','double','double','double'}, ...
    'VariableNames',{'Vavg','Eact','Jrms','Contact','CoT'});

for ii=1:Nsamp
    M=params.M(ii); m=params.m(ii); k=params.k(ii);
    omega=params.omega(ii); c0=params.c0(ii);
    beta=params.beta(ii); n=params.n(ii);

    % Initial condition [x1; x2; v1; v2; phi; omega]
    X0 = [0; d; 0; 0; phi0; omega];

    [t,X] = ode15s(@(tt,XX) dynamics(tt,XX,M,m,k,omega,c0,beta,n,L,d,g,alpha,mu_f), ...
                   tspan,X0,opts);
    if isempty(X)
        metrics{ii,:} = NaN;
        continue;
    end

    x1=X(:,1); x2=X(:,2); v2=X(:,4); phi=X(:,5); om=X(:,6);

    % Compute metrics
    Ti = floor(length(t)/3); Tf = length(t); % discard transient
    dt = t(Tf)-t(Ti);
    Vavg = (mean(x2(Tf))-mean(x2(Ti)))/dt;

    ddx2 = gradient(v2,t);
    Torque = m*L^2*alpha - m*L.*ddx2.*sin(phi) + m*g*L.*cos(phi);
    Power  = Torque.*om; Power(~isfinite(Power))=0;
    Eact = trapz(t(Ti:Tf),abs(Power(Ti:Tf)));

    Jrms = sqrt( mean( v2(Ti:Tf).^2 ) );

    % Contact metric (min N2)
    N2 = (M+m)*g + m*L*alpha*cos(phi) - m*L*om.^2.*sin(phi);
    Contact = min(N2);

    dx = mean(x2(Tf))-mean(x2(Ti));
    Mtot = M+M+m;
    if dx>0
        CoT = Eact/(Mtot*dx);
    else
        CoT = NaN;
    end

    metrics{ii,:} = [Vavg,Eact,Jrms,Contact,CoT];
end

%% ------------------- Analysis and Plots -------------------

% Main effects plots
figure;
subplot(2,2,1); scatter(params.k,metrics.Vavg,'filled'); xlabel('k'); ylabel('Vavg');
subplot(2,2,2); scatter(params.omega,metrics.Vavg,'filled'); xlabel('\omega'); ylabel('Vavg');
subplot(2,2,3); scatter(params.c0,metrics.Eact,'filled'); xlabel('c0'); ylabel('Eact');
subplot(2,2,4); scatter(params.beta,metrics.Eact,'filled'); xlabel('\beta'); ylabel('Eact');
sgtitle('Main effects: speed & energy');

% Response map (Vavg over k,omega)
figure;
scatter3(params.k,params.omega,metrics.Vavg,60,metrics.Vavg,'filled');
xlabel('k'); ylabel('\omega'); zlabel('Vavg'); colorbar; title('Response map: Vavg');

% Sensitivity (simple correlation-based index)
Xvars = [params.k params.omega params.c0 params.beta params.n];
names = {'k','\omega','c0','\beta','n'};
S = abs(corr(Xvars,metrics.Vavg,'Rows','complete'));
figure; bar(S); set(gca,'XTickLabel',names);
title('Sensitivity indices for Vavg');

% Pareto front (Vavg vs Eact vs Jrms)
figure;
scatter3(metrics.Vavg,metrics.Eact,metrics.Jrms,60,params.n,'filled');
xlabel('Vavg'); ylabel('Eact'); zlabel('Jrms'); colorbar;
title('Pareto exploration (colored by n)');

% CoT vs omega
figure;
scatter(params.omega,metrics.CoT,60,metrics.k,'filled');
xlabel('\omega'); ylabel('CoT'); colorbar; title('Cost of Transport vs \omega (color=k)');

%% ------------------- Dynamics function -------------------
function dX = dynamics(~,X,M,m,k,omega,c0,beta,n,L,d,g,alpha,mu)
    x1=X(1); x2=X(2); v1=X(3); v2=X(4); phi=X(5); om=X(6);

    c = c0*(1+beta*abs(om)^n);
    Fsd = k*(x2-x1-d)+c*(v2-v1);

    N1 = M*g;
    N2 = (M+m)*g + m*L*alpha*cos(phi) - m*L*om^2*sin(phi);

    SigmaFx1 = Fsd;
    SigmaFx2 = m*L*om^2*cos(phi) + m*L*alpha*sin(phi) - Fsd;

    R1=friction(SigmaFx1,v1,N1,mu);
    R2=friction(SigmaFx2,v2,N2,mu);

    a1 = (-k*(x1-x2+d)-c*(v1-v2)-R1)/M;
    a2 = (m*L*om^2*cos(phi)+m*L*alpha*sin(phi)-R2 ...
        -k*(x2-x1-d)-c*(v2-v1))/(M+m);

    dX=[v1;v2;a1;a2;om;alpha];
end

function R=friction(SigmaFx,v,N,mu)
    tol=1e-6; N=max(N,0);
    if abs(v)<=tol
        if abs(SigmaFx)<=mu*N
            R=SigmaFx;
        else
            R=mu*N*sign(SigmaFx);
        end
    else
        R=mu*N*sign(v);
    end
    if ~isfinite(R), R=0; end
end


 %% Sweep over angular velocity of rotor (omega)
% Includes Drift velocity, Energy, Average Power, Cost of Transport

clear; clc; close all;

%% ----- Fixed parameters -----
M1   = 0.12; M2 = 0.12; m = 0.012;
L    = 0.015; phi0 = pi/2; d = 0.15;
mu   = 0.1; g = 9.81;

% Base stiffness and damping values (you can adjust or sweep separately)
k0  = 130;      % N/m
c0  = 1.0;      % N*s/m

% Non-Newtonian damping parameters
beta = 0.05;    % strength
n    = 1.0;     % exponent (n=1 linear, >1 shear-thickening, <1 thinning)

alpha = 0;      % rotor angular acceleration (keep constant omega)
tspan = [0 30]; % seconds
opts = odeset('RelTol',1e-7,'AbsTol',1e-9,'MaxStep',1e-3);
solver = @ode15s;

Mtotal = M1 + M2 + m;

%% Sweep range for angular velocity (rad/s)
omega_values = linspace(10,150,8);  % test from slow to fast

% Preallocate results
Vdrift = zeros(size(omega_values));
Energy = zeros(size(omega_values));
Pavg   = zeros(size(omega_values));
CoT    = zeros(size(omega_values));

%% Loop over omega values
for ii = 1:length(omega_values)
    omega0 = omega_values(ii);

    % Initial state [x1; x2; v1; v2; phi; omega]
    X0 = [0; d; 0; 0; phi0; omega0];

    % Run dynamics
    [t,X] = solver(@(tt,XX) dynamics(tt,XX,M1,M2,m,L,k0,d,mu,g,alpha,c0,beta,n), tspan, X0, opts);

    if isempty(X)
        Vdrift(ii) = NaN; Energy(ii)=NaN; Pavg(ii)=NaN; CoT(ii)=NaN;
        continue;
    end

    x1  = X(:,1); x2  = X(:,2);
    v2  = X(:,4); phi = X(:,5); om = X(:,6);

    % Drift velocity
    Xm = 0.5*(x1+x2);
    dx = Xm(end) - Xm(1);
    Vdrift(ii) = dx / (t(end)-t(1));

    % Power/Energy
    ddx2 = gradient(v2,t);
    Torque = m*L^2*alpha - m*L.*ddx2.*sin(phi) + m*g*L.*cos(phi);
    Power  = Torque .* om;
    Power(~isfinite(Power)) = 0;
    Energy(ii) = trapz(t, abs(Power));
    Pavg(ii)   = mean(abs(Power));

    % Cost of transport = Energy / (Mass * distance)
    if dx > 0
        CoT(ii) = Energy(ii) / (Mtotal * dx);
    else
        CoT(ii) = NaN; % avoid division by zero or backward drift
    end
end

%% ----- Plots -----
figure;
plot(omega_values, Vdrift,'-o','LineWidth',1.6);
xlabel('\omega [rad/s]'); ylabel('Drift velocity [m/s]');
title('Drift velocity vs rotor angular velocity'); grid on;

figure;
plot(omega_values, Energy,'-o','LineWidth',1.6);
xlabel('\omega [rad/s]'); ylabel('Total Energy [J]');
title('Energy consumption vs rotor angular velocity'); grid on;

figure;
plot(omega_values, Pavg,'-o','LineWidth',1.6);
xlabel('\omega [rad/s]'); ylabel('Average Power [W]');
title('Average power vs rotor angular velocity'); grid on;

figure;
plot(omega_values, CoT,'-o','LineWidth',1.6);
xlabel('\omega [rad/s]'); ylabel('Cost of Transport (J/(kg·m))');
title('CoT vs rotor angular velocity'); grid on;

%% ----- Dynamics function (same as before) -----
function dX = dynamics(~, X, M1,M2,m,L,k,d,mu,g,alpha,c0,beta,n)
    x1 = X(1); x2 = X(2); v1 = X(3); v2 = X(4); phi = X(5); om = X(6);

    % Non-Newtonian damping
    c = c0 * (1 + beta * (abs(om).^n));

    % Spring-damper force
    Fsd = k*(x2 - x1 - d) + c*(v2 - v1);

    % Normal forces
    N1 = max(0, M1*g);
    N2 = max(0, (M2+m)*g + m*L*alpha*cos(phi) - m*L*om.^2.*sin(phi));

    SigmaFx1 = Fsd;
    SigmaFx2 = m*L*om.^2.*cos(phi) + m*L*alpha.*sin(phi) - Fsd;

    R1 = computeFriction(SigmaFx1, v1, N1, mu);
    R2 = computeFriction(SigmaFx2, v2, N2, mu);

    a1 = (-k*(x1 - x2 + d) - c*(v1 - v2) - R1)/M1;
    a2 = (m*L*om.^2.*cos(phi) + m*L*alpha.*sin(phi) - R2 ...
         - k*(x2 - x1 - d) - c*(v2 - v1))/(M2+m);

    dX = [v1; v2; a1; a2; om; alpha];
end

function R = computeFriction(SigmaFx, v, N, mu)
    tol = 1e-8;
    N = max(N,0);
    if abs(v) <= tol
        if abs(SigmaFx) <= mu*N
            R = SigmaFx;
        else
            R = mu*N*sign(SigmaFx);
        end
    else
        R = mu*N*sign(v);
    end
    if ~isfinite(R), R=0; end
end


%% two-module vibro-robot: parametric sweep with c(omega) nonlinear damping
% Damping coefficient is evaluated at each time step as:
%   c(omega) = c0 * (1 + beta * |omega|^n)
% where omega is the instantaneous rotor angular velocity in the state.
%
% Outputs:
% - drift velocity, total energy, average power (matrices)
% - line plots (low vs high damping), 3D surfaces (k, c0, metric)
% - safety checks: clip normal force, avoid NaNs

clear; clc; close all;

%% ----- Fixed parameters (Table 1 base values) -----
M1   = 0.12;    % kg
M2   = 0.12;    % kg
m    = 0.012;   % kg
L    = 0.015;   % m
phi0 = pi/2;    % initial angle
d    = 0.15;    % spring rest length [m]
mu   = 0.1;     % friction coeff (mu_s = mu_k)
g    = 9.81;    % gravity
alpha = 0;      % angular acceleration (set zero for constant omega here)
% NOTE: you can set alpha != 0 if you want omega to change in time

%% ----- Simulation settings -----
tspan = [0 30];      % seconds (longer to accumulate drift)
solver = @ode15s;    % stiff solver (safer for possible stiffness)
opts = odeset('RelTol',1e-7,'AbsTol',1e-9,'MaxStep',1e-3);

%% ----- Parametric sweep ranges -----
k_values  = linspace(60,200,7);      % spring stiffness sweep [N/m]
c0_values = linspace(0.3,2.5,7);     % base damping scale [N*s/m]
% optionally you could sweep omega too (below is a single nominal value)
omega_nominal = 50;                  % rad/s initial rotor speed

%% ----- Non-Newtonian damping shape parameters -----
beta = 0.05;   % strength of dependence on |omega|
n    = 1.0;    % exponent: n>1 shear-thickening, n<1 shear-thinning

%% ----- Preallocate result matrices -----
NK = length(k_values);
NC = length(c0_values);
Vdrift = zeros(NK,NC);
Energy = zeros(NK,NC);
Pavg   = zeros(NK,NC);

%% ----- Sweep loop -----
for i = 1:NK
  for j = 1:NC
    k  = k_values(i);
    c0 = c0_values(j);

    % initial state: [x1; x2; v1; v2; phi; omega]
    X0 = [0; d; 0; 0; phi0; omega_nominal];

    % run the ODE
    try
      [t,X] = solver(@(tt,XX) dynamics(tt,XX, M1,M2,m,L,k,d,mu,g,alpha,c0,beta,n), tspan, X0, opts);
    catch ME
      warning('Solver failed at k=%.2f, c0=%.2f: %s', k, c0, ME.message);
      t = [];
      X = [];
    end

    % If solver produced no data, mark NaNs and continue
    if isempty(t) || isempty(X)
      Vdrift(i,j) = NaN;
      Energy(i,j) = NaN;
      Pavg(i,j)   = NaN;
      continue;
    end

    % Extract relevant signals
    x1  = X(:,1); x2  = X(:,2);
    v1  = X(:,3); v2  = X(:,4);
    phi = X(:,5); om = X(:,6);

    % compute drift velocity (average position)
    Xm = 0.5*(x1 + x2);
    Vdrift(i,j) = (Xm(end) - Xm(1)) / (t(end) - t(1));

    % compute torque, power, energy per paper eqs (24)-(26)
    % robust numerical accel:
    ddx2 = gradient(v2, t);                 % numerical a2
    % Eq. (24) from paper: T = mL^2*alpha - mL * x2_ddot * sin(phi) + m g L cos(phi)
    Torque = m*L^2.*alpha - m*L.*ddx2.*sin(phi) + m*g*L.*cos(phi);
    Power  = Torque .* om;                  % instantaneous power P = T * omega
    % numerical safety: replace NaNs/Infs with zeros
    Power(~isfinite(Power)) = 0;
    Energy(i,j) = trapz(t, abs(Power));    % total absolute energy consumed
    Pavg(i,j)   = mean(abs(Power));        % average absolute power
  end
end

%% ----- Quick sanity display ----- 
fprintf('Sweep complete. NaN counts: Vdrift=%d Energy=%d Pavg=%d\n', ...
    sum(isnan(Vdrift(:))), sum(isnan(Energy(:))), sum(isnan(Pavg(:))));

%% ----- Line plots (low vs high damping examples) -----
figure('Name','Drift vs k (low/high c0)');
plot(k_values, Vdrift(:,1),'-o','LineWidth',1.6); hold on;
plot(k_values, Vdrift(:,end),'-s','LineWidth',1.6);
xlabel('Stiffness k [N/m]'); ylabel('Drift velocity [m/s]');
legend(sprintf('c0=%.2f',c0_values(1)), sprintf('c0=%.2f',c0_values(end)), 'Location','best');
title('Drift velocity vs stiffness (low vs high base damping)');
grid on;

figure('Name','Energy vs k (low/high c0)');
plot(k_values, Energy(:,1),'-o','LineWidth',1.6); hold on;
plot(k_values, Energy(:,end),'-s','LineWidth',1.6);
xlabel('Stiffness k [N/m]'); ylabel('Total energy [J]');
legend(sprintf('c0=%.2f',c0_values(1)), sprintf('c0=%.2f',c0_values(end)), 'Location','best');
title('Energy vs stiffness (low vs high base damping)');
grid on;

figure('Name','Average Power vs k (low/high c0)');
plot(k_values, Pavg(:,1),'-o','LineWidth',1.6); hold on;
plot(k_values, Pavg(:,end),'-s','LineWidth',1.6);
xlabel('Stiffness k [N/m]'); ylabel('Average power [W]');
legend(sprintf('c0=%.2f',c0_values(1)), sprintf('c0=%.2f',c0_values(end)), 'Location','best');
title('Average power vs stiffness (low vs high base damping)');
grid on;

%% ----- 3D surface plots -----
[Kgrid, Cgrid] = meshgrid(k_values, c0_values);  % note dimension ordering for surf

figure('Name','3D Drift surface');
surf(Kgrid, Cgrid, Vdrift'); shading interp; colorbar;
xlabel('k [N/m]'); ylabel('c0 [N*s/m]'); zlabel('Drift velocity [m/s]');
title(sprintf('Drift velocity (c(\\omega)=c0*(1+%.3f*|\\omega|^{%.2f}))', beta, n));

figure('Name','3D Energy surface');
surf(Kgrid, Cgrid, Energy'); shading interp; colorbar;
xlabel('k [N/m]'); ylabel('c0 [N*s/m]'); zlabel('Total Energy [J]');
title('Energy consumption');

figure('Name','3D AveragePower surface');
surf(Kgrid, Cgrid, Pavg'); shading interp; colorbar;
xlabel('k [N/m]'); ylabel('c0 [N*s/m]'); zlabel('Average Power [W]');
title('Average power');

%% ----- OPTIONAL: visualize one representative time-series (middle case) -----
mi = ceil(NK/2); mj = ceil(NC/2);
k_ex = k_values(mi); c0_ex = c0_values(mj);
X0 = [0; d; 0; 0; phi0; omega_nominal];
[t_ex, X_ex] = solver(@(tt,XX) dynamics(tt,XX, M1,M2,m,L,k_ex,d,mu,g,alpha,c0_ex,beta,n), tspan, X0, opts);
x1_ex = X_ex(:,1); x2_ex = X_ex(:,2); v1_ex = X_ex(:,3); v2_ex = X_ex(:,4); phi_ex = X_ex(:,5); om_ex = X_ex(:,6);
Xm_ex = 0.5*(x1_ex+x2_ex);
figure('Name','Representative time-series');
subplot(3,1,1); plot(t_ex, x1_ex,'b',t_ex,x2_ex,'r'); legend('x1','x2'); ylabel('x [m]'); grid on;
subplot(3,1,2); plot(t_ex, v1_ex,'b',t_ex,v2_ex,'r'); legend('v1','v2'); ylabel('v [m/s]'); grid on;
subplot(3,1,3); plot(t_ex, Xm_ex,'k'); ylabel('Xm [m]'); xlabel('t [s]'); grid on;

%% ----- Dynamics function (uses c = c0*(1+beta*|omega|^n) ) -----
function dX = dynamics(~, X, M1,M2,m,L,k,d,mu,g,alpha,c0,beta,n)
    % unpack
    x1 = X(1); x2 = X(2); v1 = X(3); v2 = X(4); phi = X(5); om = X(6);

    % compute instantaneous damping coefficient (non-Newtonian)
    c = c0 * (1 + beta * (abs(om).^n));

    % spring + damper force (positive forward on front mass)
    Fsd = k*(x2 - x1 - d) + c*(v2 - v1);

    % normal forces (clip below at zero to avoid negative normal)
    N1 = max(0, M1 * g);
    N2 = max(0, (M2 + m) * g + m*L*alpha*cos(phi) - m*L*om.^2.*sin(phi));

    % horizontal force sums excluding friction
    SigmaFx1 = Fsd;
    SigmaFx2 = m*L*om.^2.*cos(phi) + m*L*alpha.*sin(phi) - Fsd;

    % friction (stick-slip) - robust version (clips near-zero)
    R1 = computeFriction(SigmaFx1, v1, N1, mu);
    R2 = computeFriction(SigmaFx2, v2, N2, mu);

    % accelerations using Eqs (8) and (3) modified with damper
    a1 = (-k*(x1 - x2 + d) - c*(v1 - v2) - R1) / M1;
    a2 = (m*L*om.^2.*cos(phi) + m*L*alpha.*sin(phi) - R2 ...
          - k*(x2 - x1 - d) - c*(v2 - v1)) / (M2 + m);

    % rotor dynamics: phi_dot = omega, omega_dot = alpha (alpha may be 0)
    phidot = om;
    omegadot = alpha;

    % guard against NaNs/infs by clamping (very conservative)
    if ~isfinite(a1), a1 = 0; end
    if ~isfinite(a2), a2 = 0; end
    if ~isfinite(phidot), phidot = 0; end
    if ~isfinite(omegadot), omegadot = 0; end

    dX = [v1; v2; a1; a2; phidot; omegadot];
end

%% ----- Friction helper -----
function R = computeFriction(SigmaFx, v, N, mu)
    tol = 1e-8;
    % ensure N>=0
    N = max(N, 0);
    if abs(v) <= tol
        if abs(SigmaFx) <= mu * N
            R = SigmaFx;  % stick: friction exactly balances
        else
            R = mu * N * sign(SigmaFx); % impending slip
        end
    else
        R = mu * N * sign(v);   % kinetic friction
    end
    if ~isfinite(R), R = 0; end
end

% Parametric study with 3D surfaces + average power plots

clear; clc;

%% Fixed parameters
M1   = 0.12;  M2   = 0.12;  m    = 0.012;
L    = 0.015; omega= 50;    alpha= 0;     
phi0 = pi/2;  d    = 0.15;  mu   = 0.1;
g    = 9.81;  beta = 0.05;

tspan = [0 20]; % longer run for visible drift
opts = odeset('RelTol',1e-7,'AbsTol',1e-8,'MaxStep',1e-3);

%% Sweep ranges
k_values  = linspace(60,200,5);     % spring stiffness sweep
c0_values = linspace(0.5,2.0,5);    % base damping sweep

% Preallocate results
Vdrift  = zeros(length(k_values),length(c0_values));
Energy  = zeros(length(k_values),length(c0_values));
Pavg    = zeros(length(k_values),length(c0_values));

%% Run sweep
for i = 1:length(k_values)
    for j = 1:length(c0_values)
        k  = k_values(i);
        c0 = c0_values(j);

        % Initial condition
        X0 = [0; d; 0; 0; phi0; omega]; 

        [t,X] = ode45(@(t,X) f(t,X,M1,M2,m,L,k,d,mu,g,alpha,c0,beta), tspan, X0, opts);

        x1 = X(:,1); x2 = X(:,2); v2 = X(:,4);
        phi = X(:,5); om = X(:,6);

        % Drift velocity
        Xm = 0.5*(x1+x2);
        Vdrift(i,j) = (Xm(end)-Xm(1))/(t(end)-t(1));

        % Power/Energy
        ddx2 = gradient(v2,t);
        Torque = m*L^2*alpha - m*L.*ddx2.*sin(phi) + m*g*L*cos(phi);
        Power  = Torque .* om;
        Energy(i,j) = trapz(t, abs(Power));
        Pavg(i,j)   = mean(abs(Power));
    end
end

%% ---- Line Plots ----
% Drift velocity vs stiffness
figure;
plot(k_values, Vdrift(:,1),'-o','LineWidth',1.5); hold on;
plot(k_values, Vdrift(:,end),'-o','LineWidth',1.5);
xlabel('Spring stiffness k [N/m]'); ylabel('Drift velocity [m/s]');
legend(sprintf('c0=%.1f',c0_values(1)), sprintf('c0=%.1f',c0_values(end)));
title('Drift velocity vs stiffness (low vs high damping)'); grid on;

% Energy vs stiffness
figure;
plot(k_values, Energy(:,1),'-o','LineWidth',1.5); hold on;
plot(k_values, Energy(:,end),'-o','LineWidth',1.5);
xlabel('Spring stiffness k [N/m]'); ylabel('Energy [J]');
legend(sprintf('c0=%.1f',c0_values(1)), sprintf('c0=%.1f',c0_values(end)));
title('Energy vs stiffness'); grid on;

% Average Power vs stiffness
figure;
plot(k_values, Pavg(:,1),'-o','LineWidth',1.5); hold on;
plot(k_values, Pavg(:,end),'-o','LineWidth',1.5);
xlabel('Spring stiffness k [N/m]'); ylabel('Average Power [W]');
legend(sprintf('c0=%.1f',c0_values(1)), sprintf('c0=%.1f',c0_values(end)));
title('Average Power vs stiffness'); grid on;

%% ---- 3D Surface Plots ----
[Kgrid, Cgrid] = meshgrid(k_values, c0_values);

figure;
surf(Kgrid, Cgrid, Vdrift'); shading interp; colorbar;
xlabel('Stiffness k [N/m]'); ylabel('Damping c0 [N·s/m]');
zlabel('Drift velocity [m/s]');
title('3D surface: Drift velocity vs k and c0');

figure;
surf(Kgrid, Cgrid, Energy'); shading interp; colorbar;
xlabel('Stiffness k [N/m]'); ylabel('Damping c0 [N·s/m]');
zlabel('Energy [J]');
title('3D surface: Energy vs k and c0');

figure;
surf(Kgrid, Cgrid, Pavg'); shading interp; colorbar;
xlabel('Stiffness k [N/m]'); ylabel('Damping c0 [N·s/m]');
zlabel('Average Power [W]');
title('3D surface: Average Power vs k and c0');

%% ---------- Dynamics ----------
function dX = f(~, X, M1,M2,m,L,k,d,mu,g,alpha,c0,beta)
    x1 = X(1); x2 = X(2); v1 = X(3); v2 = X(4); phi = X(5); om = X(6);
    c = c0*(1 + beta*abs(om)); % nonlinear damping
    Fsd = k*(x2 - x1 - d) + c*(v2 - v1);

    N1 = M1*g;
    N2 = (M2+m)*g + m*L*alpha*cos(phi) - m*L*om^2*sin(phi);

    SigmaFx1 = Fsd;
    SigmaFx2 = m*L*om^2*cos(phi) + m*L*alpha*sin(phi) - Fsd;

    R1 = computeFriction(SigmaFx1, v1, N1, mu);
    R2 = computeFriction(SigmaFx2, v2, N2, mu);

    a1 = (-k*(x1 - x2 + d) - c*(v1 - v2) - R1)/M1;
    a2 = (m*L*om^2*cos(phi) + m*L*alpha*sin(phi) - R2 ...
         - k*(x2 - x1 - d) - c*(v2 - v1))/(M2+m);

    dX = [v1; v2; a1; a2; om; alpha];
end

function R = computeFriction(SigmaFx, v, N, mu)
    tol = 1e-8;
    if abs(v) <= tol
        if abs(SigmaFx) <= mu*max(N,0)
            R = SigmaFx;
        else
            R = mu*max(N,0)*signnz(SigmaFx);
        end
    else
        R = mu*max(N,0)*signnz(v);
    end
end

function s = signnz(x)
    if x>0, s=1; elseif x<0, s=-1; else, s=0; end
end
% Two-module vibration-driven robot with spring + nonlinear damper
% Damping coefficient depends on rotor angular velocity (non-Newtonian effect)

clear; clc;

%% Parameters (Table 1 + damping)
M1   = 0.12;     % kg
M2   = 0.12;     % kg
m    = 0.012;    % kg
L    = 0.015;    % m
k    = 130;      % N/m
omega= 50;       % rad/s (constant rotor speed here)
alpha= 0;        % rad/s^2
phi0 = pi/2;     % rad
d    = 0.15;     % m
mu   = 0.1;      % friction
g    = 9.81;     % m/s^2

% Nonlinear damping parameters
c0    = 1.0;     % base damping coefficient [N·s/m]
beta  = 0.05;    % dependency factor on angular velocity

%% Integration setup
tspan = [0 5]; 
X0 = [0; d; 0; 0; phi0; omega]; % [x1; x2; v1; v2; phi; omega]

opts = odeset('RelTol',1e-8,'AbsTol',1e-9,'MaxStep',1e-3);

[t, X] = ode45(@f, tspan, X0, opts);

x1 = X(:,1); x2 = X(:,2);
v1 = X(:,3); v2 = X(:,4);

% Average position (whole robot drift)
Xm = 0.5*(x1 + x2);

%% ---- Plots ----
% Positions
figure;
plot(t, x1,'b','LineWidth',1.5); hold on;
plot(t, x2,'r','LineWidth',1.5);
xlabel('Time [s]'); ylabel('Position [m]');
legend('x_1 (M1)','x_2 (M2)','Location','best');
title('Positions of M_1 and M_2'); grid on;

% Velocities
figure;
plot(t, v1,'b','LineWidth',1.5); hold on;
plot(t, v2,'r','LineWidth',1.5);
xlabel('Time [s]'); ylabel('Velocity [m/s]');
legend('v_1 (M1)','v_2 (M2)','Location','best');
title('Velocities of M_1 and M_2'); grid on;

% Average drift
figure;
plot(t, Xm,'k','LineWidth',1.5);
xlabel('Time [s]'); ylabel('Average Position X_m [m]');
title('Drifting motion of the whole robot (with nonlinear damping)');
grid on;

% Phase-space for M1
figure;
plot(x1, v1,'b','LineWidth',1.2);
xlabel('x_1 [m]'); ylabel('v_1 [m/s]');
title('Phase-space trajectory of M_1'); grid on;

% Phase-space for M2
figure;
plot(x2, v2,'r','LineWidth',1.2);
xlabel('x_2 [m]'); ylabel('v_2 [m/s]');
title('Phase-space trajectory of M_2'); grid on;

%% ---------- Dynamics function ----------
function dX = f(~, X)
    x1 = X(1); x2 = X(2); v1 = X(3); v2 = X(4); phi = X(5); om = X(6);

    % Parameters
    M1   = evalin('base','M1');   M2   = evalin('base','M2');
    m    = evalin('base','m');    L    = evalin('base','L');
    k    = evalin('base','k');    d    = evalin('base','d');
    mu   = evalin('base','mu');   g    = evalin('base','g');
    alpha= evalin('base','alpha');
    c0   = evalin('base','c0');   beta = evalin('base','beta');

    % Nonlinear damping coefficient
    c = c0*(1 + beta*abs(om));

    % Spring + damper force
    Fsd = k*(x2 - x1 - d) + c*(v2 - v1);

    % Normal forces
    N1 = M1*g;
    N2 = (M2+m)*g + m*L*alpha*cos(phi) - m*L*om^2*sin(phi);

    % Force balances excluding friction
    SigmaFx1 = Fsd;
    SigmaFx2 = m*L*om^2*cos(phi) + m*L*alpha*sin(phi) - Fsd;

    % Friction forces
    R1 = computeFriction(SigmaFx1, v1, N1, mu);
    R2 = computeFriction(SigmaFx2, v2, N2, mu);

    % Accelerations (with damper)
    a1 = (-k*(x1 - x2 + d) - c*(v1 - v2) - R1)/M1;
    a2 = (m*L*om^2*cos(phi) + m*L*alpha*sin(phi) - R2 ...
         - k*(x2 - x1 - d) - c*(v2 - v1))/(M2+m);

    % Rotor dynamics
    phidot   = om;
    omegadot = alpha;

    dX = [v1; v2; a1; a2; phidot; omegadot];
end

function R = computeFriction(SigmaFx, v, N, mu)
    tol = 1e-8;
    if abs(v) <= tol
        if abs(SigmaFx) <= mu*max(N,0)
            R = SigmaFx; % stick
        else
            R = mu*max(N,0)*signnz(SigmaFx);
        end
    else
        R = mu*max(N,0)*signnz(v);
    end
end

function s = signnz(x)
    if x>0, s=1; elseif x<0, s=-1; else, s=0; end
end

