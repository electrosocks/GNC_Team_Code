function results = closeApproach(options)
% Close Approach/Rendezvous: Solve Clohessy-Wiltshire guidance with a line-of-sight cone constraint.
%   results = closeApproach() runs with default orbital and LoS parameters.
%   results = closeApproach('r0', [...], 'theta_max_deg', 20, 'MakePlots', false)
%   overrides specific parameters.

    arguments
        options.r0 (3,1) double = [300; 400; 500]
        options.rf (3,1) double = [50; 20; 30]
        options.n (1,1) double {mustBePositive} = 0.0011
        options.t (1,:) double {mustBeNonempty} = linspace(0, 600, 100)
        options.theta_max_deg (1,1) double {mustBePositive} = 25
        options.u_hat (3,1) double = [NaN; NaN; NaN]
        options.MaxFunctionEvaluations (1,1) double {mustBePositive} = 5000
        options.Display (1,1) string {mustBeMember(options.Display, ["off","iter","final","notify"])} = "iter"
        options.MakePlots (1,1) logical = true
    end

    r0 = options.r0(:);
    rf = options.rf(:);
    n = options.n;
    t = options.t(:).';
    theta_max_deg = options.theta_max_deg;

    % Default boresight points along rf
    if any(isnan(options.u_hat))
        if norm(rf) == 0
            error('rf cannot be [0;0;0] when u_hat is not explicitly provided.');
        end
        u_hat = rf / norm(rf);
    else
        if norm(options.u_hat) == 0
            error('u_hat cannot be the zero vector.');
        end
        u_hat = options.u_hat(:) / norm(options.u_hat);
    end

    cos_theta_max = cosd(theta_max_deg);

    % Unconstrained intercept trajectory (for comparison)
    v_nom_dummy = zeros(3, 1);
    [~, ~, v0_unconstrained_row] = cw_guidance(r0, rf, v_nom_dummy, n, t);
    v0_unconstrained = v0_unconstrained_row(:);
    [r_unc, v_unc, ~] = cw_guidance(r0, rf, v0_unconstrained, n, t);

    % Optimize v0 subject to terminal position rf and LoS cone constraint
    obj_fun = @(v) norm(v);
    nonlcon = @(v) los_and_terminal_constraints(v, r0, rf, n, t, u_hat, cos_theta_max);

    opts = optimoptions('fmincon', ...
        'Algorithm', 'sqp', ...
        'Display', char(options.Display), ...
        'MaxFunctionEvaluations', options.MaxFunctionEvaluations);

    [v0_los, fval, exitflag, output] = fmincon( ...
        obj_fun, v0_unconstrained, [], [], [], [], [], [], nonlcon, opts);
    v0_los = v0_los(:);

    % Propagate constrained trajectory
    [r_los, v_los, ~] = cw_guidance(r0, rf, v0_los, n, t);

    % Compute LoS angle over time (deg)
    los_angles_deg = zeros(size(t));
    for k = 1:numel(t)
        rk = r_los(:, k);
        cos_phi = dot(u_hat, rk) / max(norm(rk), eps);
        cos_phi = max(min(cos_phi, 1), -1);
        los_angles_deg(k) = acosd(cos_phi);
    end

    fig_handles = gobjects(0);
    if options.MakePlots
        fig1 = plot_3d_trajectory(r_unc, r_los, r0, rf, u_hat, theta_max_deg);
        fig2 = plot_los_angle(t, los_angles_deg, theta_max_deg);
        fig_handles = [fig1, fig2];
    end

    % Pack outputs
    results = struct( ...
        't', t, ...
        'u_hat', u_hat, ...
        'theta_max_deg', theta_max_deg, ...
        'v0_unconstrained', v0_unconstrained, ...
        'v0_los', v0_los, ...
        'r_unc', r_unc, ...
        'v_unc', v_unc, ...
        'r_los', r_los, ...
        'v_los', v_los, ...
        'los_angles_deg', los_angles_deg, ...
        'fval', fval, ...
        'exitflag', exitflag, ...
        'output', output, ...
        'figures', fig_handles ...
    );
end

function fig = plot_3d_trajectory(r_unc, r_los, r0, rf, u_hat, theta_max_deg)
    fig = figure('Name', 'CW Trajectory with LoS Constraint');
    hold on;

    h_unc = plot3(r_unc(1,:), r_unc(2,:), r_unc(3,:), 'b--', 'LineWidth', 1.4);
    h_los = plot3(r_los(1,:), r_los(2,:), r_los(3,:), 'r-',  'LineWidth', 2.0);
    h_r0  = plot3(r0(1), r0(2), r0(3), 'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g');
    h_rf  = plot3(rf(1), rf(2), rf(3), 'ks', 'MarkerSize', 8, 'MarkerFaceColor', 'y');

    % Draw cone boundary rays from origin
    cone_len = max(vecnorm(r_los)) * 1.1;
    w_perp = cross(u_hat, [1; 0; 0]);
    if norm(w_perp) < 1e-6
        w_perp = cross(u_hat, [0; 1; 0]);
    end
    w_perp = w_perp / norm(w_perp);
    v_perp = cross(u_hat, w_perp);

    angles_rad = linspace(0, 2*pi, 36);
    h_cone = gobjects(0);
    for idx = 1:numel(angles_rad)
        a = angles_rad(idx);
        ray_dir = cosd(theta_max_deg)*u_hat + sind(theta_max_deg)*(cos(a)*w_perp + sin(a)*v_perp);
        ray_pts = [zeros(3,1), cone_len * ray_dir];
        h_ray = plot3(ray_pts(1,:), ray_pts(2,:), ray_pts(3,:), 'w:', 'LineWidth', 0.7);
        if idx == 1
            h_cone = h_ray;
        end
    end

    grid on; axis equal;
    xlabel('Radial x (m)'); ylabel('In-Track y (m)'); zlabel('Cross-Track z (m)');
    title(sprintf('CW Trajectory with %g° LoS Cone Constraint', theta_max_deg));
    legend([h_unc, h_los, h_r0, h_rf, h_cone], ...
        {'Unconstrained Intercept', 'LoS-Constrained Path', 'r_0', 'r_f', 'LoS Cone'}, ...
        'Location', 'best');
    hold off;
end

function fig = plot_los_angle(t, los_angles_deg, theta_max_deg)
    fig = figure('Name', 'LoS Angle History');
    plot(t, los_angles_deg, 'r-', 'LineWidth', 1.8); hold on;
    yline(theta_max_deg, 'k--', 'LineWidth', 1.5, 'Label', 'Max LoS Angle');
    grid on;
    xlabel('Time (s)');
    ylabel('LoS Angle (deg)');
    title('Angle Between Relative Position and Boresight Vector');
    hold off;
end

function [c, ceq] = los_and_terminal_constraints(v, r0, rf, n, t, u_hat, cos_theta_max)
    [r_t, ~, ~] = cw_guidance(r0, rf, v, n, t);
    N = numel(t);
    c = zeros(N, 1);
    for k = 1:N
        rk = r_t(:, k);
        % Enforce u_hat' * rk >= ||rk|| * cos(theta_max)
        c(k) = norm(rk) * cos_theta_max - dot(u_hat, rk);
    end
    % Terminal position constraint r(tf) == rf
    ceq = r_t(:, end) - rf(:);
end

function [A_t, B_t, C_t, D_t] = cw_matricies(n, t)
    c = cos(n*t);
    s = sin(n*t);
    nt = n*t;

    A_t = [4-3*c,      0,              0;
           6*(s-nt),   1,              0;
           0,          0,              c];
    B_t = [s/n,        2/n*(1-c),      0;
          -2/n*(1-c), (4*s-3*nt)/n,    0;
           0,          0,              s/n];
    C_t = [3*n*s,      0,              0;
          -6*n*(1-c),  0,              0;
           0,          0,             -n*s];
    D_t = [c,          2*s,            0;
          -2*s,        4*c-3,          0;
           0,          0,              c];
end

function [r_t, v_t, v_0_intercept] = cw_guidance(r0, rf, v0, n, t)
    r0 = r0(:);
    rf = rf(:);
    v0 = v0(:);

    N = numel(t);
    r_t = zeros(3, N);
    v_t = zeros(3, N);

    for k = 1:N
        tk = t(k);
        [A_tk, B_tk, C_tk, D_tk] = cw_matricies(n, tk);
        r_t(:, k) = A_tk*r0 + B_tk*v0;
        v_t(:, k) = C_tk*r0 + D_tk*v0;
    end

    tf = t(end);
    if tf == 0
        error('Final time must be nonzero.')
    end
    [A_f, B_f, ~, ~] = cw_matricies(n, tf);
    if rcond(B_f) < 1e-12
        error('B(tf) is singular at this transfer time.')
    end

    v_0_intercept = (B_f \ (rf - A_f*r0)).';
end