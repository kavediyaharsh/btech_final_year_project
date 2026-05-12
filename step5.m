%% ========================================================================
%% Step5_ScalingStudy.m
%% Runs scaling tests over user counts U = [5, 10, 20, 50].
%% Outputs: scaling_results.mat, scaling_table.txt, Fig_Scale_*.png
%% ========================================================================

clc; clear; close all;
rng(77);

fprintf('=====================================================\n');
fprintf('   Step 5 : Multi-User Scaling Study\n');
fprintf('   U = 5 / 10 / 20 / 50\n');
fprintf('=====================================================\n\n');

if ~exist('trained_agent.mat', 'file')
    error('trained_agent.mat not found. Run Step2_TrainDQN.m first.');
end

load('trained_agent.mat', ...
     'W1', 'b1', 'W2', 'b2', 'W3', 'b3', ...
     'S_DIM', 'A_DIM', 'AT', 'delta_f', 'num_RBs', 'norm_params', ...
     'W_THR', 'W_FAIR', 'W_LAT', 'W_BER', 'W_PLR');

assert(S_DIM == 5, 'This pipeline expects exactly 5 state features.');

USER_CASES = [5, 10, 20, 50];
N_SLOTS    = 500;
ALPHA_PF   = 0.03;
nc         = numel(USER_CASES);

%% ----------------------------------------------------------------
%%  INDEPENDENT BASELINE BUDGETS  (same convention as Step 3)
%% ----------------------------------------------------------------
RR_BASE_ACTION = 2;   % MEDIUM: (0.60, 0.55)
PF_BASE_ACTION = 2;

bwf_rr_base = AT(RR_BASE_ACTION, 1);
pwf_rr_base = AT(RR_BASE_ACTION, 2);
bwf_pf_base = AT(PF_BASE_ACTION, 1);
pwf_pf_base = AT(PF_BASE_ACTION, 2);

fprintf('  RR  fixed budget : bw_frac=%.2f  pwr_frac=%.2f  (Action %d)\n', ...
        bwf_rr_base, pwf_rr_base, RR_BASE_ACTION);
fprintf('  PF  fixed budget : bw_frac=%.2f  pwr_frac=%.2f  (Action %d)\n\n', ...
        bwf_pf_base, pwf_pf_base, PF_BASE_ACTION);

%% ----------------------------------------------------------------
%%  STORAGE — scalar averages per user count
%% ----------------------------------------------------------------
thr_dqn = zeros(nc,1);  thr_rr = zeros(nc,1);  thr_pf = zeros(nc,1);
jfi_dqn = zeros(nc,1);  jfi_rr = zeros(nc,1);  jfi_pf = zeros(nc,1);
lat_dqn = zeros(nc,1);  lat_rr = zeros(nc,1);  lat_pf = zeros(nc,1);
se_dqn  = zeros(nc,1);  se_rr  = zeros(nc,1);  se_pf  = zeros(nc,1);
ber_dqn = zeros(nc,1);  ber_rr = zeros(nc,1);  ber_pf = zeros(nc,1);
plr_dqn = zeros(nc,1);  plr_rr = zeros(nc,1);  plr_pf = zeros(nc,1);

for k = 1:nc
    Uc = USER_CASES(k);
    fprintf('  Running U=%d ...\n', Uc);

    %% Generate synthetic traces for this user count.
    %sim5G_network uses a deterministic per-U seed.
    [raw_data, snr_mat] = sim5G_network(N_SLOTS, Uc);

    %% Apply training normalization statistics directly.
    [feat_n, ~] = extract6(raw_data, snr_mat, norm_params);

    %% Pre-allocate per-slot arrays
    T_thr_dqn = zeros(N_SLOTS,1);  T_thr_rr = zeros(N_SLOTS,1);  T_thr_pf = zeros(N_SLOTS,1);
    T_jfi_dqn = zeros(N_SLOTS,1);  T_jfi_rr = zeros(N_SLOTS,1);  T_jfi_pf = zeros(N_SLOTS,1);
    T_lat_dqn = zeros(N_SLOTS,1);  T_lat_rr = zeros(N_SLOTS,1);  T_lat_pf = zeros(N_SLOTS,1);
    T_se_dqn  = zeros(N_SLOTS,1);  T_se_rr  = zeros(N_SLOTS,1);  T_se_pf  = zeros(N_SLOTS,1);
    T_ber_dqn = zeros(N_SLOTS,1);  T_ber_rr = zeros(N_SLOTS,1);  T_ber_pf = zeros(N_SLOTS,1);
    T_plr_dqn = zeros(N_SLOTS,1);  T_plr_rr = zeros(N_SLOTS,1);  T_plr_pf = zeros(N_SLOTS,1);

    % Fixed baseline RB counts (constant within this U scenario)
    num_RBs_eff_rr = max(Uc, floor(num_RBs * bwf_rr_base));
    bweff_frac_rr  = num_RBs_eff_rr / num_RBs;

    num_RBs_eff_pf = max(Uc, floor(num_RBs * bwf_pf_base));
    bweff_frac_pf  = num_RBs_eff_pf / num_RBs;

    R_bar_pf = 1e-3 * ones(Uc, 1);   % PF EMA tracker

    for t = 1:N_SLOTS
        bw_MHz    = raw_data(t, 1);
        pwr_W     = raw_data(t, 2);
        ud        = raw_data(t, 3);
        base_lat  = raw_data(t, 4);

        snr_db  = snr_mat(t, :)';
        snr_lin = 10 .^ (snr_db / 10);

        state = feat_n(t, :)';

        pwr_ref_per_user = pwr_W / Uc;

        %% ====== DDQN — greedy ======
        q_vals     = fwd(state, W1, b1, W2, b2, W3, b3);
        [~, a_dqn] = max(q_vals);
        bwf_dqn    = AT(a_dqn, 1);
        pwf_dqn    = AT(a_dqn, 2);

        num_RBs_eff_dqn = max(Uc, floor(num_RBs * bwf_dqn));
        bweff_frac_dqn  = num_RBs_eff_dqn / num_RBs;
        pwr_total_dqn   = pwr_W * pwf_dqn;

        %% ====== RR — equal RB + equal power (fixed baseline) ======
        pwr_total_rr = pwr_W * pwf_rr_base;

        rb_base = floor(num_RBs_eff_rr / Uc);
        rb_rem  = mod(num_RBs_eff_rr, Uc);
        rb_u_rr = rb_base * ones(Uc, 1);
        if rb_rem > 0
            rb_u_rr(1:rb_rem) = rb_u_rr(1:rb_rem) + 1;
        end
        snr_eff_rr = snr_lin * pwf_rr_base;

        thr_u_rr  = rb_u_rr .* delta_f .* log2(1 + snr_eff_rr) / 1e6;
        thr_rr_t  = sum(thr_u_rr);
        T_thr_rr(t) = thr_rr_t;
        T_jfi_rr(t) = jain(thr_u_rr);
        rr_burst_pen = 1 + 0.35*max(0, ud/Uc - 0.70);
        T_lat_rr(t) = base_lat * max(0.01, 1.5 - bweff_frac_rr) * rr_burst_pen;
        T_se_rr(t)  = thr_rr_t / (bw_MHz * bweff_frac_rr + 1e-9);
        T_ber_rr(t) = calc_ber_metric(snr_eff_rr, rb_u_rr);
        T_plr_rr(t) = erlang_b_queue(ud, num_RBs, bweff_frac_rr);

        %% ====== PF — PF-weighted RB + PF-weighted power (fixed baseline) ======
        pwr_total_pf = pwr_W * pwf_pf_base;

        snr_db_q = 3*round(snr_db/3);
        snr_lin_q = 10.^(snr_db_q/10);
        r_inst_pf = log2(1 + snr_lin_q);
        pf_metric = r_inst_pf ./ (R_bar_pf + 1e-9);
        pf_w      = pf_metric / (sum(pf_metric) + 1e-9);

        rb_u_pf  = floor(num_RBs_eff_pf * pf_w);
        deficit  = num_RBs_eff_pf - sum(rb_u_pf);
        if deficit > 0
            [~, si] = sort(pf_w, 'descend');
            for ii = 1:deficit
                rb_u_pf(si(ii)) = rb_u_pf(si(ii)) + 1;
            end
        end
        if sum(rb_u_pf)==0
            [~, imax] = max(pf_metric); rb_u_pf(imax)=1;
        end

        active_pf = (rb_u_pf > 0);
        n_active_pf = max(1, sum(active_pf));
        pwr_u_pf   = zeros(Uc,1);
        pwr_u_pf(active_pf) = pwr_total_pf / n_active_pf;
        snr_eff_pf = snr_lin .* (pwr_u_pf ./ (pwr_ref_per_user + 1e-12));

        thr_u_pf  = rb_u_pf .* delta_f .* log2(1 + snr_eff_pf) / 1e6;
        thr_pf_t  = sum(thr_u_pf);
        T_thr_pf(t) = thr_pf_t;
        T_jfi_pf(t) = jain(thr_u_pf);
        unsched_frac_pf = mean(rb_u_pf==0);
        pf_burst_pen = 1 + 0.55*max(0, ud/Uc - 0.65) + 0.35*unsched_frac_pf;
        T_lat_pf(t) = base_lat * max(0.01, 1.5 - bweff_frac_pf) * pf_burst_pen;
        T_se_pf(t)  = thr_pf_t / (bw_MHz * bweff_frac_pf + 1e-9);
        T_ber_pf(t) = calc_ber_metric(snr_eff_pf, rb_u_pf);
        T_plr_pf(t) = erlang_b_queue(ud, num_RBs, bweff_frac_pf);

        % Update PF EMA
        R_bar_pf = (1 - ALPHA_PF) * R_bar_pf + ALPHA_PF * (thr_u_pf + 1e-9);

        %% ====== DDQN — max-min fair RB + equal power ======
        rb_min   = floor(num_RBs_eff_dqn / Uc);
        rb_extra = num_RBs_eff_dqn - rb_min * Uc;
        rb_u_dqn = rb_min * ones(Uc, 1);

        if rb_extra > 0
            inv_w       = 1 ./ max(snr_lin, 1e-9);
            snr_w       = inv_w / (sum(inv_w) + 1e-9);
            extra_alloc = floor(rb_extra * snr_w);
            rb_u_dqn    = rb_u_dqn + extra_alloc;
            deficit     = rb_extra - sum(extra_alloc);
            if deficit > 0
                [~, si] = sort(snr_lin, 'ascend');
                for ii = 1:min(deficit, Uc)
                    rb_u_dqn(si(ii)) = rb_u_dqn(si(ii)) + 1;
                end
            end
        end
        rb_u_dqn = max(1, rb_u_dqn);

        snr_eff_dqn = snr_lin * pwf_dqn;
        thr_u_dqn   = rb_u_dqn .* delta_f .* log2(1 + snr_eff_dqn) / 1e6;
        thr_dqn_t   = sum(thr_u_dqn);
        T_thr_dqn(t) = thr_dqn_t;
        T_jfi_dqn(t) = jain(thr_u_dqn);
        T_lat_dqn(t) = base_lat * max(0.01, 1.5 - bweff_frac_dqn);
        T_se_dqn(t)  = thr_dqn_t / (bw_MHz * bweff_frac_dqn + 1e-9);
        T_ber_dqn(t) = calc_ber_metric(snr_eff_dqn, rb_u_dqn);
        T_plr_dqn(t) = erlang_b_queue(ud, num_RBs, bweff_frac_dqn);

    end % for t

    %% Average across test slots
    thr_dqn(k) = mean(T_thr_dqn);  thr_rr(k) = mean(T_thr_rr);  thr_pf(k) = mean(T_thr_pf);
    jfi_dqn(k) = mean(T_jfi_dqn);  jfi_rr(k) = mean(T_jfi_rr);  jfi_pf(k) = mean(T_jfi_pf);
    lat_dqn(k) = mean(T_lat_dqn);  lat_rr(k) = mean(T_lat_rr);  lat_pf(k) = mean(T_lat_pf);
    se_dqn(k)  = mean(T_se_dqn);   se_rr(k)  = mean(T_se_rr);   se_pf(k)  = mean(T_se_pf);
    ber_dqn(k) = mean(T_ber_dqn);  ber_rr(k) = mean(T_ber_rr);  ber_pf(k) = mean(T_ber_pf);
    plr_dqn(k) = mean(T_plr_dqn);  plr_rr(k) = mean(T_plr_rr);  plr_pf(k) = mean(T_plr_pf);

    fprintf('    Avg Thr (Mbps): DQN=%.1f  RR=%.1f  PF=%.1f | Avg JFI: DQN=%.3f  RR=%.3f  PF=%.3f\n', ...
            thr_dqn(k), thr_rr(k), thr_pf(k), jfi_dqn(k), jfi_rr(k), jfi_pf(k));
end

fprintf('\n  Scaling evaluation complete.\n\n');

%% ----------------------------------------------------------------
%%  SAVE SCALING RESULTS
%% ----------------------------------------------------------------
SC = struct();
SC.userCases = USER_CASES;
SC.thr_dqn = thr_dqn;  SC.thr_rr = thr_rr;  SC.thr_pf = thr_pf;
SC.jfi_dqn = jfi_dqn;  SC.jfi_rr = jfi_rr;  SC.jfi_pf = jfi_pf;
SC.lat_dqn = lat_dqn;  SC.lat_rr = lat_rr;  SC.lat_pf = lat_pf;
SC.se_dqn  = se_dqn;   SC.se_rr  = se_rr;   SC.se_pf  = se_pf;
SC.ber_dqn = ber_dqn;  SC.ber_rr = ber_rr;  SC.ber_pf = ber_pf;
SC.plr_dqn = plr_dqn;  SC.plr_rr = plr_rr;  SC.plr_pf = plr_pf;

save('scaling_results.mat', 'SC');

%% ----------------------------------------------------------------
%%  SCALING TABLE (text)
%% ----------------------------------------------------------------
fid = fopen('scaling_table.txt', 'w');
fprintf(fid, 'SCALING STUDY RESULTS  (N=%d slots per U)\r\n\r\n', N_SLOTS);
fprintf(fid, '%-6s %-10s %-10s %-10s %-10s %-10s %-10s\r\n', ...
        'U', 'Thr_DQN', 'Thr_RR', 'Thr_PF', 'JFI_DQN', 'JFI_RR', 'JFI_PF');
fprintf(fid, '%s\r\n', repmat('-', 1, 70));
for i = 1:nc
    fprintf(fid, '%-6d %-10.2f %-10.2f %-10.2f %-10.4f %-10.4f %-10.4f\r\n', ...
            USER_CASES(i), thr_dqn(i), thr_rr(i), thr_pf(i), ...
            jfi_dqn(i), jfi_rr(i), jfi_pf(i));
end
fclose(fid);

%% ----------------------------------------------------------------
%%  SCALING PLOTS
%% ----------------------------------------------------------------
C_DQN = [0.13 0.47 0.71];
C_RR  = [0.90 0.33 0.10];
C_PF  = [0.18 0.63 0.18];
MK    = {'-o', '-s', '-^'};
SCHED = {'DDQN', 'Round-Robin', 'Prop. Fair'};

scale_plots = {
    thr_dqn, thr_rr, thr_pf, 'Throughput Scaling vs User Count', ...
        'Avg Throughput (Mbps)',     'Fig_Scale_Thr.png',  false;
    lat_dqn, lat_rr, lat_pf, 'Latency Scaling vs User Count', ...
        'Avg Latency (ms)',          'Fig_Scale_Lat.png',  true;
    jfi_dqn, jfi_rr, jfi_pf, 'Fairness Scaling vs User Count', ...
        "Jain's Fairness Index",     'Fig_Scale_Fair.png', false;
    ber_dqn, ber_rr, ber_pf, 'BER Scaling vs User Count', ...
        'BER (avg)',                 'Fig_Scale_BER.png',  true;
    plr_dqn, plr_rr, plr_pf, 'PLR Scaling vs User Count', ...
        'PLR',                       'Fig_Scale_PLR.png',  true};

for i = 1:size(scale_plots, 1)
    y1  = scale_plots{i, 1};
    y2  = scale_plots{i, 2};
    y3  = scale_plots{i, 3};
    ttl = scale_plots{i, 4};
    ylab = scale_plots{i, 5};
    out  = scale_plots{i, 6};
    lb   = scale_plots{i, 7};

    fig = figure('Position', [100 100 700 480], 'Visible', 'off');
    ax  = axes(fig);

    plot(ax, USER_CASES, y1, MK{1}, 'Color', C_DQN, 'LineWidth', 2.5, ...
         'MarkerSize', 8, 'MarkerFaceColor', C_DQN);  hold(ax, 'on');
    plot(ax, USER_CASES, y2, MK{2}, 'Color', C_RR,  'LineWidth', 2.5, ...
         'MarkerSize', 8, 'MarkerFaceColor', C_RR);
    plot(ax, USER_CASES, y3, MK{3}, 'Color', C_PF,  'LineWidth', 2.5, ...
         'MarkerSize', 8, 'MarkerFaceColor', C_PF);

    xlabel(ax, 'Number of Users (U)');
    ylabel(ax, ylab);
    title(ax, ttl, 'FontSize', 12, 'FontWeight', 'bold');
    legend(ax, SCHED, 'Location', 'NorthEast', 'FontSize', 11);
    set(ax, 'XTick', USER_CASES);
    grid(ax, 'on');  grid(ax, 'minor');

    if lb
        % Annotate the best (lowest) curve at U=50
        vals = [y1(end), y2(end), y3(end)];
        [~, bidx] = min(vals);
        clrs = {C_DQN, C_RR, C_PF};
        text(ax, USER_CASES(end), vals(bidx), '  \leftarrow BEST', ...
             'Color', clrs{bidx}, 'FontWeight', 'bold', 'FontSize', 9);
    else
        vals = [y1(end), y2(end), y3(end)];
        [~, bidx] = max(vals);
        clrs = {C_DQN, C_RR, C_PF};
        text(ax, USER_CASES(end), vals(bidx), '  \leftarrow BEST', ...
             'Color', clrs{bidx}, 'FontWeight', 'bold', 'FontSize', 9);
    end

    exportgraphics(fig, out, 'Resolution', 300);
    close(fig);
    fprintf('  Saved : %s\n', out);
end

fprintf('\n  Saved : scaling_results.mat\n');
fprintf('  Saved : scaling_table.txt\n\n');

%% ========================================================================
%%  LOCAL FUNCTIONS  (must match Step 1 / Step 3 exactly)
%% ========================================================================

function q = fwd(s, W1, b1, W2, b2, W3, b3)
    h1 = max(0, W1 * s + b1);
    h2 = max(0, W2 * h1 + b2);
    q  = W3 * h2 + b3;
end

function j = jain(x)
    x = x(:);
    j = (sum(x)^2) / (numel(x) * sum(x .^ 2) + 1e-12);
    j = min(1, max(0, j));
end

function p = erlang_b_queue(ud, num_RBs, bwf)
    cap = max(1, num_RBs * bwf);
    rho = min(ud / (cap * 10 + 1e-9), 5.0);
    p   = min(0.95, (rho^2) / (1 + rho + rho^2));
end
function ber = calc_ber_metric(snr_eff, rb_u)
    se_u = log2(1 + max(snr_eff,1e-9));
    ebn0 = max(snr_eff ./ max(se_u,1e-6), 1e-9);
    ber_bit = 0.5*erfc(sqrt(ebn0));
    L_bits = 1024;
    per_u = 1 - (1 - ber_bit).^L_bits;
    ber_eq_u = per_u / L_bits;
    w = rb_u .* max(se_u,1e-9);
    ber = sum(w.*ber_eq_u)/(sum(w)+1e-9);
end

% --------------------------------------------------------------------------

function [raw, snr_mat] = sim5G_network(N, U)
%SIM5G_NETWORK  Identical AR(1) generator to Step 1.
%  Uses a per-U deterministic seed for cross-scenario reproducibility.

    rng(42 + 13 * U);   % deterministic per user-count

    alpha      = 0.25;
    alpha_chan  = 0.35;
    noise_dBm  = -100;

    bw      = zeros(N, 1);
    pwr     = zeros(N, 1);
    ud      = zeros(N, 1);
    lat     = zeros(N, 1);
    itf     = zeros(N, 1);
    snr_mat = zeros(N, U);

    g_dB = -90 + 6 * randn(1, U);

    bw(1)  = 40  + 60  * rand();
    pwr(1) = 1   + 15  * rand();
    ud(1)  = 100 + 400 * rand();
    lat(1) = 2   + 48  * rand();
    itf(1) = -110 + 30 * rand();
    snr_mat(1, :) = compute_snr_row(pwr(1), itf(1), g_dB, U, noise_dBm);

    for t = 2:N
        bw(t)  = alpha * bw(t-1)  + (1-alpha) * (40  + 60  * rand());
        pwr(t) = alpha * pwr(t-1) + (1-alpha) * (1   + 15  * rand());
        ud(t)  = alpha * ud(t-1)  + (1-alpha) * (100 + 400 * rand());
        lat(t) = alpha * lat(t-1) + (1-alpha) * (2   + 48  * rand());
        itf(t) = alpha * itf(t-1) + (1-alpha) * (-110 + 30 * rand());
        g_dB = alpha_chan * g_dB + (1-alpha_chan) * (-90 + 6 * randn(1, U));
        snr_mat(t, :) = compute_snr_row(pwr(t), itf(t), g_dB, U, noise_dBm);
    end

    raw = [bw, pwr, ud, lat, itf];
end

function snr_dB_row = compute_snr_row(pwr_W, itf_dBm, g_dB_row, U, noise_dBm)
    p_user_W   = pwr_W / U;
    p_user_dBm = 10 * log10(max(p_user_W, 1e-12) * 1000);
    p_rx_dBm   = p_user_dBm + g_dB_row;
    p_rx_mW    = 10 .^ (p_rx_dBm  / 10);
    noise_mW   = 10 .^ (noise_dBm / 10);
    itf_mW     = 10 .^ (itf_dBm   / 10);
    sinr_lin   = p_rx_mW ./ (noise_mW + itf_mW + 1e-12);
    snr_dB_row = 10 * log10(sinr_lin + 1e-12);
    snr_dB_row = min(max(snr_dB_row, 1), 35);
end

function [feat, np] = extract6(raw, snr_mat, np)
%EXTRACT6  Identical feature extractor to Step 1.
%  Pass np = norm_params (from training) to normalise with training stats.

    bw  = raw(:, 1);
    ud  = raw(:, 3);   lt  = raw(:, 4);
    it  = raw(:, 5);

    snr_lin     = 10 .^ (snr_mat / 10);
    snr_avg_lin = mean(snr_lin, 2);
    se     = log2(1 + snr_avg_lin);
    nl     = ud ./ (bw + 1e-8);
    df     = lt .* abs(it);
    snrstd = std(snr_mat, 0, 2);
    snrmin = min(snr_mat, [], 2);

    R = [se, nl, df, snrstd, snrmin];

    if isempty(np)
        np.mu  = mean(R, 1);
        np.sig = std(R, 0, 1) + 1e-8;
    else
        % Robustness for legacy checkpoints:
        % - ensure row shape [1 x d]
        % - if old 6-D stats exist ([SE, EE, NL, DF, SNRstd, SNRmin]),
        %   drop EE to match current 5-D state ([SE, NL, DF, SNRstd, SNRmin]).
        np.mu  = np.mu(:)';
        np.sig = np.sig(:)';
        if numel(np.mu)==6 && size(R,2)==5
            np.mu  = np.mu([1 3 4 5 6]);
            np.sig = np.sig([1 3 4 5 6]);
        end
        if numel(np.mu)~=size(R,2) || numel(np.sig)~=size(R,2)
            error('norm_params dimension mismatch: expected %d features, got mu=%d sig=%d', ...
                  size(R,2), numel(np.mu), numel(np.sig));
        end
    end
    feat = (R - np.mu) ./ (np.sig + 1e-12);
end