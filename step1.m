%% ========================================================================
%% Step1_GenerateData.m
%% Generates synthetic train/test network traces and normalized state vectors.
%% Output file: network_data.mat
%% ========================================================================

clc; clear; close all;
rng(42);

fprintf('=====================================================\n');
fprintf('   Step 1 : Generating Network Dataset\n');
fprintf('   SINR model: path loss + interference + noise\n');
fprintf('   State space: 5 features\n');
fprintf('=====================================================\n\n');

N_train = 2000;
N_test  = 500;
U       = 10;
num_RBs = 50;

fprintf('Generating training set  (%d slots, U=%d)...\n', N_train, U);
[train_raw, train_snr] = sim5G_network(N_train, U);

fprintf('Generating test set      (%d slots, U=%d)...\n', N_test, U);
[test_raw,  test_snr]  = sim5G_network(N_test,  U);

fprintf('\nExtracting + normalising 5 state features...\n');
[train_feat, norm_params] = extract6(train_raw, train_snr, []);
[test_feat,  ~]           = extract6(test_raw,  test_snr,  norm_params);

save('network_data.mat', ...
     'train_raw', 'train_snr', 'train_feat', ...
     'test_raw',  'test_snr',  'test_feat', ...
     'norm_params', 'N_train', 'N_test', 'U', 'num_RBs');

fprintf('\n  Saved : network_data.mat\n');
fprintf('  Training samples : %d\n', N_train);
fprintf('  Test samples     : %d\n', N_test);
fprintf('  Users (UEs)      : %d\n', U);
fprintf('  Resource blocks  : %d\n', num_RBs);
fprintf('\n  norm_params.mu:\n');
fprintf('  SE=%.3f  NL=%.3f  DF=%.3f  SNRstd=%.3f  SNRmin=%.3f\n', ...
        norm_params.mu);
fprintf('\n  Training feature means after z-scoring (expect ~0):\n');
fprintf('  [%.4f  %.4f  %.4f  %.4f  %.4f]\n\n', mean(train_feat,1));

assert(all(abs(mean(train_feat,1)) < 1e-6), ...
    'ERROR: training feature means not ~0. Check extract6().');
fprintf('  Sanity check passed.\n\n');
fprintf('  Next: run Step2_TrainDQN.m\n\n');

%% ================================================================
function [raw, snr_mat] = sim5G_network(N, U)
%SIM5G_NETWORK  Generate AR(1) traffic/channel traces.
%raw: [BW(MHz), Power(W), UserDensity, Latency(ms), Interference(dBm)]
%snr_mat: per-user SINR (dB), clipped to [1, 35].

    alpha      = 0.25;    % Macro KPI temporal correlation
    alpha_chan  = 0.35;   % Per-user channel temporal correlation (faster)
    noise_dBm  = -100;   % Thermal noise floor (dBm)

    bw      = zeros(N, 1);
    pwr     = zeros(N, 1);
    ud      = zeros(N, 1);
    lat     = zeros(N, 1);
    itf     = zeros(N, 1);
    snr_mat = zeros(N, U);

    g_dB = -90 + 6 * randn(1, U);   % Initial channel gains (dB)

    bw(1)  = 40  + 60  * rand();
    pwr(1) = 1   + 15  * rand();
    ud(1)  = 100 + 400 * rand();
    lat(1) = 2   + 48  * rand();
    itf(1) = -110 + 30 * rand();
    snr_mat(1,:) = compute_sinr(pwr(1), itf(1), g_dB, U, noise_dBm);

    for t = 2:N
        bw(t)  = alpha*bw(t-1)  + (1-alpha)*(40  + 60  *rand());
        pwr(t) = alpha*pwr(t-1) + (1-alpha)*(1   + 15  *rand());
        ud(t)  = alpha*ud(t-1)  + (1-alpha)*(100 + 400 *rand());
        lat(t) = alpha*lat(t-1) + (1-alpha)*(2   + 48  *rand());
        itf(t) = alpha*itf(t-1) + (1-alpha)*(-110 + 30 *rand());
        g_dB   = alpha_chan*g_dB + (1-alpha_chan)*(-90 + 6*randn(1,U));
        snr_mat(t,:) = compute_sinr(pwr(t), itf(t), g_dB, U, noise_dBm);
    end

    raw = [bw, pwr, ud, lat, itf];
end

function sinr_dB = compute_sinr(pwr_W, itf_dBm, g_dB, U, noise_dBm)
%COMPUTE_SINR  Per-user SINR (dB) for one time slot.
%  Equal power split across U users as the reference baseline.
    p_user_W   = pwr_W / U;
    p_user_dBm = 10*log10(max(p_user_W, 1e-12)*1000);
    p_rx_dBm   = p_user_dBm + g_dB;

    p_rx_mW  = 10.^(p_rx_dBm  / 10);
    noise_mW = 10.^(noise_dBm  / 10);
    itf_mW   = 10.^(itf_dBm   / 10);

    sinr_lin = p_rx_mW ./ (noise_mW + itf_mW + 1e-12);
    sinr_dB  = 10*log10(sinr_lin + 1e-12);
    sinr_dB  = min(max(sinr_dB, 1), 35);   % Clamp for training stability
end

function [feat, np] = extract6(raw, snr_mat, np)
%EXTRACT6  Build 5-D state features and apply z-score normalization.
%Features: [SE, NetLoad, DelayFactor, SNR_std, SNR_min].

    bw  = raw(:,1);  pw  = raw(:,2);
    ud  = raw(:,3);  lt  = raw(:,4);  it = raw(:,5);

    snr_lin     = 10.^(snr_mat/10);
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
    end
    feat = (R - np.mu) ./ np.sig;
end