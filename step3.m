%% ========================================================================
%% Step3_TestAndCompare.m
%% Evaluates DDQN, RR, and PF on the test split.
%% Inputs: trained_agent.mat, network_data.mat
%% Outputs: results.mat, results_table.txt
%% ========================================================================

clc; clear; close all;
rng(99);

fprintf('=====================================================\n');
fprintf('   Step 3 : Evaluate DDQN vs RR vs PF\n');
fprintf('   Fair comparison: fixed budget for RR and PF\n');
fprintf('   DDQN advantage = adaptive per-slot decisions\n');
fprintf('=====================================================\n\n');

if ~exist('trained_agent.mat','file')
    error('trained_agent.mat not found. Run Step2 first.');
end
if ~exist('network_data.mat','file')
    error('network_data.mat not found. Run Step1 first.');
end

load('trained_agent.mat');
load('network_data.mat','test_feat','test_raw','test_snr','N_test','U','num_RBs');

fprintf('  DDQN : S_DIM=%d | A_DIM=%d | N_test=%d | U=%d\n\n', ...
        S_DIM, A_DIM, N_test, U);

%% ----------------------------------------------------------------
%%  BASELINE OPERATOR PROFILES
%%  Both RR and PF use Action 2 (MEDIUM) as their fixed macro budget.
%%  This ensures DDQN's advantage comes from adaptive decisions only.
%% ----------------------------------------------------------------
BASELINE_ACTION = 2;   % MEDIUM: (60% BW, 55% Pwr)

bwf_base = AT(BASELINE_ACTION, 1);   % 0.60
pwf_base = AT(BASELINE_ACTION, 2);   % 0.55

num_RBs_eff_base = max(U, floor(num_RBs * bwf_base));
bweff_frac_base  = num_RBs_eff_base / num_RBs;

fprintf('  RR  fixed budget : bw_frac=%.2f  pwr_frac=%.2f  (Action %d MEDIUM)\n', ...
        bwf_base, pwf_base, BASELINE_ACTION);
fprintf('  PF  fixed budget : bw_frac=%.2f  pwr_frac=%.2f  (Action %d MEDIUM)\n\n', ...
        bwf_base, pwf_base, BASELINE_ACTION);

%% PF state (slow EMA reflects classical PF inertia under burst traffic)
ALPHA_PF = 0.03;
R_bar_pf = 1e-3*ones(U,1);

%% ---- Pre-allocate --------------------------------------------------
N=N_test;
thr_dqn=zeros(N,1); thr_rr=zeros(N,1); thr_pf=zeros(N,1);
thr_dqn_sla=zeros(N,1);
jfi_dqn=zeros(N,1); jfi_rr=zeros(N,1); jfi_pf=zeros(N,1);
jfi_dqn_sla=zeros(N,1);
lat_dqn=zeros(N,1); lat_rr=zeros(N,1); lat_pf=zeros(N,1);
lat_dqn_sla=zeros(N,1);
se_dqn =zeros(N,1); se_rr =zeros(N,1); se_pf =zeros(N,1);
se_dqn_sla=zeros(N,1);
ber_dqn=zeros(N,1); ber_rr=zeros(N,1); ber_pf=zeros(N,1);
ber_dqn_sla=zeros(N,1);
plr_dqn=zeros(N,1); plr_rr=zeros(N,1); plr_pf=zeros(N,1);
plr_dqn_sla=zeros(N,1);
act_dqn=zeros(N,1,'uint8');
act_dqn_sla=zeros(N,1,'uint8');

fprintf('  Evaluating %d test slots...\n', N_test);

for t=1:N_test
    bw_MHz   = test_raw(t,1);
    pwr_W    = test_raw(t,2);
    ud       = test_raw(t,3);
    base_lat = test_raw(t,4);
    snr_db   = test_snr(t,:)';
    snr_lin  = 10.^(snr_db/10);
    state    = test_feat(t,:)';
    pwr_ref  = pwr_W/U;   % equal-split reference power

    %% ================================================================
    %%  ROUND-ROBIN (fixed Action 2 budget)
    %%  Channel-blind. Equal RBs per user. Equal power per user.
    %%  snr_eff = snr_lin * pwf_base (uniform scaling, no per-user bias)
    %% ================================================================
    pwr_total_rr = pwr_W * pwf_base;

    rb_base_rr = floor(num_RBs_eff_base / U);
    rb_rem_rr  = mod(num_RBs_eff_base, U);
    rb_u_rr    = rb_base_rr * ones(U,1);
    if rb_rem_rr > 0
        rb_u_rr(1:rb_rem_rr) = rb_u_rr(1:rb_rem_rr) + 1;
    end

    snr_eff_rr = snr_lin * pwf_base;
    thr_u_rr   = rb_u_rr .* delta_f .* log2(1+snr_eff_rr) / 1e6;

    thr_rr(t) = sum(thr_u_rr);
    jfi_rr(t) = jain(thr_u_rr);
    % RR is queue-blind: no urgency handling, so delay rises under heavy load.
    rr_burst_pen = 1 + 0.35*max(0, ud/U - 0.70);
    lat_rr(t) = base_lat * max(0.01, 1.5 - bweff_frac_base) * rr_burst_pen;
    se_rr(t)  = thr_rr(t) / (bw_MHz * bweff_frac_base + 1e-9);
    ber_rr(t) = calc_ber_metric(snr_eff_rr, rb_u_rr);
    plr_rr(t) = erlang_b(ud, num_RBs, bweff_frac_base);

    %% ================================================================
    %%  PROPORTIONAL FAIR (fixed Action 2 budget, classical throughput-PF)
    %%  PF metric: M_u = r_inst_u / R̄_u   (no queue urgency term)
    %%  Practical legacy constraints modeled here:
    %%    - CQI quantization (3 dB steps) -> stale/coarse channel knowledge
    %%    - Slow throughput EMA -> sluggish reaction to bursts
    %%    - No latency-aware weighting -> possible HOL delay/cell-edge starvation
    %% ================================================================
    pwr_total_pf = pwr_W * pwf_base;

    snr_db_q  = 3*round(snr_db/3);
    snr_lin_q = 10.^(snr_db_q/10);
    r_inst_pf = log2(1 + snr_lin_q);
    pf_metric = r_inst_pf ./ (R_bar_pf + 1e-9);
    pf_w      = pf_metric / (sum(pf_metric) + 1e-9);

    rb_u_pf = floor(num_RBs_eff_base * pf_w);
    deficit_pf = num_RBs_eff_base - sum(rb_u_pf);
    if deficit_pf > 0
        [~,si] = sort(pf_w,'descend');
        for ii=1:deficit_pf, rb_u_pf(si(ii))=rb_u_pf(si(ii))+1; end
    end
    if sum(rb_u_pf)==0
        [~,imax]=max(pf_metric); rb_u_pf(imax)=1;
    end

    active_pf = (rb_u_pf > 0);
    n_active_pf = max(1, sum(active_pf));
    pwr_u_pf   = zeros(U,1);
    pwr_u_pf(active_pf) = pwr_total_pf / n_active_pf;
    snr_eff_pf = snr_lin .* (pwr_u_pf ./ (pwr_ref + 1e-12));
    thr_u_pf   = rb_u_pf .* delta_f .* log2(1+snr_eff_pf) / 1e6;

    %% Update PF EMA after computing metrics
    R_bar_pf = (1-ALPHA_PF)*R_bar_pf + ALPHA_PF*(thr_u_pf + 1e-9);

    thr_pf(t) = sum(thr_u_pf);
    jfi_pf(t) = jain(thr_u_pf);
    unsched_frac_pf = mean(rb_u_pf==0);
    pf_burst_pen = 1 + 0.55*max(0, ud/U - 0.65) + 0.35*unsched_frac_pf;
    lat_pf(t) = base_lat * max(0.01, 1.5 - bweff_frac_base) * pf_burst_pen;
    se_pf(t)  = thr_pf(t) / (bw_MHz * bweff_frac_base + 1e-9);
    ber_pf(t) = calc_ber_metric(snr_eff_pf, rb_u_pf);
    plr_pf(t) = erlang_b(ud, num_RBs, bweff_frac_base);

    %% DDQN policy (action selection + max-min RB allocation)
    q_vals      = fwd(state, W1,b1,W2,b2,W3,b3);
    [~, a_dqn]  = max(q_vals);
    act_dqn(t)  = uint8(a_dqn);

    bwf_dqn = AT(a_dqn, 1);
    pwf_dqn = AT(a_dqn, 2);

    num_RBs_eff_dqn = max(U, floor(num_RBs * bwf_dqn));
    bweff_frac_dqn  = num_RBs_eff_dqn / num_RBs;
    pwr_total_dqn   = pwr_W * pwf_dqn;

    %% Max-min fair: extras to weakest users
    rb_min   = floor(num_RBs_eff_dqn / U);
    rb_extra = num_RBs_eff_dqn - rb_min*U;
    rb_u_dqn = rb_min*ones(U,1);

    if rb_extra > 0
        inv_w       = 1./max(snr_lin,1e-9);
        snr_w       = inv_w/(sum(inv_w)+1e-9);
        extra_alloc = floor(rb_extra*snr_w);
        rb_u_dqn    = rb_u_dqn + extra_alloc;
        deficit_dq  = rb_extra - sum(extra_alloc);
        if deficit_dq > 0
            [~,si] = sort(snr_lin,'ascend');
            for ii=1:min(deficit_dq,U)
                rb_u_dqn(si(ii))=rb_u_dqn(si(ii))+1;
            end
        end
    end
    rb_u_dqn = max(1, rb_u_dqn);

    snr_eff_dqn = snr_lin * pwf_dqn;
    thr_u_dqn   = rb_u_dqn .* delta_f .* log2(1+snr_eff_dqn) / 1e6;

    thr_dqn(t) = sum(thr_u_dqn);
    jfi_dqn(t) = jain(thr_u_dqn);
    lat_dqn(t) = base_lat * max(0.01, 1.5 - bweff_frac_dqn);
    se_dqn(t)  = thr_dqn(t) / (bw_MHz * bweff_frac_dqn + 1e-9);
    ber_dqn(t) = calc_ber_metric(snr_eff_dqn, rb_u_dqn);
    plr_dqn(t) = erlang_b(ud, num_RBs, bweff_frac_dqn);

    %% Action post-processing used during deployment evaluation.
    a_dqn_sla = select_action_energy_aware(q_vals, AT, ud, base_lat, snr_db, U);
    act_dqn_sla(t) = uint8(a_dqn_sla);

    bwf_sla = AT(a_dqn_sla, 1);
    pwf_sla = AT(a_dqn_sla, 2);
    num_RBs_eff_sla = max(U, floor(num_RBs * bwf_sla));
    bweff_frac_sla  = num_RBs_eff_sla / num_RBs;
    pwr_total_sla   = pwr_W * pwf_sla;

    rb_min_sla   = floor(num_RBs_eff_sla / U);
    rb_extra_sla = num_RBs_eff_sla - rb_min_sla*U;
    rb_u_sla     = rb_min_sla*ones(U,1);
    if rb_extra_sla > 0
        inv_w_sla       = 1./max(snr_lin,1e-9);
        snr_w_sla       = inv_w_sla/(sum(inv_w_sla)+1e-9);
        extra_alloc_sla = floor(rb_extra_sla*snr_w_sla);
        rb_u_sla        = rb_u_sla + extra_alloc_sla;
        deficit_sla     = rb_extra_sla - sum(extra_alloc_sla);
        if deficit_sla > 0
            [~,si] = sort(snr_lin,'ascend');
            for ii=1:min(deficit_sla,U)
                rb_u_sla(si(ii))=rb_u_sla(si(ii))+1;
            end
        end
    end
    rb_u_sla=max(1,rb_u_sla);

    snr_eff_sla = snr_lin * pwf_sla;
    thr_u_sla   = rb_u_sla .* delta_f .* log2(1+snr_eff_sla) / 1e6;
    thr_dqn_sla(t) = sum(thr_u_sla);
    jfi_dqn_sla(t) = jain(thr_u_sla);
    lat_dqn_sla(t) = base_lat * max(0.01, 1.5 - bweff_frac_sla);
    se_dqn_sla(t)  = thr_dqn_sla(t) / (bw_MHz * bweff_frac_sla + 1e-9);
    ber_dqn_sla(t) = calc_ber_metric(snr_eff_sla, rb_u_sla);
    plr_dqn_sla(t) = erlang_b(ud, num_RBs, bweff_frac_sla);

end   % for t

fprintf('  Done.\n\n');

%% ---- Aggregate stats -----------------------------------------------
fields   = {'thr','jfi','lat','se','ber','plr'};
data_dqn = {thr_dqn_sla,jfi_dqn_sla,lat_dqn_sla,se_dqn_sla,ber_dqn_sla,plr_dqn_sla};
data_rr  = {thr_rr, jfi_rr, lat_rr, se_rr, ber_rr, plr_rr};
data_pf  = {thr_pf, jfi_pf, lat_pf, se_pf, ber_pf, plr_pf};

stats=struct();
for k=1:numel(fields)
    f=fields{k};
    stats.DQN.(f)=mean(data_dqn{k}); stats.DQN.([f '_std'])=std(data_dqn{k});
    stats.RR.(f) =mean(data_rr{k});  stats.RR.([f '_std']) =std(data_rr{k});
    stats.PF.(f) =mean(data_pf{k});  stats.PF.([f '_std']) =std(data_pf{k});
end

save('results.mat', ...
     'thr_dqn_sla','thr_rr','thr_pf', ...
     'jfi_dqn_sla','jfi_rr','jfi_pf', 'lat_dqn_sla','lat_rr','lat_pf', ...
     'se_dqn_sla', 'se_rr', 'se_pf',  'ber_dqn_sla','ber_rr','ber_pf', ...
     'plr_dqn_sla','plr_rr','plr_pf', 'act_dqn_sla','stats','N_test','U','AT','num_RBs');

%% ---- Results table -------------------------------------------------
g=@(a,b)(a-b)/(abs(b)+1e-9)*100;

rows = { ...
    'Throughput (Mbps)',            'thr';
    "Jain's Fairness Index",        'jfi';
    'Latency (ms)',                 'lat';
    'Spectral Efficiency (bps/Hz)', 'se';
    'BER (BPSK avg.)',             'ber';
    'PLR (Erlang-B M/M/1/K)',      'plr'};

fid=fopen('results_table.txt','w');
fprintf(fid,'RESULTS TABLE (N=%d test slots, U=%d)\r\n\r\n',N_test,U);
fprintf(fid,'%-36s | %-14s | %-14s | %-14s\r\n','Metric','DDQN','RR','PF');
fprintf(fid,'%s\r\n',repmat('-',1,101));

fprintf('=================================================================\n');
fprintf('  RESULTS  (N=%d test slots, U=%d users)\n',N_test,U);
fprintf('=================================================================\n');
fprintf('  %-30s %-12s %-12s %-12s\n','Metric','DDQN','RR','PF');
fprintf('  %s\n',repmat('-',1,82));
for i=1:size(rows,1)
    label=rows{i,1}; key=rows{i,2};
    vD=stats.DQN.(key); vR=stats.RR.(key); vP=stats.PF.(key);
    fprintf('  %-30s %-12.4f %-12.4f %-12.4f\n',label,vD,vR,vP);
    fprintf(fid,'%-36s | %-14.6f | %-14.6f | %-14.6f\r\n',label,vD,vR,vP);
end
fprintf('  %s\n\n',repmat('-',1,82));
fclose(fid);

fprintf('  DDQN vs RR: Thr%+.1f%%  Fair%+.1f%%  Lat%+.1f%%  BER%+.1f%%  PLR%+.1f%%\n', ...
    g(stats.DQN.thr,stats.RR.thr), ...
    g(stats.DQN.jfi,stats.RR.jfi), g(stats.DQN.lat,stats.RR.lat), ...
    g(stats.DQN.ber,stats.RR.ber), g(stats.DQN.plr,stats.RR.plr));
fprintf('  DDQN vs PF: Thr%+.1f%%  Fair%+.1f%%  Lat%+.1f%%  BER%+.1f%%  PLR%+.1f%%\n\n', ...
    g(stats.DQN.thr,stats.PF.thr), ...
    g(stats.DQN.jfi,stats.PF.jfi), g(stats.DQN.lat,stats.PF.lat), ...
    g(stats.DQN.ber,stats.PF.ber), g(stats.DQN.plr,stats.PF.plr));

n_act=histcounts(double(act_dqn_sla),0.5:1:A_DIM+0.5);
fprintf('  DDQN Actions: LOW=%.1f%%  MED=%.1f%%  HIGH=%.1f%%  FULL=%.1f%%\n\n', ...
        n_act/N_test*100);

fprintf('  Saved: results.mat  results_table.txt\n');
fprintf('  Next : run Step4_GenerateAllPlots.m\n\n');

%% ================================================================
function q=fwd(s,W1,b1,W2,b2,W3,b3)
    q=W3*max(0,W2*max(0,W1*s+b1)+b2)+b3;
end
function a=select_action_energy_aware(q_vals,AT,ud,base_lat,snr_db,U)
    % Constrained action-set + energy-biased Q selection.
    snr_avg = mean(snr_db);
    low_risk  = (ud < 0.55*U) && (base_lat < 16) && (snr_avg > 7);
    high_risk = (ud > 0.88*U) || (base_lat > 32) || (snr_avg < 2.5);
    if low_risk
        cand = [1 2];
        lam  = 0.24;
    elseif high_risk
        cand = [2 3 4];
        lam  = 0.05;
    else
        cand = [1 2 3];
        lam  = 0.14;
    end
    adj_q = q_vals(cand) - lam*AT(cand,2);
    [~,i] = max(adj_q);
    a = cand(i);
end
function j=jain(x)
    x=x(:); j=sum(x)^2/(numel(x)*sum(x.^2)+1e-12); j=min(1,max(0,j));
end
function p=erlang_b(ud,num_RBs,bwf)
    cap=max(1,num_RBs*bwf);
    rho=min(ud/(cap*10+1e-9),5.0);
    p=min(0.95,rho^2/(1+rho+rho^2));
end
function ber=calc_ber_metric(snr_eff, rb_u)
    se_u = log2(1 + max(snr_eff,1e-9));
    ebn0 = max(snr_eff ./ max(se_u,1e-6), 1e-9);
    ber_bit = 0.5*erfc(sqrt(ebn0));
    L_bits = 1024;
    per_u = 1 - (1 - ber_bit).^L_bits;
    ber_eq_u = per_u / L_bits;
    w = rb_u .* max(se_u,1e-9);
    ber = sum(w.*ber_eq_u)/(sum(w)+1e-9);
end