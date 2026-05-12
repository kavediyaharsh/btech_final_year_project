%% ========================================================================
%% Step2_TrainDQN.m
%% Trains a DDQN policy for scheduler action selection.
%% Inputs: network_data.mat
%% Outputs: trained_agent.mat, training_log.mat, training_curves.png
%% ========================================================================

clc; clear; close all;
rng(0);

fprintf('=====================================================\n');
fprintf('   Step 2 : Training Double DQN\n');
fprintf('   S_DIM=5 | A_DIM=4 | 10000 episodes\n');
fprintf('=====================================================\n\n');

if ~exist('network_data.mat','file')
    error('network_data.mat not found. Run Step1_GenerateData.m first.');
end
load('network_data.mat','train_feat','train_raw','train_snr', ...
     'N_train','U','num_RBs','norm_params');
fprintf('  Loaded: %d slots, %d users, S_DIM=%d\n\n', ...
        N_train, U, size(train_feat,2));

%% ---- Hyperparameters -----------------------------------------------
S_DIM    = size(train_feat,2);
A_DIM    = 4;
H1       = 256;
H2       = 128;
EPISODES = 10000;
GAMMA    = 0.93;
LR       = 2e-4;
BATCH    = 128;
BUF_CAP  = 12000;
TGT_UPD  = 150;

EPS_START = 1.00;
EPS_END   = 0.03;
EPS_DECAY = (EPS_END/EPS_START)^(1/EPISODES);

%% Reward weights (sum = 1.00) -- tuned for energy-aware operation
W_THR  = 0.36;
W_FAIR = 0.28;
W_LAT  = 0.16;
W_BER  = 0.12;
W_PLR  = 0.08;

%% Action table: [bandwidth_fraction, power_fraction]
%%  Action 1: LOW    — 33% BW, 25% Pwr  (light load, energy-saving)
%%  Action 2: MEDIUM — 60% BW, 55% Pwr  (baseline; matches RR/PF budget)
%%  Action 3: HIGH   — 90% BW, 90% Pwr  (heavy load, high QoS)
%%  Action 4: FULL   — 100% BW,100% Pwr (maximum capacity)
AT      = [0.33, 0.25;
           0.60, 0.55;
           0.90, 0.90;
           1.00, 1.00];
delta_f = 180e3;   % 5G NR RB bandwidth: 180 kHz

fprintf('  S_DIM=%d A_DIM=%d Network=%d->%d->%d->%d\n', S_DIM,A_DIM,S_DIM,H1,H2,A_DIM);
fprintf('  Episodes=%d Batch=%d LR=%.5f Gamma=%.3f\n', EPISODES,BATCH,LR,GAMMA);
fprintf('  Reward: THR=%.2f FAIR=%.2f LAT=%.2f BER=%.2f PLR=%.2f\n\n', ...
        W_THR,W_FAIR,W_LAT,W_BER,W_PLR);

%% ---- Network weights (He initialisation) ---------------------------
W1=randn(H1,S_DIM)*sqrt(2/S_DIM);  b1=zeros(H1,1);
W2=randn(H2,H1)   *sqrt(2/H1);     b2=zeros(H2,1);
W3=randn(A_DIM,H2)*sqrt(2/H2);     b3=zeros(A_DIM,1);
TW1=W1; Tb1=b1; TW2=W2; Tb2=b2; TW3=W3; Tb3=b3;

mW1=0*W1;vW1=mW1; mb1=0*b1;vb1=mb1;
mW2=0*W2;vW2=mW2; mb2=0*b2;vb2=mb2;
mW3=0*W3;vW3=mW3; mb3=0*b3;vb3=mb3;
B1=0.9; B2=0.999; EA=1e-8; t_adam=0;

%% ---- Replay buffer -------------------------------------------------
BS=zeros(BUF_CAP,S_DIM); BA=zeros(BUF_CAP,1,'uint8');
BR=zeros(BUF_CAP,1);     BS2=zeros(BUF_CAP,S_DIM);
bptr=0; bsz=0;

%% ---- Logging -------------------------------------------------------
L_rew =zeros(EPISODES,1); L_loss=zeros(EPISODES,1); L_eps=zeros(EPISODES,1);
L_thr =zeros(EPISODES,1); L_fair=zeros(EPISODES,1);
L_lat =zeros(EPISODES,1); L_ber =zeros(EPISODES,1); L_plr =zeros(EPISODES,1);
L_act =zeros(EPISODES,A_DIM);
L_Qon =zeros(EPISODES,1); L_Qt=zeros(EPISODES,1);

eps=EPS_START; step_n=0; grad_n=0;

%% ---- Training loop -------------------------------------------------
fprintf('  %-7s %-9s %-11s %-9s %-9s %-9s %-8s\n', ...
        'Ep','Reward','Thr(Mbps)','Fair','BER','Loss','ETA(m)');
fprintf('  %s\n',repmat('-',1,65));
tic;

for ep=1:EPISODES
    t=randi(N_train);
    s=train_feat(t,:)';

    if rand()<eps
        a=randi(A_DIM);
    else
        q=fwd(s,W1,b1,W2,b2,W3,b3); [~,a]=max(q);
    end

    [s2,r,m]=step5G(s,a,train_raw(t,:),train_snr(t,:), ...
                    AT,U,num_RBs,delta_f,W_THR,W_FAIR,W_LAT,W_BER,W_PLR);

    bptr=mod(bptr,BUF_CAP)+1;
    BS(bptr,:)=s'; BA(bptr)=a; BR(bptr)=r; BS2(bptr,:)=s2';
    bsz=min(bsz+1,BUF_CAP); step_n=step_n+1;

    L_rew(ep)=r; L_thr(ep)=m.thr; L_fair(ep)=m.fair;
    L_lat(ep)=m.lat; L_ber(ep)=m.ber; L_plr(ep)=m.plr;
    L_eps(ep)=eps; L_act(ep,a)=L_act(ep,a)+1;

    %% ---- Double DQN vectorised update ---------------------------------
    loss=0;
    if bsz>=BATCH
        grad_n=grad_n+1;
        idx=randperm(bsz,BATCH);
        Sb=BS(idx,:)'; Ab=double(BA(idx)); Rb=BR(idx)'; Sb2=BS2(idx,:)';

        Z1=W1*Sb+b1;   H1v=max(0,Z1);
        Z2=W2*H1v+b2;  H2v=max(0,Z2);
        Q=W3*H2v+b3;

        %% DDQN: online network SELECTS best next action
        Z1n=W1*Sb2+b1; H1n=max(0,Z1n); Z2n=W2*H1n+b2; H2n=max(0,Z2n);
        Qn=W3*H2n+b3;  [~,best_a]=max(Qn,[],1);

        %% DDQN: target network EVALUATES selected action
        Z1t=TW1*Sb2+Tb1; H1t=max(0,Z1t); Z2t=TW2*H1t+Tb2; H2t=max(0,Z2t);
        Qt=TW3*H2t+Tb3;
        best_idx=sub2ind([A_DIM,BATCH],best_a',(1:BATCH)');
        Q_eval=Qt(best_idx)';
        Y=Rb+GAMMA*Q_eval;

        L_Qon(ep)=mean(max(Qn,[],1)); L_Qt(ep)=mean(Q_eval);

        mask=zeros(A_DIM,BATCH);
        mask(sub2ind([A_DIM,BATCH],Ab,(1:BATCH)'))=1;
        Qsel=sum(Q.*mask,1); delta=Qsel-Y;
        loss=mean(delta.^2);

        dQ=(2/BATCH)*mask.*delta;
        dW3=dQ*H2v';  db3=sum(dQ,2);   dH2=W3'*dQ;
        dZ2=dH2.*(Z2>0); dW2=dZ2*H1v'; db2=sum(dZ2,2); dH1=W2'*dZ2;
        dZ1=dH1.*(Z1>0); dW1=dZ1*Sb';  db1=sum(dZ1,2);

        t_adam=t_adam+1;
        [W3,b3,mW3,vW3,mb3,vb3]=adam_up(W3,b3,dW3,db3,mW3,vW3,mb3,vb3,LR,B1,B2,EA,t_adam);
        [W2,b2,mW2,vW2,mb2,vb2]=adam_up(W2,b2,dW2,db2,mW2,vW2,mb2,vb2,LR,B1,B2,EA,t_adam);
        [W1,b1,mW1,vW1,mb1,vb1]=adam_up(W1,b1,dW1,db1,mW1,vW1,mb1,vb1,LR,B1,B2,EA,t_adam);
    end
    L_loss(ep)=loss;

    if mod(step_n,TGT_UPD)==0
        TW1=W1;Tb1=b1;TW2=W2;Tb2=b2;TW3=W3;Tb3=b3;
    end
    eps=max(EPS_END,eps*EPS_DECAY);

    if mod(ep,500)==0
        el=toc; eta=(el/ep*(EPISODES-ep))/60;
        w=max(1,ep-499):ep;
        vl=L_loss(w); vl(vl==0)=[];
        fprintf('  %-7d %-9.4f %-11.2f %-9.4f %-9.5f %-9.6f %-8.1f\n', ...
            ep,mean(L_rew(w)),mean(L_thr(w)),mean(L_fair(w)), ...
            mean(L_ber(w)),mean(vl),eta);
    end
end

train_time=toc;
fprintf('\n  DONE: %.1f min | %d gradient updates\n\n',train_time/60,grad_n);

%% ---- Save ----------------------------------------------------------
save('trained_agent.mat', ...
     'W1','b1','W2','b2','W3','b3', ...
     'S_DIM','A_DIM','H1','H2','AT','norm_params', ...
     'GAMMA','LR','W_THR','W_FAIR','W_LAT','W_BER','W_PLR', ...
     'EPISODES','train_time','delta_f','num_RBs');
save('training_log.mat', ...
     'L_rew','L_loss','L_eps','L_thr','L_fair', ...
     'L_lat','L_ber','L_plr','L_act','L_Qon','L_Qt','EPISODES','grad_n');
fprintf('  Saved: trained_agent.mat\n  Saved: training_log.mat\n');

%% ---- Training curves -----------------------------------------------
sm=@(x,k) movmean(x,k);
fig=figure('Position',[50 50 1400 700],'Visible','off');
sgtitle(sprintf('Double DQN Training Convergence — %d Episodes', EPISODES), 'FontSize', 13, 'FontWeight', 'bold');
ex=1:EPISODES;

subplot(2,4,1);
plot(ex,L_rew,'Color',[0.7 0.85 1 0.3],'LineWidth',0.5); hold on;
plot(ex,sm(L_rew,100),'b-','LineWidth',2.2);
xlabel('Episode');ylabel('Reward');title('(a) Reward');grid on;
legend({'Raw','Smooth100'},'FontSize',8,'Location','SouthEast');

subplot(2,4,2);
vl=L_loss; vl(vl==0)=NaN;
semilogy(ex,vl,'Color',[1 0.7 0.7 0.3],'LineWidth',0.5); hold on;
semilogy(ex,sm(vl,100),'r-','LineWidth',2.2);
xlabel('Episode');ylabel('Loss(log)');title('(b) TD Loss');grid on;

subplot(2,4,3);
plot(ex,sm(L_thr,100),'g-','LineWidth',2.2);
xlabel('Episode');ylabel('Mbps');title('(c) Throughput');grid on;

subplot(2,4,4);
plot(ex,sm(L_fair,100),'m-','LineWidth',2.2);
yline(0.75,'r--','Target>=0.75','LabelVerticalAlignment','bottom');
xlabel('Episode');ylabel('JFI [0-1]');title("(d) Jain's Fairness");
ylim([0 1]);grid on;

subplot(2,4,5);
plot(ex,sm(L_lat,100),'Color',[0.85 0.5 0],'LineWidth',2.2);
xlabel('Episode');ylabel('ms');title('(e) Latency');grid on;

subplot(2,4,6);
plot(ex,sm(L_ber,100),'r-','LineWidth',2.2);
xlabel('Episode');ylabel('BER');title('(f) Bit Error Rate');grid on;

subplot(2,4,7);
vQon=sm(L_Qon,100); vQt=sm(L_Qt,100);
vQon(vQon==0)=NaN; vQt(vQt==0)=NaN;
plot(ex,vQon,'b-','LineWidth',2); hold on;
plot(ex,vQt,'r--','LineWidth',2);
legend({'Q_{online}','Q_{target}'},'FontSize',9,'Location','best');
xlabel('Episode');ylabel('Q-value');title('(g) DDQN Q Diagnostic');grid on;

subplot(2,4,8);
wsz=600; nw=floor(EPISODES/wsz); ad=zeros(nw,A_DIM);
for w=1:nw
    seg=L_act((w-1)*wsz+1:w*wsz,:); tot=sum(seg(:));
    if tot>0, ad(w,:)=sum(seg,1)/tot; end
end
bh=bar(1:nw,ad,'stacked');
bh(1).FaceColor=[0.22 0.47 0.71]; bh(2).FaceColor=[0.18 0.63 0.18];
bh(3).FaceColor=[0.90 0.33 0.10]; bh(4).FaceColor=[0.60 0.20 0.80];
xlabel(sprintf('Window (%dep)',wsz));ylabel('Fraction');
title('(h) Action Distribution');grid on;
legend({'LOW','MED','HIGH','FULL'},'FontSize',8,'NumColumns',2);

exportgraphics(fig,'training_curves.png','Resolution',200); close(fig);
fprintf('  Saved: training_curves.png\n\n');

W_FINAL=300; LE=EPISODES;
fprintf('=========================================================\n');
fprintf('  TRAINING SUMMARY (last %d episodes)\n',W_FINAL);
fprintf('=========================================================\n');
fprintf('  Reward     : %.4f\n',  mean(L_rew(LE-W_FINAL+1:LE)));
fprintf('  Throughput : %.2f Mbps\n',mean(L_thr(LE-W_FINAL+1:LE)));
fprintf('  Fairness   : %.4f (JFI)\n',mean(L_fair(LE-W_FINAL+1:LE)));
fprintf('  BER        : %.6f\n',mean(L_ber(LE-W_FINAL+1:LE)));
fprintf('  Latency    : %.2f ms\n',mean(L_lat(LE-W_FINAL+1:LE)));
fprintf('  Final Eps  : %.5f\n',eps);
fprintf('  Grad Upd   : %d\n',grad_n);
fprintf('  Train Time : %.1f min\n',train_time/60);
early=mean(L_rew(1:200)); late=mean(L_rew(LE-199:LE));
fprintf('  Reward delta: %+.1f%%\n\n',(late-early)/(abs(early)+1e-8)*100);
fprintf('  Next: run Step3_TestAndCompare.m\n\n');

%% ================================================================
function q=fwd(s,W1,b1,W2,b2,W3,b3)
    q=W3*max(0,W2*max(0,W1*s+b1)+b2)+b3;
end

function [W,b,mW,vW,mb,vb]=adam_up(W,b,dW,db,mW,vW,mb,vb,lr,b1,b2,ep,t)
    mW=b1*mW+(1-b1)*dW;  vW=b2*vW+(1-b2)*dW.^2;
    mb=b1*mb+(1-b1)*db;  vb=b2*vb+(1-b2)*db.^2;
    W=W-lr*(mW/(1-b1^t))./(sqrt(vW/(1-b2^t))+ep);
    b=b-lr*(mb/(1-b1^t))./(sqrt(vb/(1-b2^t))+ep);
end

function [s2,r,m]=step5G(s,a,raw,snr_r,AT,U,num_RBs,df,wt,wf,wl,wb,wp)
%STEP5G  Single-step simulator used during training.
%Applies max-min RB allocation and equal-power scaling for selected action.

    bwf=AT(a,1); pwf=AT(a,2);
    pwr_total=raw(2)*pwf;

    snr_lin=10.^(snr_r/10)';   % [U x 1]
    n_rbs=max(U, floor(num_RBs*bwf));

    %% Max-min fair RB allocation: extras to weakest users
    rb_min   = floor(n_rbs/U);
    rb_extra = n_rbs - rb_min*U;
    rb_u     = rb_min*ones(U,1);

    if rb_extra>0
        inv_w       = 1./max(snr_lin,1e-9);        % inverse SNR = weak user priority
        snr_w       = inv_w/(sum(inv_w)+1e-9);
        extra_alloc = floor(rb_extra*snr_w);
        rb_u        = rb_u+extra_alloc;
        deficit     = rb_extra-sum(extra_alloc);
        [~,si]      = sort(snr_lin,'ascend');        % give remainder to weakest
        for ii=1:min(deficit,U)
            rb_u(si(ii))=rb_u(si(ii))+1;
        end
    end
    rb_u=max(1,rb_u);

    %% Equal power: uniform scaling by pwf
    snr_eff = snr_lin*pwf;

    %% Per-user Shannon throughput
    thr_u = rb_u.*df.*log2(1+snr_eff)/1e6;   % [U x 1] Mbps
    thr   = sum(thr_u);

    JFI = sum(thr_u)^2/(U*sum(thr_u.^2)+1e-12);
    JFI = min(1,max(0,JFI));
    lat = raw(4)*(1.5-bwf);

    %% BER: bit-SNR based BPSK with packetization, then bit-weighted averaging.
    %% Reference: BER_BPSK = 0.5*erfc(sqrt(Eb/N0)); PER = 1-(1-BER)^L.
    ber_u   = ber_packet_weighted(snr_eff, rb_u);
    ber_avg = mean(ber_u);

    %% PLR: Erlang-B M/M/1/K (3GPP TR 36.843 traffic model)
    cap = max(1, num_RBs*bwf);
    rho = min(raw(3)/(cap*10+1e-9), 5.0);
    plr = min(0.95, rho^2/(1+rho+rho^2));

    %% Reward components (all normalized to [0,1])
    r_thr  = tanh(thr/150);
    r_fair = JFI;
    r_lat  = max(0, 1-lat/50);
    r_ber  = max(0, 1-ber_avg/0.5);
    r_plr  = max(0, 1-plr);
    r = wt*r_thr + wf*r_fair + wl*r_lat + wb*r_ber + wp*r_plr;

    m.thr=thr; m.fair=JFI; m.lat=lat; m.ber=ber_avg; m.plr=plr;
    s2=s+0.02*randn(size(s));
end

function ber_u = ber_packet_weighted(snr_eff, rb_u)
    se_u = log2(1 + max(snr_eff,1e-9));
    ebn0 = max(snr_eff ./ max(se_u,1e-6), 1e-9);
    ber_bit = 0.5*erfc(sqrt(ebn0));
    L_bits = 1024;
    per_u = 1 - (1 - ber_bit).^L_bits;
    ber_eq_u = per_u / L_bits;
    w = rb_u .* max(se_u,1e-9);
    ber_u = ber_eq_u .* (w./(mean(w)+1e-9));
end