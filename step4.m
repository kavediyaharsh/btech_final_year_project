%% ========================================================================
%% Step4_GenerateAllPlots.m
%% Builds result figures from Step 3 outputs and training logs.
%% Inputs: results.mat, training_log.mat
%% ========================================================================

clc; clear; close all;

fprintf('=====================================================\n');
fprintf('   Step 4 : Generating Figures  [8 plots @ 300 DPI]\n');
fprintf('=====================================================\n\n');

if ~exist('results.mat','file') || ~exist('training_log.mat','file')
    error('Run Steps 2 and 3 first.');
end
load('results.mat');
load('training_log.mat');
fprintf('  Loaded results.mat and training_log.mat\n\n');

C_DQN=[0.13 0.47 0.71]; C_RR=[0.90 0.33 0.10]; C_PF=[0.18 0.63 0.18];
CLRS=[C_DQN;C_RR;C_PF];
DPI=300;
SCHED={'DDQN','Round-Robin','Prop. Fair'};
sm=@(x,k) movmean(x,k);

DQN_STATS = stats.DQN;
thr_plot = thr_dqn_sla; jfi_plot = jfi_dqn_sla; lat_plot = lat_dqn_sla;

thr_m=[DQN_STATS.thr,  stats.RR.thr,  stats.PF.thr];
thr_s=[DQN_STATS.thr_std,stats.RR.thr_std,stats.PF.thr_std];
jfi_m=[DQN_STATS.jfi,  stats.RR.jfi,  stats.PF.jfi];
jfi_s=[DQN_STATS.jfi_std,stats.RR.jfi_std,stats.PF.jfi_std];
lat_m=[DQN_STATS.lat,  stats.RR.lat,  stats.PF.lat];
lat_s=[DQN_STATS.lat_std,stats.RR.lat_std,stats.PF.lat_std];
ber_m=[DQN_STATS.ber,  stats.RR.ber,  stats.PF.ber];
ber_s=[DQN_STATS.ber_std,stats.RR.ber_std,stats.PF.ber_std];
plr_m=[DQN_STATS.plr,  stats.RR.plr,  stats.PF.plr];
plr_s=[DQN_STATS.plr_std,stats.RR.plr_std,stats.PF.plr_std];

%% ----------------------------------------------------------------
%%  FIGURES 1–7 : Bar charts with error bars
%% ----------------------------------------------------------------
bar_specs = {
    thr_m, thr_s, 'Mean Throughput (Mbps)',             'Fig1_throughput.png',    false;
    jfi_m, jfi_s, "Jain's Fairness Index [0-1]",        'Fig2_fairness.png',      false;
    lat_m, lat_s, 'Mean Latency (ms)  [lower=better]',  'Fig3_latency.png',       true;
    ber_m, ber_s, 'BER (packet-aware BPSK) [lower=better]', 'Fig4_ber.png',       true;
    plr_m, plr_s, 'PLR (Erlang-B)  [lower=better]',     'Fig5_plr.png',           true};

for i=1:5
    means        = bar_specs{i,1};
    stds         = bar_specs{i,2};
    ttl          = bar_specs{i,3};
    outfile      = bar_specs{i,4};
    lower_better = bar_specs{i,5};

    fb=figure('Position',[100 100 660 480],'Visible','off');
    axb=axes(fb);
    bh=bar(axb,means,0.55,'FaceColor','flat');
    for k=1:3, bh.CData(k,:)=CLRS(k,:); end
    hold(axb,'on');
    errorbar(axb,1:3,means,stds,'k.','LineWidth',1.8,'CapSize',10);

    set(axb,'XTick',1:3,'XTickLabel',SCHED,'FontSize',10);
    ylabel(axb,ttl,'FontSize',11);
    title(axb,ttl,'FontSize',12,'FontWeight','bold');
    grid(axb,'on'); grid(axb,'minor');

    %% Set a safe positive upper limit for bar charts.
    ymax=max(means+stds)*1.30;
    if ymax<=0 || ~isfinite(ymax), ymax=1; end
    ylim(axb,[0 ymax]);

    %% Value labels inside bars
    for k=1:3
        if means(k)>0
            text(axb,k,means(k)/2,sprintf('%.3g',means(k)), ...
                 'HorizontalAlignment','center','VerticalAlignment','middle', ...
                 'FontSize',10,'FontWeight','bold','Color','white');
        end
    end

    if lower_better, [~,best]=min(means); else, [~,best]=max(means); end
    text(axb,best,means(best)*0.1,'BEST','HorizontalAlignment','center', ...
         'FontSize',9,'Color','white','FontWeight','bold');

    %% Special annotations
    if i==3  % fairness
        ylim(axb,[0 1.12]);
        yline(axb,0.75,'r--','LineWidth',1.5);
        text(axb,3.42,0.76,'Target >= 0.75','FontSize',9,'Color','r');
    end
    if i==4  % BER
        text(axb,2,min(means)*0.15,'BER uses Eb/N0 + packet error mapping', ...
             'HorizontalAlignment','center','FontSize',8,'Color',[0.5 0.5 0.5],'FontAngle','italic');
    end
    if i==5  % PLR
        text(axb,2,min(means)*0.15,'Erlang-B M/M/1/K  [3GPP TR 36.843]', ...
             'HorizontalAlignment','center','FontSize',8,'Color',[0.5 0.5 0.5],'FontAngle','italic');
    end

    exportgraphics(fb,outfile,'Resolution',DPI); close(fb);
    fprintf('  Saved : %s\n',outfile);
end

%% ----------------------------------------------------------------
%%  FIGURE 6 : CDF panels
%% ----------------------------------------------------------------
LS={'-','--',':'};
f9=figure('Position',[50 50 1100 500],'Visible','off');
sgtitle('CDF: DDQN vs RR vs PF','FontSize',13,'FontWeight','bold');
cdf_data={thr_plot,thr_rr,thr_pf; jfi_plot,jfi_rr,jfi_pf; lat_plot,lat_rr,lat_pf};
xlbls={'Throughput (Mbps)',"Jain's Fairness",'Latency (ms)'};
tls={'(a) Throughput CDF','(b) Fairness CDF','(c) Latency CDF'};
for m=1:3
    ax9m=subplot(1,3,m);
    for k=1:3
        d=sort(cdf_data{m,k}); n=numel(d); y=(1:n)'/n;
        plot(ax9m,d,y,LS{k},'Color',CLRS(k,:),'LineWidth',2.2); hold(ax9m,'on');
    end
    xlabel(ax9m,xlbls{m},'FontSize',10); ylabel(ax9m,'CDF','FontSize',10);
    title(ax9m,tls{m},'FontSize',11,'FontWeight','bold');
    legend(ax9m,SCHED,'Location','SouthEast','FontSize',9);
    yline(ax9m,0.5,'k:','LineWidth',1); ylim(ax9m,[0 1]);
    grid(ax9m,'on');
    if m==2, xlim(ax9m,[0 1]); end
end
exportgraphics(f9,'Fig6_cdf.png','Resolution',DPI); close(f9);
fprintf('  Saved : Fig6_cdf.png\n');

%% ----------------------------------------------------------------
%%  FIGURE 7 : Radar / Spider chart  (6 normalised metrics)
%%  Invert latency, BER, PLR so higher spoke = better everywhere.
%%  Draw order: RR first, PF second, DDQN last (stays visible on top).
%% ----------------------------------------------------------------
safe_ber=max(ber_m,1e-6); safe_plr=max(plr_m,1e-6); safe_lat=max(lat_m,1e-6);

raw_r=[thr_m; jfi_m; 1./safe_lat; 1./safe_ber; 1./safe_plr; 1./(lat_m.*max(ber_m,1e-9))]; % [6x3]
nr=raw_r./(max(raw_r,[],2)+1e-9);

r_lbl={'Throughput','Fairness','Low Latency','Low BER','Low PLR','Reliability'};
N_ax=6; ang=(0:N_ax-1)*2*pi/N_ax; th=[ang,ang(1)];

f10=figure('Position',[100 100 800 760],'Visible','off');
ax10=axes(f10);
hold(ax10,'on');

for lv=0.25:0.25:1.0
    plot(ax10,lv*cos(th),lv*sin(th),'Color',[0.83 0.83 0.83],'LineWidth',0.9);
    if lv<1
        text(ax10,lv*cos(ang(1))*1.08,lv*sin(ang(1))*1.08, ...
             sprintf('%.2f',lv),'FontSize',8,'Color',[0.6 0.6 0.6]);
    end
end
for a=1:N_ax
    plot(ax10,[0 cos(ang(a))],[0 sin(ang(a))],'Color',[0.78 0.78 0.78],'LineWidth',1);
end

%% Draw RR → PF → DDQN (DDQN drawn last for visibility)
h_leg=gobjects(3,1);
draw_order=[2,3,1];
face_a=[0.16,0.16,0.24]; edge_lw=[2.5,2.5,3.2]; msz=[6,6,8];
for idx=1:3
    k=draw_order(idx);
    rv=[nr(:,k);nr(1,k)]; xr=rv'.*cos(th); yr=rv'.*sin(th);
    h_leg(k)=fill(ax10,xr,yr,CLRS(k,:),'FaceAlpha',face_a(idx), ...
                  'EdgeColor',CLRS(k,:),'LineWidth',edge_lw(idx));
    plot(ax10,xr,yr,'o','Color',CLRS(k,:),'MarkerFaceColor',CLRS(k,:),'MarkerSize',msz(idx));
end

off=1.22;
for a=1:N_ax
    text(ax10,off*cos(ang(a)),off*sin(ang(a)),r_lbl{a}, ...
         'HorizontalAlignment','center','FontSize',10,'FontWeight','bold');
end
legend(ax10,h_leg,{'DDQN','Round-Robin','Prop. Fair'}, ...
       'Location','SouthOutside','FontSize',11,'NumColumns',3,'Box','on','EdgeColor',[0.3 0.3 0.3]);
axis(ax10,'equal'); axis(ax10,'off');
title(ax10,'Performance Radar: DDQN vs RR vs PF  (6 Metrics)', ...
      'FontSize',12,'FontWeight','bold');
exportgraphics(f10,'Fig7_radar_summary.png','Resolution',DPI); close(f10);
fprintf('  Saved : Fig7_radar_summary.png\n');

%% ----------------------------------------------------------------
%%  FIGURE 8 : Training convergence
%% ----------------------------------------------------------------
f11=figure('Position',[50 50 1300 500],'Visible','off');
sgtitle('DDQN Training Convergence (Step 2)','FontSize',13,'FontWeight','bold');
ex=1:EPISODES;

subplot(1,4,1);
plot(ex,sm(L_rew,60),'b-','LineWidth',2);
grid on; xlabel('Episode'); ylabel('Reward'); title('(a) Reward');

subplot(1,4,2);
vl=L_loss; vl(vl==0)=NaN;
semilogy(ex,sm(vl,60),'r-','LineWidth',2);
grid on; xlabel('Episode'); ylabel('Loss(log)'); title('(b) TD Loss');

subplot(1,4,3);
plot(ex,sm(L_thr,60),'g-','LineWidth',2);
grid on; xlabel('Episode'); ylabel('Mbps'); title('(c) Throughput');

subplot(1,4,4);
if any(L_Qon~=0)
    vQon=sm(L_Qon,60); vQt=sm(L_Qt,60);
    vQon(vQon==0)=NaN; vQt(vQt==0)=NaN;
    plot(ex,vQon,'b-','LineWidth',2); hold on;
    plot(ex,vQt,'r--','LineWidth',2);
    legend({'Q_{online}','Q_{target}'},'Location','best','FontSize',8);
    title('(d) DDQN Q-values');
else
    plot(ex,sm(L_eps,60),'k-','LineWidth',2);
    title('(d) Epsilon decay');
end
grid on; xlabel('Episode'); ylabel('Value');

exportgraphics(f11,'Fig8_training_convergence.png','Resolution',DPI); close(f11);
fprintf('  Saved : Fig8_training_convergence.png\n\n');

fprintf('  All 8 figures generated.\n\n');

%% ---- Summary table -------------------------------------------------
fprintf('=================================================================\n');
fprintf('  COMPLETE RESULTS  (N=%d test slots, U=%d)\n',N_test,U);
fprintf('=================================================================\n');
fprintf('  %-30s %-12s %-12s %-12s\n','Metric',SCHED{1},'RR','PF');
fprintf('  %s\n',repmat('-',1,68));
fprintf('  %-30s %-12.2f %-12.2f %-12.2f\n','Throughput (Mbps)',thr_m);
fprintf("  %-30s %-12.4f %-12.4f %-12.4f\n","Jain's Fairness Index",jfi_m);
fprintf('  %-30s %-12.2f %-12.2f %-12.2f\n','Latency (ms)',lat_m);
fprintf('  %-30s %-12.6f %-12.6f %-12.6f\n','BER (packet-aware BPSK)',ber_m);
fprintf('  %-30s %-12.4f %-12.4f %-12.4f\n','PLR (Erlang-B M/M/1/K)',plr_m);
fprintf('  %s\n\n',repmat('-',1,68));
fprintf('  Next: run Step5_ScalingStudy.m\n\n');