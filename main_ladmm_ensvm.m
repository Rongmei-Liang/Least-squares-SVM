clear; clc; close all; rng(0);
%% ========== Load dataset X(feature), Y(label ¡À1) ==========
X = importdata('X.txt');
Y = importdata('Y.txt');
Y = Y(:);
n_all = size(X,1);

%% Z-score standardization
X = zscore(X);

%% ==========Train-test split 80-20==========
c = cvpartition(n_all,'HoldOut',0.20);
X_train = X(c.training,:);
Y_train = Y(c.training);
X_test  = X(c.test,:);
Y_test  = Y(c.test,:);

%% ================= Hyper-parameters =================
loss_type = 'lesvm';   % options: 'drsvm','shsvm','hhsvm','lesvm','pesvm','hpsvm'
lambda1   = 0.05;      % L1 penalty for elastic-net
lambda2   = 0.01;      % L2 penalty for elastic-net
mu        = 0.1;       % augmented lagrangian penalty
tau_loss  = 0.5;       % parameter for pinball / lesvm
delta     = 1.0;       % huber width
tol       = 0.001;     % stop precision
max_iter  = 1000;

%% Run LADMM solver
[beta0, beta, obj_hist, primal_res, dual_res] = ...
    ladmm_ensvm(X_train,Y_train,loss_type,lambda1,lambda2,mu,tau_loss,delta,tol,max_iter);

%% Prediction
f_test  = X_test * beta + beta0;
y_pred_test  = sign(f_test);
y_pred_test(y_pred_test==0) = 1;

%% Evaluate metrics
tp = sum((y_pred_test==1)&(Y_test==1));
tn = sum((y_pred_test==-1)&(Y_test==-1));
fp = sum((y_pred_test==1)&(Y_test==-1));
fn = sum((y_pred_test==-1)&(Y_test==1));

CA_test  = (tp+tn)/(tp+tn+fp+fn)*100;
SE_test  = tp/(tp+fn)*100;
SP_test  = tn/(tn+fp)*100;
MCC_num = tp*tn - fp*fn;
MCC_den = sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));
if MCC_den ~= 0
    MCC_test = MCC_num / MCC_den;
else
    MCC_test = 0;
end

fprintf('\n==== LADMM-EnSVM: loss=%s lambda1=%.3f lambda2=%.3f====\n',loss_type,lambda1,lambda2);
fprintf('Test accuracy = %.2f %% \n',CA_test);
fprintf('Sensitivity SE = %.2f %% \n',SE_test);
fprintf('Specificity SP = %.2f %% \n',SP_test);
fprintf('MCC = %.4f \n',MCC_test);
fprintf('Non-zero features count: %d\n', sum(abs(beta)>1e-6));

%% Plot objective and residual
figure('Color','w');
subplot(2,1,1);
plot(1:length(obj_hist),obj_hist,'b-','LineWidth',1.4);
xlabel('Iteration'); ylabel('Primal objective');
title('LADMM objective curve'); grid on;

subplot(2,1,2);
semilogy(1:length(primal_res),primal_res,'r-','LineWidth',1.2, ...
    'DisplayName','Primal residual'); hold on;
semilogy(1:length(dual_res),dual_res,'g-','LineWidth',1.2, ...
    'DisplayName','Dual residual');
xlabel('Iteration'); ylabel('Residual');
title('LADMM residual'); grid on; legend;
