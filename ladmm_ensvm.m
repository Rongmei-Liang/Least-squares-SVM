function [beta0, beta, obj_history, primal_res_hist, dual_res_hist] = ...
    ladmm_ensvm(X,Y,loss_type,lambda1,lambda2,mu,tau_loss,delta,tol,max_iter)
[n,p] = size(X);
Ydiag = diag(Y);
Xbar  = Ydiag * X;   % \bar X = Y X

%% initialize
beta  = zeros(p,1);
beta0 = 0;
r     = zeros(n,1);
d     = zeros(n,1);

obj_history = [];
primal_res_hist = [];
dual_res_hist = [];

c1 = 10; c2 = 2; % adaptive mu parameters

for k = 1 : max_iter
    beta_old  = beta;
    beta0_old = beta0;
    r_old     = r;
    d_old     = d;

    %% ========= Step1: update beta0, beta (linearized ADMM) =========
    A1 = [Y, Xbar];   % n ¡Á (p+1)
    beta_tilde_k = [beta0; beta]; % (p+1 ¡Á 1)

    part1 = sqrt(mu)*(ones(n,1)+d/mu - r);   % n ¡Á1
    part2 = zeros(p+1,1);
    yk = [part1; part2];

    Xtilde = [sqrt(mu).*A1; sqrt(lambda2).*eye(p+1)]; % (n+p+1) ¡Á (p+1)

    grad_term = Xtilde'*( Xtilde*beta_tilde_k - yk );

    v0 = rand(size(Xtilde,2),1);
    [~,rho_max] = power_eig(Xtilde, v0, 1e-3,30);
    eta = max(0.76*rho_max+0.05,1e-4);

    beta0_new = beta_tilde_k(1) - grad_term(1)/eta;
    beta_new = zeros(p,1);
    for j = 1:p
        tmp = beta_tilde_k(j+1) - grad_term(j+1)/eta;
        beta_new(j) = sign(tmp)*max( abs(tmp)-lambda1/eta, 0 );
    end

    %% ========= Step2: update r_i: prox operator for each sample =========
    rhs_vec = ones(n,1) - Xbar*beta_new - Y.*beta0_new + d/mu;
    r_new = zeros(n,1);
    for i = 1:n
        a_i = rhs_vec(i);
        r_new(i) = prox_loss(a_i, mu, loss_type, tau_loss, delta, n);
    end

    %% ========= Step3: update dual variable d =========
    residual_eq = r_new - ones(n,1) + Xbar*beta_new + Y.*beta0_new;
    d_new = d - mu .* residual_eq;

    %% ========= adaptive mu update =========
    term1 = mu * A1'*(r_old-r_new);
    term2 = A1*[beta0_new;beta_new] + r_new-ones(n,1);
    if c1*norm(term1) < norm(term2)
        mu = mu * c2;
    elseif norm(term1) > c1*norm(term2)
        mu = mu / c2;
    end

    %% ========= compute residual for stopping criterion =========
    primal_res = norm( A1*[beta0_new;beta_new] + r_new-ones(n,1) );
    dual_res   = mu * norm( A1'*(r_old-r_new) );
    primal_res_hist(end+1) = primal_res;
    dual_res_hist(end+1)   = dual_res;

    fval = compute_obj_ensvm(Xbar,Y,beta_new,beta0_new,r_new,loss_type,lambda1,lambda2,tau_loss,delta,n);
    obj_history(end+1)=fval;

    beta0 = beta0_new;
    beta  = beta_new;
    r     = r_new;
    d     = d_new;

    if(mod(k,5)==0)
        fprintf('iter=%d obj=%.6f, primal_res=%.4e, dual_res=%.4e\n',...
            k,fval,primal_res,dual_res);
    end

    eps1 = tol; eps2 = tol;
    termA = sqrt(n)*eps1 + eps2*max([norm(A1*[beta0;beta]),norm(r),sqrt(n)]);
    cond1 = primal_res <= termA;
    termB = sqrt(p+1)*eps1 + eps2*norm(A1'*d);
    cond2 = dual_res <= termB;
    if( cond1 && cond2 )
        fprintf('LADMM converged iter=%d\n',k);
        break;
    end
end
end
