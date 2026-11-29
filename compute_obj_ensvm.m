function fval = compute_obj_ensvm(Xbar,Y,beta,beta0,r,loss_type,lambda1,lambda2,tau,delta,n)
loss_sum = 0;
for i =1:n
    loss_sum = loss_sum + eval_loss(r(i),loss_type,tau,delta);
end
loss_avg = loss_sum / n;
reg_l1 = lambda1 * norm(beta,1);
reg_l2 = 0.5*lambda2*norm(beta)^2;
fval = loss_avg + reg_l1 + reg_l2;
end
