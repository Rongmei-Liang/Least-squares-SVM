function [v_out,lambda_max] = power_eig(X, v, eps, max_pow_iter)
for it = 1:max_pow_iter
    v_next = X'*(X*v);
    v_next = v_next / (norm(v_next)+1e-12);
    if norm(v_next-v) < eps
        break;
    end
    v = v_next;
end
v_out = v;
lambda_max = norm(X*v_out)^2;
end
