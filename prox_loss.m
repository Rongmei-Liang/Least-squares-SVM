function ri = prox_loss(a, mu, loss_type, tau, delta, n)
switch loss_type
    case 'drsvm' % hinge loss
        t1 = a-1/(n*mu);
        ri = max(t1, min(0,a));
    case 'shsvm' % squared hinge
        if a >= 0
            ri = (n*mu*a)/(n*mu+1);
        else
            ri = a;
        end
    case 'hhsvm' % huberized hinge
        t1 = a-1/(n*mu);
        t2 = (n*mu*delta*a)/(n*mu*delta+1);
        if a >= delta+1/(n*mu)
            ri = t1;
        elseif a >=0
            ri = t2;
        else
            ri = a;
        end
    case 'lesvm' % least-squares asymmetric
        if a >=0
            ri = (n*mu*a)/(n*mu + 2*tau);
        else
            ri = (n*mu*a)/(n*mu + 2*(1-tau));
        end
    case 'pesvm' % pinball loss
        t1 = a-1/(n*mu);
        t2 = a + tau/(n*mu);
        ri = max(t1, min(0, t2));
    case 'hpsvm' % huberized pinball loss
        inv_nmu = 1/(n*mu);
        t_pos = (n*mu*delta*a)/(n*mu*delta+1);
        t_neg = (n*mu*delta*a)/(n*mu*delta+tau);
        if a > delta + inv_nmu
            ri = a-inv_nmu;
        elseif a>0
            ri = t_pos;
        elseif a <=-delta-tau*inv_nmu
            ri = a + tau*inv_nmu;
        else
            ri = t_neg;
        end
    otherwise
        ri = a;
end
end
