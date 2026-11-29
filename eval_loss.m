function val = eval_loss(z,loss_type,tau,delta)
switch loss_type
    case 'drsvm'
        val = max(z,0);
    case 'shsvm'
        val = 0.5*max(z,0)^2;
    case 'hhsvm'
        if z >= delta
            val = z-delta/2;
        elseif z>=0
            val = z^2/(2*delta);
        else
            val = 0;
        end
    case 'lesvm'
        if z>=0
            val = tau*z^2;
        else
            val = (1-tau)*z^2;
        end
    case 'pesvm'
        if z>=0
            val = z;
        else
            val = -tau*z;
        end
    case 'hpsvm'
        if z>delta
            val = z-delta/2;
        elseif z>0
            val = (z^2 + tau*(z-delta)^2)/(2*delta);
        elseif z>-delta
            val = tau*z^2/(2*delta);
        else
            val = -tau*(z+delta/2);
        end
    otherwise
        val = 0;
end
end
