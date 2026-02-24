function [w,b,opt_time] = socp_twssvm(Xa,ya,Xb,yb,sigmas_pos,sigmas_neg,C,lev,SHOW_ITER)
try, cvx_clear; catch, end

[Na,n] = size(Xa);
Nb     = size(Xb,1);
dimz   = n+1;
lev_term = (1-lev)/lev;

Hi_pos = [Xa, ones(Na,1)];
W = factor_psd_for_norm(Hi_pos.' * Hi_pos);

Ssum = zeros(n,n);
for i = 1:Na
    Ssum = Ssum + sigmas_pos(:,:,i);
end
Qsig = zeros(n+1,n+1);
Qsig(1:n,1:n) = Ssum;
Vsig = factor_psd_for_norm(Qsig);

Xb_aug = [Xb, ones(Nb,1)];

Lneg = chol_all_onlyL(sigmas_neg);
Lneg_aug = zeros(n, n+1, Nb);
Lneg_aug(:,1:n,:) = Lneg;

cvx_begin
    cvx_solver mosek
    cvx_quiet(false);

    variable z(dimz)
    variable t3  nonnegative
    variable t4  nonnegative
    variable xi3(Nb) nonnegative

    expr_W = W * z;
    norm([2*expr_W; t3-1],2) <= (t3 + 1);

    expr_V = Vsig * z;
    norm([2*expr_V; t4-1],2) <= (t4 + 1);

    margin_lin = Xb_aug * z;

    for j = 1:Nb
        yb(j) * margin_lin(j) >= 1 - xi3(j) + sqrt(lev_term) * norm( Lneg_aug(:,:,j) * z, 2 );
    end

    minimize( t3 + t4 + C*sum(xi3) )
solver_log = evalc('cvx_end');
if SHOW_ITER, fprintf('%s', solver_log); end

opt_time = get_time_mosek_optimizer_strict(solver_log);

z = full(z);
w = z(1:n);
b = z(end);
end