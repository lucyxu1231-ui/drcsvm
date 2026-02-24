function [m,w,b,opt_time] = q_socp_qssvm(Xa,ya,Xb,yb,sigmas_pos,sigmas_neg,C,lev,SHOW_ITER)
try, cvx_clear; catch, end %#ok<TRYNC>

x = [Xa; Xb];
y = [ya; yb];
[N,n] = size(x);

sigmas_all = cat(3,sigmas_pos,sigmas_neg);
if size(sigmas_all,3) ~= N
    error('sigmas_all must be n x n x N aligned with x');
end

dimv     = n*(n+1)/2;
dimz     = dimv + n;
lev_term = (1-lev)/lev;

v  = get_V(n);
Dn = get_Dn(n);

sum_Hi = zeros(dimz, dimz);
Hbig   = zeros(N*n, dimz);
R      = zeros(N, dimz);

Lall = chol_all_onlyL(sigmas_all);

for i = 1:N
    xi = x(i,:).';
    Hi = [kron(eye(n), xi.') * Dn, eye(n)];
    rows = (i-1)*n + (1:n);
    Hbig(rows,:) = Hi;
    sum_Hi = sum_Hi + Hi' * Hi;

    Si     = sigmas_all(:,:,i);
    Sfull  = lev_term * Si + xi*xi.';
    ri_top = 0.5 * v * hvec(Sfull);
    R(i,:) = [ri_top.' , xi.'];
end

W = factor_psd_for_norm(sum_Hi);

cvx_begin
    cvx_solver mosek
    cvx_quiet(false);

    variable z(dimz)
    variable b
    variable t   nonnegative
    variable xi2(N) nonnegative

    expr_W = W * z;
    norm([2*expr_W; t-1], 2) <= (t + 1);

    Hz = reshape(Hbig * z, n, N);

    for i = 1:N
        y(i) * (R(i,:) * z + b) >= 1 - xi2(i) + sqrt(lev_term) * norm( Lall(:,:,i) * Hz(:,i), 2 );
    end

    minimize( t + C*sum(xi2) )
solver_log = evalc('cvx_end');
if SHOW_ITER, fprintf('%s', solver_log); end

opt_time = get_time_mosek_optimizer_strict(solver_log);

z  = full(z);
b  = full(b);
hM = z(1:dimv);
m  = hvec_to_symmetric(hM,n);
w  = z(dimv+1:end);
end