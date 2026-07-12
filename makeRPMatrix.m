function RP = makeRPMatrix(D,k,opts)

if ~isfield(opts,'rpDistribution')
    opts.rpDistribution = 'achlioptas';
end

switch lower(opts.rpDistribution)

    case 'gaussian'
        RP = randn(D,k) ./ sqrt(k);

    case 'achlioptas'
        U  = rand(D,k);
        RP = zeros(D,k);

        RP(U < 1/6) =  sqrt(3/k);
        RP(U > 5/6) = -sqrt(3/k);

    otherwise
        error('Unknown RP distribution: %s', opts.rpDistribution);
end
end