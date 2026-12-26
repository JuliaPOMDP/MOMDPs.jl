# Checks policies, simulators, and the POMDP conversion against known-correct answers: either
# solved by hand, or computed by `exact_q`/`exact_return` from the raw arrays of the independent
# `JointPOMDP` in pomdp_equivalence.jl. The reference calculations call nothing in MOMDPs.jl.

# x₀ is uniform, and the distribution of y₀ depends on x₀
y0_probs(m, x) = (w = [1.0 + mod(x * y, 3) for y in 1:size(m.Ty, 1)]; w ./ sum(w))
MOMDPs.initialstate_x(m::TableMOMDP) = categorical(fill(1 / size(m.R, 1), size(m.R, 1)))
MOMDPs.initialstate_y(m::TableMOMDP, x) = categorical(y0_probs(m, x))
# observation(a, sp) form, which SARSOP needs; only meaningful after `obs_from_sp!`
POMDPs.observation(m::TableMOMDP, a, sp::Tuple{Int,Int}) = categorical(m.O[:, 1, 1, ai(m, a), sp[1], sp[2]])
obs_from_sp!(m) = (foreach(I -> m.O[:, I, :, :, :] .= m.O[:, 1, 1, :, :, :], CartesianIndices(size(m.R)[1:2])); m)

# --- reference calculations on raw arrays; w is an unnormalized joint belief ---
reweight(P, w, a, z) = [sum(w[s] * P.T[sp, s, a] * P.Z[z, s, a, sp] for s in eachindex(w)) for sp in eachindex(w)]
nz(P) = size(P.Z, 1)
# Optimal h-step action values by full enumeration of actions and observations
exact_q(P, w, h) = [sum(w .* P.R[:, a]) + (h == 1 ? 0.0 : 0.9 * sum(maximum(exact_q(P, reweight(P, w, a, z), h - 1)) for z in 1:nz(P))) for a in axes(P.R, 2)]
# Best action index under alpha vectors `alphas[x]` when the whole belief is on visible state x
function reference_action(m, alphas, acts, w)
    ny = size(m.Ty, 1); x = findfirst(x -> any(>(0), w[si(m, x, 1):si(m, x, ny)]), 1:size(m.R, 1))
    return acts[x][argmax([dot(w[si(m, x, 1):si(m, x, ny)], α) for α in alphas[x]])]
end
# Exact expected h-step return of the alpha vector policy
function exact_return(m, P, alphas, acts, w, h)
    (h == 0 || sum(w) < 1e-14) && return 0.0
    a = reference_action(m, alphas, acts, w)
    return sum(w .* P.R[:, a]) + 0.9 * sum(exact_return(m, P, alphas, acts, reweight(P, w, a, z), h - 1) for z in 1:nz(P))
end

@testset "Default updater uses the observed x′" begin
    returns(m, pol, seed, h, args...) = (
        simulate(RolloutSimulator(rng=MersenneTwister(seed), max_steps=h), m, pol, args...),
        discounted_reward(simulate(HistoryRecorder(rng=MersenneTwister(seed), max_steps=h), m, pol, args...)),
        sum(0.9^(t - 1) * r for (t, r) in enumerate(stepthrough(m, pol, args..., "r", rng=MersenneTwister(seed), max_steps=h))),
    )
    all_ones = (1 - 0.9^10) / (1 - 0.9)

    @testset "by hand: x′ is a coin flip and the best action is x" begin
        # x is visible, so the policy "take action x" earns 1 on every step
        R = [Float64(a == x) for x in 1:2, y in 1:2, a in 1:2]
        Ty = zeros(2, 2, 2, 2, 2); foreach(y -> Ty[y, :, :, y, :] .= 1, 1:2)
        m = TableMOMDP(fill(0.5, 2, 2, 2, 2), Ty, ones(1, 2, 2, 2, 2, 2), R, [1, 2], [1, 2], [1, 2], [1, 2])
        pol = MOMDPAlphaVectorPolicy(m, [ones(2), ones(2)], [1, 2], [1, 2])
        @test all(all(isapprox.(returns(m, pol, seed, 10), all_ones)) for seed in 1:20)
    end

    @testset "by hand: x′ reveals y" begin
        # x′ = y, o is uninformative, and the best action is y. From a uniform belief the policy
        # guesses 1, then knows y, so it loses exactly the first reward when y = 2.
        Tx = zeros(2, 2, 2, 2); Ty = zeros(2, 2, 2, 2, 2)
        for y in 1:2; Tx[y, :, y, :] .= 1; Ty[y, :, :, y, :] .= 1; end
        R = [Float64(a == y) for x in 1:2, y in 1:2, a in 1:2]
        m = TableMOMDP(Tx, Ty, ones(1, 2, 2, 2, 2, 2), R, [1, 2], [1, 2], [1, 2], [1, 2])
        pol = MOMDPAlphaVectorPolicy(m, [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], [1, 2, 1, 2], [1, 1, 2, 2])
        b0 = SparseCat([(1, 1), (1, 2)], [0.5, 0.5])
        for y in 1:2
            @test all(isapprox.(returns(m, pol, 1, 10, updater(pol), b0, (1, y)), all_ones - (y == 2)))
        end
    end

    @testset "by hand: initial belief is wrong about x" begin
        # Same coin flip problem, but the belief says x = 1 while x is really 2. The first action is
        # wrong, then x′ is observed and the rest are right.
        R = [Float64(a == x) for x in 1:2, y in 1:1, a in 1:2]
        m = TableMOMDP(fill(0.5, 2, 2, 1, 2), ones(1, 2, 2, 1, 2), ones(1, 2, 1, 2, 2, 1), R, [1, 2], [1, 2], [1], [1, 2])
        pol = MOMDPAlphaVectorPolicy(m, [ones(1), ones(1)], [1, 2], [1, 2])
        @test all(isapprox.(returns(m, pol, 1, 10, updater(pol), Deterministic((1, 1)), (2, 1)), all_ones - 1))
    end

    @testset "beliefs and actions match the equivalent POMDP: $name" for (name, kw) in EQUIV_CASES
        rng = MersenneTwister(4); beliefs_ok = actions_ok = true
        for _ in 1:4
            m = random_momdp(rng; kw...); P = JointPOMDP(m); nx, ny, na = size(m.R)
            alphas = [[randn(rng, ny) for _ in 1:4] for _ in 1:nx]; acts = [rand(rng, 1:na, 4) for _ in 1:nx]
            pol = MOMDPAlphaVectorPolicy(m, nx, ny, alphas, [m.acts[a] for a in acts])
            x0 = rand(rng, 1:nx); B = joint_belief(m, P, x0, y0_probs(m, x0))
            hist = simulate(HistoryRecorder(rng=rng, max_steps=15), m, pol, updater(pol), initialstate(m), (x0, rand(rng, initialstate_y(m, x0))))
            for (b, a, o, sp) in eachstep(hist, "(b,a,o,sp)")
                beliefs_ok &= all(isapprox(pdf(b, (x, y)), B.b[si(m, x, y)]; atol=1e-9) for x in 1:nx, y in 1:ny)
                actions_ok &= a == m.acts[reference_action(m, alphas, acts, B.b)]
                B = update(DiscreteUpdater(P), B, ai(m, a), zi(m, sp[1], last(o)))
            end
        end
        @test beliefs_ok
        @test actions_ok
    end

    @testset "average return matches the exact expected return" begin
        rng = MersenneTwister(5); m = random_momdp(rng; nx=2, ny=3, no=2); P = JointPOMDP(m)
        alphas = [[randn(rng, 3) for _ in 1:4] for _ in 1:2]; acts = [[1, 2, 1, 2] for _ in 1:2]
        pol = MOMDPAlphaVectorPolicy(m, 2, 3, alphas, acts)
        exact = sum(0.5 * exact_return(m, P, alphas, acts, joint_belief(m, P, x, y0_probs(m, x)).b, 5) for x in 1:2)
        r = [simulate(RolloutSimulator(rng=MersenneTwister(i), max_steps=5), m, pol) for i in 1:4000]
        @test abs(sum(r) / 4000 - exact) < 5 * sqrt(sum(abs2, r .- sum(r) / 4000) / 4000^2)
    end

    @testset "an observation without x′ is rejected, not misread" begin
        m = random_momdp(MersenneTwister(1)); pol = MOMDPAlphaVectorPolicy(m, [ones(4) for _ in 1:3], [1, 1, 1], 1:3)
        @test_throws ArgumentError update(updater(pol), initialstate(m), 1, 1)
    end
end

# One point-based backup per step, as a solver does it: results are stored by `obsindex` and read
# back in `ordered_observations` order. Returns the optimal h-step value at belief vector w.
function interface_value(p, w, h)
    S, A, O = ordered_states(p), ordered_actions(p), ordered_observations(p)
    function alpha(w, h)
        candidates = map(A) do a
            r = [reward(p, s, a) for s in S]
            h == 1 && return r
            sub = Vector{Vector{Float64}}(undef, length(O))
            for o in O
                wo = [sum(w[i] * pdf(transition(p, s, a), sp) * pdf(observation(p, s, a, sp), o) for (i, s) in enumerate(S)) for sp in S]
                sub[obsindex(p, o)] = alpha(wo, h - 1)
            end
            [r[i] + discount(p) * sum(pdf(transition(p, s, a), sp) * pdf(observation(p, s, a, sp), o) * sub[k][j]
                                      for (j, sp) in enumerate(S), (k, o) in enumerate(O)) for (i, s) in enumerate(S)]
        end
        return candidates[argmax([dot(w, α) for α in candidates])]
    end
    return dot(w, alpha(w, h))
end

# x moves right by one each step and x = 3 is terminal. The reward for a step is the new x.
struct CorridorMOMDP <: MOMDP{Int,Int,Int,Int} end
MOMDPs.states_x(::CorridorMOMDP) = 1:3
MOMDPs.states_y(::CorridorMOMDP) = 1:1
MOMDPs.stateindex_x(::CorridorMOMDP, s) = first(s)
MOMDPs.stateindex_y(::CorridorMOMDP, s) = last(s)
MOMDPs.initialstate_x(::CorridorMOMDP) = Deterministic(1)
MOMDPs.initialstate_y(::CorridorMOMDP, x) = Deterministic(1)
MOMDPs.transition_x(::CorridorMOMDP, s, a) = Deterministic(s[1] + 1)
MOMDPs.transition_y(::CorridorMOMDP, s, a, xp) = Deterministic(1)
POMDPs.observation(::CorridorMOMDP, a::Int, sp::Tuple{Int,Int}) = Deterministic(1)
POMDPs.reward(::CorridorMOMDP, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}) = Float64(sp[1])
POMDPs.isterminal(::CorridorMOMDP, s::Tuple{Int,Int}) = s[1] == 3
POMDPs.discount(::CorridorMOMDP) = 0.9

struct RepeatedMOMDP <: MOMDP{Int,Int,Int,Int} end
MOMDPs.transition_x(::RepeatedMOMDP, s, a) = Deterministic(1)
MOMDPs.transition_y(::RepeatedMOMDP, s, a, xp) = SparseCat([2, 1, 2], [0.2, 0.5, 0.3])

struct FullRewardMOMDP <: MOMDP{Int,Int,Int,Int} end
MOMDPs.transition_x(::FullRewardMOMDP, s, a) = Deterministic(1)
POMDPs.observation(::FullRewardMOMDP, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}) = Deterministic(s[2])
POMDPs.reward(::FullRewardMOMDP, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}, o::Int) = 100.0 * sp[2] + o

@testset "POMDP conversion" begin
    @testset "observation interface: $name" for (name, kw) in EQUIV_CASES
        m = random_momdp(MersenneTwister(2); kw...); p = POMDP_of_Discrete_MOMDP(m)
        @test obstype(p) == Tuple{Int,Int}
        if !get(kw, :shuffled, false)   # spaces are listed in index order, with x varying fastest
            @test [obsindex(p, o) for o in observations(p)] == 1:length(observations(p))
            @test [stateindex(p, s) for s in states(p)] == 1:length(states(p))
        end
        @test [obsindex(p, o) for o in ordered_observations(p)] == 1:length(observations(p))
        @test sort(vec(observations(p))) == vec([(x, o) for o in 1:size(m.O, 1), x in 1:size(m.R, 1)])
    end

    @testset "a solver using obsindex gets the exact optimal value" begin
        for seed in 1:4
            m = random_momdp(MersenneTwister(seed); nx=2, ny=2, no=3); p = POMDP_of_Discrete_MOMDP(m); P = JointPOMDP(m)
            w = [pdf(initialstate(m), s) for s in ordered_states(p)]
            wref = vcat([0.5 .* y0_probs(m, x) for x in 1:2]...)
            @test interface_value(p, w, 3) ≈ maximum(exact_q(P, wref, 3))
        end
    end

    @testset "simulation stops at terminal states and uses reward(s, a, sp)" begin
        m = CorridorMOMDP()
        pol = MOMDPAlphaVectorPolicy(m, [zeros(1) for _ in 1:3], [1, 1, 1], 1:3)
        @test simulate(RolloutSimulator(max_steps=10), m, pol) ≈ 2 + 0.9 * 3
        hist = simulate(HistoryRecorder(max_steps=10), m, pol)
        @test collect(state_hist(hist)) == [(1, 1), (2, 1), (3, 1)]
        @test collect(observation_hist(hist)) == [(2, 1), (3, 1)]   # (x′, o)
    end

    @testset "problems defined only by observation(s, a, sp) and reward(s, a, sp, o)" begin
        p = POMDP_of_Discrete_MOMDP(FullRewardMOMDP())
        @test pdf(observation(p, (1, 2), 1, (3, 4)), (3, 2)) == 1.0
        @test reward(p, (1, 2), 1, (3, 4), (3, 7)) == 407.0
        @test reward(POMDP_of_Discrete_MOMDP(CorridorMOMDP()), (1, 1), 1, (2, 1)) == 2.0
    end

    @testset "repeated outcomes in transition_y add up" begin
        @test pdf(transition(RepeatedMOMDP(), (1, 1), 1), (1, 2)) ≈ 0.5
        @test pdf(transition(RepeatedMOMDP(), (1, 1), 1), (1, 1)) ≈ 0.5
    end
end

@testset "Policy functions with a belief over y" begin
    as_beliefs(m, by) = (
        "DiscreteBelief" => DiscreteBelief(m, collect(1:length(by)), by), "Vector" => by,
        "SparseCat" => SparseCat(reverse(1:length(by)), reverse(by)),
    )
    @testset "by hand" begin
        m = random_momdp(MersenneTwister(5))
        pol = MOMDPAlphaVectorPolicy(m, [fill(10.0 * x, 4) for x in 1:3], [1, 2, 1], [1, 2, 3])  # V(x, b) = 10x
        beliefs = (as_beliefs(m, fill(0.25, 4))..., "Uniform" => POMDPTools.Uniform(1:4), "Deterministic" => Deterministic(2))
        @testset "$name" for (name, b) in beliefs
            @test [value(pol, b, x) for x in 1:3] ≈ [10, 20, 30]
            @test [action(pol, b, x) for x in 1:3] == [1, 2, 1]
            # every x′ and o is worth 10x′ regardless of the belief
            by = MOMDPs.beliefvec_y(m, 4, b)
            q = [sum(by[y] * (m.R[1, y, a] + 0.9 * sum(10xp * m.Tx[xp, 1, y, a] for xp in 1:3)) for y in 1:4) for a in 1:2]
            @test actionvalues(pol, b, 1) ≈ q
        end
        # repeated states in a distribution add up
        @test MOMDPs.beliefvec_y(m, 4, SparseCat([2, 2, 4], [0.2, 0.3, 0.5])) ≈ [0, 0.5, 0, 0.5]
        @test value(pol, SparseCat([(1, 2), (1, 2), (3, 4)], [0.2, 0.3, 0.5])) ≈ 0.5 * 10 + 0.5 * 30
        @test_throws ArgumentError value(pol, initialize_belief(updater(pol), initialstate(m)), 1)

        # alpha vectors and actions are grouped by visible state, in the order given
        pol = MOMDPAlphaVectorPolicy(m, [1.0 5 9; 2 6 10; 3 7 11; 4 8 12], [1, 2, 1], [2, 3, 2])
        @test MOMDPs.alphavectors(pol, 1) == []
        @test MOMDPs.alphavectors(pol, 2) == [[1, 2, 3, 4], [9, 10, 11, 12]]
        @test MOMDPs.alphavectors(pol, 3) == [[5, 6, 7, 8]]
        @test collect(MOMDPs.alphapairs(pol, 2)) == [[1, 2, 3, 4] => 1, [9, 10, 11, 12] => 1]
        @test collect(MOMDPs.alphapairs(pol, 3)) == [[5, 6, 7, 8] => 2]
    end

    @testset "match the equivalent POMDP: $name" for (name, kw) in EQUIV_CASES
        rng = MersenneTwister(6); m = random_momdp(rng; kw...); P = JointPOMDP(m); nx, ny, na = size(m.R)
        # One alpha vector per action holding its immediate reward is the exact 1-step value
        # function, so `value`/`action` are 1-step optimal and `actionvalues` is the exact 2-step Q
        pol = MOMDPAlphaVectorPolicy(m, nx, ny, [[m.R[x, :, a] for a in 1:na] for x in 1:nx], [copy(m.acts) for _ in 1:nx])
        by = rand(rng, ny); by ./= sum(by)
        @testset "$bname" for (bname, b) in as_beliefs(m, by), x in 1:nx
            w = joint_belief(m, P, x, by).b
            @test value(pol, b, x) ≈ maximum(exact_q(P, w, 1))
            @test action(pol, b, x) == m.acts[argmax(exact_q(P, w, 1))]
            @test actionvalues(pol, b, x) ≈ exact_q(P, w, 2)
        end
        # a joint belief spread over x is worth the average over x, since x is observed
        px = rand(rng, nx); px ./= sum(px)
        joint = SparseCat([(x, y) for x in 1:nx for y in 1:ny], [px[x] * by[y] for x in 1:nx for y in 1:ny])
        V = sum(px[x] * maximum(exact_q(P, joint_belief(m, P, x, by).b, 1)) for x in 1:nx)
        @test value(pol, joint) ≈ V
        @test value(pol, initialize_belief(DiscreteUpdater(m), joint)) ≈ V
        @test_throws ArgumentError value(pol, joint, 1)   # would otherwise silently drop x
    end
end

@testset "Initial distribution where y depends on x" begin
    m = obs_from_sp!(random_momdp(MersenneTwister(8)))   # does not define is_initial_distribution_independent
    @test !is_initial_distribution_independent(m)
    text = mktempdir() do dir
        file = joinpath(dir, "model.pomdpx"); SARSOP.POMDPFile(m, file, verbose=false); read(file, String)
    end
    table = match(r"<Var>statey0</Var>.*?</CondProb>|<Var>\w*y0</Var>.*?</CondProb>"s, text).match
    entry(x, y) = match(Regex("<Instance>s$(x-1) s$(y-1)</Instance>\\s*<ProbTable>(.*?)</ProbTable>"), table)
    # what SARSOP reads for p(y₀ | x₀) must be the problem's own distribution
    @test all(entry(x, y) !== nothing && parse(Float64, entry(x, y)[1]) ≈ y0_probs(m, x)[y] for x in 1:3, y in 1:4)
end

struct BadIndexMOMDP <: MOMDP{Int,Int,Int,Int} end
MOMDPs.states_x(::BadIndexMOMDP) = 1:2
MOMDPs.states_y(::BadIndexMOMDP) = 1:2
MOMDPs.stateindex_x(::BadIndexMOMDP, x::Int) = x + 1   # out of bounds for x = 2
MOMDPs.stateindex_y(::BadIndexMOMDP, y::Int) = 1       # no state has index 2

@testset "Mistakes in stateindex_x and stateindex_y are reported" begin
    @test_throws "out of bounds" ordered_states_x(BadIndexMOMDP())
    @test_logs (:warn, r"missing from state_y.*\[2\]") ordered_states_y(BadIndexMOMDP())
end
