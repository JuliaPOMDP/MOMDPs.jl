# Hidden-state beliefs, the checks on what they are built from, and the checks in the policy
# constructor. Expected values are worked out by hand, or come from RockSample.jl.

# p(x) = [0.9, 0.1], p(y = :a | x) = [0.9, 0.2], so p(y) = [0.9*0.9 + 0.1*0.2, ...] = [0.83, 0.17].
# `stateindex_y` puts :b first, unlike `states_y`, and accepts any tuple.
struct TwoHiddenMOMDP <: MOMDP{Int,Symbol,Int,Int} end
MOMDPs.states_x(::TwoHiddenMOMDP) = 1:2
MOMDPs.states_y(::TwoHiddenMOMDP) = [:a, :b]
MOMDPs.stateindex_x(::TwoHiddenMOMDP, x::Int) = x
MOMDPs.stateindex_x(::TwoHiddenMOMDP, s::Tuple) = s[1]
MOMDPs.stateindex_y(::TwoHiddenMOMDP, y::Symbol) = y == :b ? 1 : 2
MOMDPs.stateindex_y(m::TwoHiddenMOMDP, s::Tuple) = stateindex_y(m, s[2])
MOMDPs.initialstate_x(::TwoHiddenMOMDP) = SparseCat([1, 2], [0.9, 0.1])
MOMDPs.initialstate_y(::TwoHiddenMOMDP, x) = SparseCat([:a, :b], x == 1 ? [0.9, 0.1] : [0.2, 0.8])
MOMDPs.transition_x(::TwoHiddenMOMDP, s, a) = Deterministic(s[1])
MOMDPs.transition_y(::TwoHiddenMOMDP, s, a, xp) = Deterministic(s[2])
POMDPs.actions(::TwoHiddenMOMDP) = 1:2
POMDPs.actionindex(::TwoHiddenMOMDP, a::Int) = a
POMDPs.observations(::TwoHiddenMOMDP) = 1:2
POMDPs.obsindex(::TwoHiddenMOMDP, o::Int) = o
# o = 1 has probability 0.75 if y = :a and 0.25 if y = :b
POMDPs.observation(::TwoHiddenMOMDP, a, sp::Tuple{Int,Symbol}) = SparseCat([1, 2], sp[2] == :a ? [0.75, 0.25] : [0.25, 0.75])

@testset "Hidden-state beliefs are distributions over y" begin
    m = TwoHiddenMOMDP(); up = MOMDPDiscreteUpdater(m)
    b = initialize_belief(up, initialstate_y(m, 1))
    @test (pdf(b, :a), pdf(b, :b)) == (0.9, 0.1)
    @test Dict(weighted_iterator(b)) == Dict(:a => 0.9, :b => 0.1)
    @test occursin("0.9", sprint(showdistribution, b))
    @test pdf(uniform_belief_y(m), :a) == pdf(uniform_belief_y(up), :b) == 0.5
    @test_throws ArgumentError pdf(b, (1, :a))

    # Bayes' rule: [0.9 * 0.75, 0.1 * 0.25] = [0.675, 0.025], which normalizes to [27, 1] / 28
    bp = update(up, b, 1, 1, 1, 1)
    @test pdf(bp, :a) ≈ 27 / 28 && pdf(bp, :b) ≈ 1 / 28

    # A belief over the joint state still takes (x, y)
    joint = initialize_belief(DiscreteUpdater(m), initialstate(m))
    @test pdf(joint, (1, :a)) ≈ 0.81 && pdf(joint, (2, :b)) ≈ 0.08

    # Hidden states that are themselves vectors
    rs = create_test_rocksample(:three_by_three)[2]
    b = initialize_belief(MOMDPDiscreteUpdater(rs), SparseCat([SVector(true, false, true), SVector(false, false, true)], [0.25, 0.75]))
    @test pdf(b, SVector(true, false, true)) == 0.25 && pdf(b, SVector(false, false, true)) == 0.75 && pdf(b, SVector(true, true, true)) == 0.0
end

@testset "A joint belief is not accepted as a hidden-state belief" begin
    m = TwoHiddenMOMDP(); rs = create_test_rocksample(:three_by_three)[2]
    for (p, x) in ((m, 1), (rs, rs.init_pos))
        up = MOMDPDiscreteUpdater(p); joint = initialstate(p)
        for b in (joint, initialize_belief(DiscreteUpdater(p), joint), Deterministic(first(support(joint))))
            @test_throws ArgumentError initialize_belief(up, b)
            @test_throws ArgumentError update(up, b, 1, 1, x, x)
        end
    end
    # The marginal over y has to be formed first
    @test initialize_belief(MOMDPDiscreteUpdater(m), SparseCat([:a, :b], [0.83, 0.17])).b == [0.17, 0.83]
end

@testset "MOMDPAlphaVectorPolicy checks its inputs" begin
    m = TwoHiddenMOMDP(); α = [[1.0, 2.0], [10.0, 20.0]]
    message(args...) = try MOMDPAlphaVectorPolicy(m, args...); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

    # Both alpha vectors belong to x = 1, and the second one is best: 0.5 * 10 + 0.5 * 20
    pol = MOMDPAlphaVectorPolicy(m, α, [1, 2], [1, 1])
    @test value(pol, [0.5, 0.5], 1) == 15 && action(pol, [0.5, 0.5], 1) == 2

    for alphas in (α, [1.0 10.0; 2.0 20.0])
        @test occursin("2 alpha vectors, 2 actions, and 1 visible states", message(alphas, [1, 2], [1]))
        @test occursin("2 alpha vectors, 2 actions, and 3 visible states", message(alphas, [1, 2], [1, 1, 2]))
        @test occursin("2 alpha vectors, 1 actions, and 2 visible states", message(alphas, [1], [1, 2]))
        @test occursin("2 alpha vectors, 3 actions, and 2 visible states", message(alphas, [1, 2, 1], [1, 2]))
        @test occursin("3 is not a visible state", message(alphas, [1, 2], [1, 3]))
    end
    @test occursin("alpha vector 2 has length 3", message([[1.0, 2.0], [1.0, 2.0, 3.0]], [1, 2], [1, 2]))
    @test occursin("alpha vector 1 has length 1", message([1.0 2.0], [1, 2], [1, 2]))
end

@testset "The POMDP conversion keeps state-dependent actions" begin
    # Action 1 (sample) is only available on a rock
    pomdp, m = create_test_rocksample(:three_by_three); p = POMDP_of_Discrete_MOMDP(m)
    @test actions(p, (SVector(1, 1), SVector(true, true, true))) == 2:8
    @test actions(p, (SVector(2, 2), SVector(true, true, true))) == 1:8
    @test all(collect(actions(p, (s.pos, s.rocks))) == collect(actions(pomdp, s)) for s in states(pomdp) if !isterminal(pomdp, s))
    # and the full action space is unchanged, as it is for a problem without state-dependent actions
    @test actions(p) == 1:8
    @test actions(POMDP_of_Discrete_MOMDP(TwoHiddenMOMDP()), (1, :a)) == 1:2
end
