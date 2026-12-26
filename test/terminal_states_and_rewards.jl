# Checks terminal states, every form of `reward`, and visible states without alpha vectors.
# Expected values are solved by hand or computed by `exact_q` from the raw arrays of a `JointPOMDP`
# in which terminal states are absorbing and pay nothing.

# `base` with terminal states. K says which reward method is defined, and it is the only one:
# :sa is reward(s, a), :sp is reward(s, a, sp), and :spo is reward(s, a, sp, o).
struct OutcomeMOMDP{K} <: MOMDP{Int,Int,Int,Int}
    base::TableMOMDP{Int}
    terminal::Matrix{Bool}   # [x, y]
    R::Array{Float64,6}      # [x, y, a, x′, y′, o]; the later dimensions that K does not use are ignored
end
POMDPs.isterminal(m::OutcomeMOMDP, s::Tuple{Int,Int}) = m.terminal[s...]
POMDPs.discount(::OutcomeMOMDP) = 0.9
POMDPs.actions(m::OutcomeMOMDP) = actions(m.base)
POMDPs.actionindex(::OutcomeMOMDP, a::Int) = a
POMDPs.observations(m::OutcomeMOMDP) = observations(m.base)
POMDPs.obsindex(::OutcomeMOMDP, o::Int) = o
MOMDPs.states_x(m::OutcomeMOMDP) = states_x(m.base)
MOMDPs.states_y(m::OutcomeMOMDP) = states_y(m.base)
MOMDPs.stateindex_x(::OutcomeMOMDP, s) = first(s)
MOMDPs.stateindex_y(::OutcomeMOMDP, s) = last(s)
MOMDPs.initialstate_x(::OutcomeMOMDP) = Deterministic(1)
MOMDPs.initialstate_y(m::OutcomeMOMDP, x) = POMDPTools.Uniform(states_y(m))
# Nothing should ask what happens after a terminal state
not_terminal(m, s) = isterminal(m, s) && error("queried the terminal state $s")
MOMDPs.transition_x(m::OutcomeMOMDP, s, a) = (not_terminal(m, s); transition_x(m.base, s, a))
MOMDPs.transition_y(m::OutcomeMOMDP, s, a, xp) = (not_terminal(m, s); transition_y(m.base, s, a, xp))
POMDPs.observation(m::OutcomeMOMDP, a::Int, sp::Tuple{Int,Int}) = observation(m.base, a, sp)
POMDPs.reward(m::OutcomeMOMDP{:sa}, s::Tuple{Int,Int}, a::Int) = m.R[s..., a, 1, 1, 1]
POMDPs.reward(m::OutcomeMOMDP{:sp}, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}) = m.R[s..., a, sp..., 1]
POMDPs.reward(m::OutcomeMOMDP{:spo}, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}, o::Int) = m.R[s..., a, sp..., o]

function JointPOMDP(m::OutcomeMOMDP{K}) where {K}
    P = JointPOMDP(m.base); no, nx, ny, na, _, _ = size(m.base.O)
    for x in 1:nx, y in 1:ny, a in 1:na
        s = si(m.base, x, y)
        if m.terminal[x, y]
            P.R[s, a] = 0
            P.T[:, s, a] .= 0; P.T[s, s, a] = 1
            P.Z[:, s, a, s] .= 0; P.Z[zi(m.base, x, 1), s, a, s] = 1
        else
            P.R[s, a] = sum(P.T[si(m.base, xp, yp), s, a] * m.base.O[o, x, y, a, xp, yp] *
                            (K == :sa ? m.R[x, y, a, 1, 1, 1] : K == :sp ? m.R[x, y, a, xp, yp, 1] : m.R[x, y, a, xp, yp, o])
                            for xp in 1:nx, yp in 1:ny, o in 1:no)
        end
    end
    return P
end

# Deterministic x′ = next[x, a], y never changes, and o is uninformative
function visible_moves(next, ny)
    nx, na = size(next); Tx = zeros(nx, nx, ny, na); Ty = zeros(ny, nx, nx, ny, na)
    for x in 1:nx, a in 1:na; Tx[next[x, a], x, :, a] .= 1; end
    for y in 1:ny; Ty[y, :, :, y, :] .= 1; end
    return TableMOMDP(Tx, Ty, ones(1, nx, ny, na, nx, ny), zeros(nx, ny, na), collect(1:na), collect(1:nx), collect(1:ny), collect(1:na))
end

# x = 3 is terminal. From x = 1, action 1 goes to 2 and action 2 goes to 3; from x = 2 both go to 3.
# Reaching 2 pays 1 and reaching 3 pays 5, so V(2) = 5 and Q(1, ⋅) = [1 + 0.9 * 5, 5] = [5.5, 5].
function detour_momdp()
    R = [Float64(xp == 2 ? 1 : 5) for x in 1:3, y in 1:2, a in 1:2, xp in 1:3, yp in 1:2, o in 1:1]
    return OutcomeMOMDP{:sp}(visible_moves([2 3; 3 3; 3 3], 2), [x == 3 for x in 1:3, y in 1:2], R)
end

@testset "actionvalues with terminal states" begin
    @testset "by hand: every reward is 1 and x goes 1 → 2" begin
        # The terminal entries of the alpha vectors are 100 on purpose. They must never be used.
        base = visible_moves(reshape([2, 2], 2, 1), 2); R = ones(2, 2, 1, 2, 2, 1); b = [0.5, 0.5]
        # all of x = 2 is terminal: only the first reward is collected
        m = OutcomeMOMDP{:sa}(base, [false false; true true], R)
        pol = MOMDPAlphaVectorPolicy(m, [[1.0, 1.0], [100.0, 100.0]], [1, 1], [1, 2])
        @test actionvalues(pol, b, 1) ≈ [1]
        @test actionvalues(pol, b, 2) == [0]
        # only (2, 1) is terminal: 1 if y = 1, and 1/(1 - 0.9) = 10 if y = 2
        m = OutcomeMOMDP{:sa}(base, [false false; true false], R)
        pol = MOMDPAlphaVectorPolicy(m, [[1.0, 10.0], [100.0, 10.0]], [1, 1], [1, 2])
        @test actionvalues(pol, b, 1) ≈ [5.5]
        @test actionvalues(pol, b, 2) ≈ [5]
        @test actionvalues(pol, [1.0, 0.0], 2) == [0]
        @test actionvalues(pol, [0.0, 1.0], 2) ≈ [10]
    end

    @testset "by hand: only reward(s, a, sp) is defined" begin
        pol = MOMDPAlphaVectorPolicy(detour_momdp(), [[5.5, 5.5], [5.0, 5.0], [100.0, 100.0]], [1, 1, 1], 1:3)
        @test actionvalues(pol, [0.5, 0.5], 1) ≈ [5.5, 5]
        @test actionvalues(pol, [0.5, 0.5], 2) ≈ [5, 5]
        @test actionvalues(pol, [0.5, 0.5], 3) == [0, 0]
    end
end

@testset "match the equivalent POMDP: reward form $K" for K in (:sa, :sp, :spo)
    rng = MersenneTwister(9); q_ok = r_ok = true
    for i in 1:12
        base = obs_from_sp!(random_momdp(rng; nx=3, ny=3, no=2, sparse=isodd(i)))
        m = OutcomeMOMDP{K}(base, rand(rng, 3, 3) .< 0.3, randn(rng, 3, 3, 2, 3, 3, 2)); P = JointPOMDP(m)
        # Exact 1-step value function, except for junk in the terminal entries. This makes
        # `actionvalues` the exact 2-step Q.
        alphas = [[[m.terminal[x, y] ? 50 * randn(rng) : P.R[si(base, x, y), a] for y in 1:3] for a in 1:2] for x in 1:3]
        pol = MOMDPAlphaVectorPolicy(m, 3, 3, alphas, [[1, 2] for _ in 1:3])
        by = rand(rng, 3); by ./= sum(by)
        for x in 1:3
            q_ok &= isapprox(actionvalues(pol, by, x), exact_q(P, joint_belief(base, P, x, by).b, 2); atol=1e-9)
        end
        # what a solver reads from the converted problem
        r = StateActionReward(POMDP_of_Discrete_MOMDP(m))
        r_ok &= all(isapprox(r((x, y), a), P.R[si(base, x, y), a]; atol=1e-9) for x in 1:3, y in 1:3, a in 1:2)
    end
    @test q_ok
    @test r_ok
end

# Two reward methods that disagree. `StateActionReward` documents that reward(s, a) is used if defined.
POMDPs.reward(::OutcomeMOMDP{:both}, s::Tuple{Int,Int}, a::Int) = 7.0
POMDPs.reward(::OutcomeMOMDP{:both}, s::Tuple{Int,Int}, a::Int, sp::Tuple{Int,Int}) = -1.0

@testset "reward(s, a) is used if it is defined" begin
    m = OutcomeMOMDP{:both}(visible_moves(ones(Int, 1, 1), 1), falses(1, 1), zeros(1, 1, 1, 1, 1, 1))
    @test actionvalues(MOMDPAlphaVectorPolicy(m, [[0.0]], [1], [1]), [1.0], 1) == [7]
    @test reward(POMDP_of_Discrete_MOMDP(m), (1, 1), 1) == 7
end

@testset "SARSOP solves a converted problem with only reward(s, a, sp)" begin
    p = POMDP_of_Discrete_MOMDP(detour_momdp())
    @test reward(p, (1, 2), 1) == 1.0
    @test reward(p, (1, 2), 2) == 5.0
    @test reward(p, (3, 1), 1) == 0.0   # terminal
    pol = mktempdir() do dir
        solve(SARSOPSolver(precision=1e-4, timeout=10, verbose=false, pomdp_filename=joinpath(dir, "m.pomdpx"),
                           policy_filename=joinpath(dir, "m.policy")), p)
    end
    @test value(pol, initialstate(p)) ≈ 5.5 atol = 1e-3
    @test action(pol, initialstate(p)) == 1
end

@testset "A visible state without alpha vectors" begin
    base = visible_moves(reshape([2, 3, 3], 3, 1), 1); R = ones(3, 1, 1, 3, 1, 1)
    policy(terminal) = MOMDPAlphaVectorPolicy(OutcomeMOMDP{:sa}(base, terminal, R), [[1.9], [1.0]], [1, 1], [1, 2])
    pol = policy(falses(3, 1))   # x = 3 has no alpha vectors
    msg = r"no alpha vectors.*visible state 3"
    @test_throws msg value(pol, [1.0], 3)
    @test_throws msg action(pol, [1.0], 3)
    @test_throws msg value(pol, Deterministic((3, 1)))
    @test_throws msg action(pol, Deterministic((3, 1)))
    @test_throws msg actionvalues(pol, [1.0], 2)   # x′ = 3
    @test actionvalues(pol, [1.0], 1) ≈ [1.9]      # does not reach x = 3
    # none are needed if x = 3 is terminal
    @test actionvalues(policy([false; false; true;;]), [1.0], 2) ≈ [1]
end
