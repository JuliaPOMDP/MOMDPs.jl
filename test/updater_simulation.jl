# Checks simulations that use `MOMDPDiscreteUpdater`. The references are the raw-array `JointPOMDP`
# from pomdp_equivalence.jl, `exact_return`, hand calculations, and the joint-state updater.

@testset "Simulate with MOMDPDiscreteUpdater" begin
    @testset "beliefs and actions match the equivalent POMDP: $name" for (name, kw) in EQUIV_CASES
        rng = MersenneTwister(6); beliefs_ok = actions_ok = same_run = true
        for trial in 1:4
            m = random_momdp(rng; kw...); P = JointPOMDP(m); nx, ny, na = size(m.R)
            alphas = [[randn(rng, ny) for _ in 1:4] for _ in 1:nx]; acts = [rand(rng, 1:na, 4) for _ in 1:nx]
            pol = MOMDPAlphaVectorPolicy(m, nx, ny, alphas, [m.acts[a] for a in acts])
            x0 = rand(rng, 1:nx); s0 = (x0, rand(rng, initialstate_y(m, x0))); B = joint_belief(m, P, x0, y0_probs(m, x0))
            run(up) = simulate(HistoryRecorder(rng=MersenneTwister(trial), max_steps=15), m, pol, up, initialstate(m), s0)
            hist = run(MOMDPDiscreteUpdater(m))
            for (b, a, o, sp) in eachstep(hist, "(b,a,o,sp)")
                beliefs_ok &= all(isapprox(pdf(b, (x, y)), B.b[si(m, x, y)]; atol=1e-9) for x in 1:nx, y in 1:ny)
                actions_ok &= a == m.acts[reference_action(m, alphas, acts, B.b)]
                B = update(DiscreteUpdater(P), B, ai(m, a), zi(m, sp[1], last(o)))
            end
            # and with the same seed, the run is the same as with the default updater
            same_run &= length(hist) == 15 && collect(eachstep(hist, "(s,a,r,sp,o)")) == collect(eachstep(run(updater(pol)), "(s,a,r,sp,o)"))
        end
        @test beliefs_ok
        @test actions_ok
        @test same_run
    end

    @testset "every simulator, by hand: x′ reveals y" begin
        # As in policy_interface.jl: x′ = y and the best action is y. The policy guesses 1, then knows y.
        Tx = zeros(2, 2, 2, 2); Ty = zeros(2, 2, 2, 2, 2)
        for y in 1:2; Tx[y, :, y, :] .= 1; Ty[y, :, :, y, :] .= 1; end
        m = TableMOMDP(Tx, Ty, ones(1, 2, 2, 2, 2, 2), [Float64(a == y) for x in 1:2, y in 1:2, a in 1:2], [1, 2], [1, 2], [1, 2], [1, 2])
        pol = MOMDPAlphaVectorPolicy(m, [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], [1, 2, 1, 2], [1, 1, 2, 2])
        up = MOMDPDiscreteUpdater(m); all_ones = (1 - 0.9^10) / (1 - 0.9)
        # p(y = 1) is 0.6 given x = 1, and x = 2 has to be ignored
        b0 = SparseCat([(1, 1), (1, 2), (2, 2)], [0.3, 0.2, 0.5])
        for y in 1:2, b in (b0, initialize_belief(DiscreteUpdater(m), b0), initialize_belief(up, SparseCat([1, 2], [0.6, 0.4]), 1))
            args = (m, pol, up, b, (1, y)); correct = all_ones - (y == 2)
            @test simulate(RolloutSimulator(max_steps=10), args...) ≈ correct
            hist = simulate(HistoryRecorder(max_steps=10), args...)
            @test discounted_reward(hist) ≈ correct
            @test pdf(first(belief_hist(hist)), (1, 1)) ≈ 0.6
            @test sum(0.9^(t - 1) * r for (t, r) in enumerate(stepthrough(args..., "r", max_steps=10))) ≈ correct
            @test only(run([Sim(m, pol, up, b, (1, y), max_steps=10)])[!, :reward]) ≈ correct
        end
        # y is certain after one step
        b = update(up, initialize_belief(up, SparseCat([1, 2], [0.6, 0.4]), 1), 1, (2, 1))
        @test b.x == 2 && b.b.b == [0.0, 1.0]
        # With y = 2 the first guess is wrong and the second is correct.
        display_sim = DisplaySimulator(display=TextDisplay(devnull), max_steps=2)
        @test simulate(display_sim, m, pol, up, b0, (1, 2)) ≈ 0.9
    end

    @testset "average return matches the exact expected return" begin
        rng = MersenneTwister(7); m = random_momdp(rng; nx=2, ny=3, no=2); P = JointPOMDP(m)
        alphas = [[randn(rng, 3) for _ in 1:4] for _ in 1:2]; acts = [[1, 2, 1, 2] for _ in 1:2]
        pol = MOMDPAlphaVectorPolicy(m, 2, 3, alphas, acts)
        exact = sum(0.5 * exact_return(m, P, alphas, acts, joint_belief(m, P, x, y0_probs(m, x)).b, 5) for x in 1:2)
        r = [simulate(RolloutSimulator(rng=MersenneTwister(i), max_steps=5), m, pol, MOMDPDiscreteUpdater(m)) for i in 1:4000]
        @test abs(sum(r) / 4000 - exact) < 5 * sqrt(sum(abs2, r .- sum(r) / 4000) / 4000^2)
    end

    @testset "Only nonterminal states can produce another step" begin
        # x moves to 2 and stays there. Only (2, 1) is terminal.
        base = visible_moves(reshape([2, 2], 2, 1), 2)
        m = OutcomeMOMDP{:sa}(base, [false false; true false], ones(2, 2, 1, 2, 2, 1))
        pol = MOMDPAlphaVectorPolicy(m, [[1.0, 1.0], [0.0, 1.0]], [1, 1], [1, 2])
        for up in (MOMDPDiscreteUpdater(m), updater(pol))
            hist = simulate(HistoryRecorder(max_steps=2), m, pol, up, initialstate(m), (1, 2))
            @test discounted_reward(hist) ≈ 1.9
            # The first transition can end in either state. Only the second
            # transition rules out y = 1. Earlier beliefs must remain intact.
            _, b1, b2 = belief_hist(hist)
            @test pdf(b1, (2, 1)) == pdf(b1, (2, 2)) == 0.5
            @test pdf(b2, (2, 2)) == 1.0
        end
    end

    @testset "other policies" begin
        # An alpha vector policy for the converted POMDP reads the belief as a distribution over (x, y)
        rng = MersenneTwister(8); m = random_momdp(rng; shuffled=true); p = POMDP_of_Discrete_MOMDP(m)
        pol = AlphaVectorPolicy(p, [randn(rng, 12) for _ in 1:5], [1, 2, 1, 2, 1])
        run(pol, up) = simulate(RolloutSimulator(rng=MersenneTwister(1), max_steps=20), m, pol, up)
        @test run(pol, MOMDPDiscreteUpdater(m)) == run(pol, DiscreteUpdater(p))
        @test run(RandomPolicy(m, rng=MersenneTwister(2)), MOMDPDiscreteUpdater(m)) == run(RandomPolicy(m, rng=MersenneTwister(2)), DiscreteUpdater(p))
    end
end

@testset "MOMDPDiscreteBelief" begin
    m = TwoHiddenMOMDP(); up = MOMDPDiscreteUpdater(m)
    b = initialize_belief(up, initialstate_y(m, 2), 2)   # p(y = :a | x = 2) = 0.2
    @test b isa MOMDPDiscreteBelief && b.x == 2
    @test pdf(b, (2, :a)) == 0.2 && pdf(b, (2, :b)) == 0.8 && pdf(b, (1, :a)) == pdf(b, (1, :b)) == 0.0
    @test Dict(weighted_iterator(b)) == Dict((2, :a) => 0.2, (2, :b) => 0.8)
    @test Set(support(b)) == Set([(2, :a), (2, :b)]) && mode(b) == (2, :b)
    @test count(==((2, :a)), [rand(MersenneTwister(i), b) for i in 1:2000]) / 2000 ≈ 0.2 atol = 0.04
    @test b == initialize_belief(up, initialstate_y(m, 2), 2) && b != initialize_belief(up, initialstate_y(m, 2), 1)
    @test hash(b) == hash(initialize_belief(up, initialstate_y(m, 2), 2))
    @test initialize_belief(up, b) === b

    # stateindex_y puts :b first, so with x = 2: α₁ ⋅ b = 0.8 * 1 + 0.2 * 9 = 2.6, α₂ ⋅ b = 0.8 * 3 = 2.4
    pol = MOMDPAlphaVectorPolicy(m, [[50.0, 50.0], [1.0, 9.0], [3.0, 0.0]], [2, 1, 2], [1, 2, 2])
    @test value(pol, b) ≈ 2.6 && action(pol, b) == 1

    # Q-values take the known x from the belief: match the equivalent POMDP
    t = random_momdp(MersenneTwister(9)); P = JointPOMDP(t); by = [0.1, 0.2, 0.3, 0.4]
    pol_t = MOMDPAlphaVectorPolicy(t, 3, 4, [[t.R[x, :, a] for a in 1:2] for x in 1:3], [[1, 2] for _ in 1:3])
    for x in 1:3
        bt = initialize_belief(MOMDPDiscreteUpdater(t), SparseCat(1:4, by), x)
        @test actionvalues(pol_t, bt) ≈ exact_q(P, joint_belief(t, P, x, by).b, 2)
    end

    # Mistakes are reported
    @test_throws ArgumentError initialize_belief(up, b, 2)
    @test_throws ArgumentError update(up, b, 1, 1)                         # observation without x′
    @test_throws ArgumentError update(up, b, 1, 1, 2, 2)                   # x given twice
    @test_throws ArgumentError initialize_belief(up, initialstate(m), 1)   # joint belief
    pol = MOMDPAlphaVectorPolicy(m, [[1.0, 1.0], [1.0, 1.0]], [1, 1], [1, 2])
    @test_throws ArgumentError simulate(RolloutSimulator(max_steps=1), m, pol, up, Deterministic((1, :a)), (2, :a))   # b₀ rules out x₀
    @test_throws ArgumentError simulate(RolloutSimulator(max_steps=1), m, pol, up, initialstate_y(m, 1), (1, :a))     # b₀ is only over y
end
