# Checks MOMDP belief updates and action values against an ordinary POMDP that observes (x′, o).
# `JointPOMDP` is built from raw probability arrays, calls nothing in MOMDPs.jl, and is filtered
# with POMDPTools' `DiscreteUpdater`, so it is an independent reference.
struct TableMOMDP{A} <: MOMDP{Int,Int,A,Int}
    Tx::Array{Float64,4}  # [x′, x, y, a]
    Ty::Array{Float64,5}  # [y′, x′, x, y, a]
    O::Array{Float64,6}   # [o, x, y, a, x′, y′]
    R::Array{Float64,3}   # [x, y, a]
    acts::Vector{A}       # acts[i] has actionindex i
    xs::Vector{Int}       # order returned by states_x (index of x is always x)
    ys::Vector{Int}
    aorder::Vector{Int}   # order returned by actions
end
ai(m::TableMOMDP, a) = findfirst(==(a), m.acts)
categorical(p) = SparseCat(1:length(p), p)
MOMDPs.states_x(m::TableMOMDP) = m.xs
MOMDPs.states_y(m::TableMOMDP) = m.ys
MOMDPs.stateindex_x(::TableMOMDP, x::Int) = x
MOMDPs.stateindex_x(::TableMOMDP, s::Tuple) = s[1]
MOMDPs.stateindex_y(::TableMOMDP, y::Int) = y
MOMDPs.stateindex_y(::TableMOMDP, s::Tuple) = s[2]
MOMDPs.transition_x(m::TableMOMDP, s, a) = categorical(m.Tx[:, s[1], s[2], ai(m, a)])
MOMDPs.transition_y(m::TableMOMDP, s, a, xp) = categorical(m.Ty[:, xp, s[1], s[2], ai(m, a)])
POMDPs.observation(m::TableMOMDP, s, a, sp) = categorical(m.O[:, s[1], s[2], ai(m, a), sp[1], sp[2]])
POMDPs.reward(m::TableMOMDP, s, a) = m.R[s[1], s[2], ai(m, a)]
POMDPs.actions(m::TableMOMDP) = m.acts[m.aorder]
POMDPs.actionindex(m::TableMOMDP, a) = ai(m, a)
POMDPs.observations(m::TableMOMDP) = 1:size(m.O, 1)
POMDPs.obsindex(::TableMOMDP, o::Int) = o
POMDPs.discount(::TableMOMDP) = 0.9

struct JointPOMDP <: POMDP{Int,Int,Int}
    T::Array{Float64,3}   # [s′, s, a]
    Z::Array{Float64,4}   # [z, s, a, s′],  z = (x′, o)
    R::Array{Float64,2}
end
POMDPs.states(m::JointPOMDP) = 1:size(m.T, 1)
POMDPs.stateindex(::JointPOMDP, s::Int) = s
POMDPs.transition(m::JointPOMDP, s::Int, a::Int) = categorical(m.T[:, s, a])
POMDPs.observation(m::JointPOMDP, s::Int, a::Int, sp::Int) = categorical(m.Z[:, s, a, sp])

si(m, x, y) = (x - 1) * size(m.Ty, 1) + y
zi(m, xp, o) = (xp - 1) * size(m.O, 1) + o
function JointPOMDP(m::TableMOMDP)
    no, nx, ny, na, _, _ = size(m.O)
    T = zeros(nx * ny, nx * ny, na); Z = zeros(nx * no, nx * ny, na, nx * ny); R = zeros(nx * ny, na)
    for x in 1:nx, y in 1:ny, a in 1:na
        s = si(m, x, y); R[s, a] = m.R[x, y, a]
        for xp in 1:nx, yp in 1:ny
            sp = si(m, xp, yp)
            T[sp, s, a] = m.Tx[xp, x, y, a] * m.Ty[yp, xp, x, y, a]
            for o in 1:no
                Z[zi(m, xp, o), s, a, sp] = m.O[o, x, y, a, xp, yp]
            end
        end
    end
    return JointPOMDP(T, Z, R)
end

function random_dist(rng, dims...; sparse)
    A = rand(rng, dims...) .^ 3
    if sparse
        A .*= rand(rng, dims...) .< 0.5
        for I in CartesianIndices(dims[2:end])
            all(iszero, A[:, I]) && (A[rand(rng, 1:dims[1]), I] = 1.0)
        end
    end
    return A ./ sum(A, dims=1)
end

function random_momdp(rng; nx=3, ny=4, no=3, acts=[1, 2], sparse=false, x_dep_y=true, y_dep_xp=true, shuffled=false)
    na = length(acts)
    Tx = random_dist(rng, nx, nx, ny, na; sparse)
    Ty = random_dist(rng, ny, nx, nx, ny, na; sparse)
    x_dep_y || (Tx .= Tx[:, :, 1:1, :])
    y_dep_xp || (Ty .= Ty[:, 1:1, :, :, :])
    O = random_dist(rng, no, nx, ny, na, nx, ny; sparse)
    order(n) = shuffled ? collect(n:-1:1) : collect(1:n)
    return TableMOMDP(Tx, Ty, O, randn(rng, nx, ny, na), acts, order(nx), order(ny), order(na))
end

joint_belief(m, P, x, by) = (b = zeros(length(states(P))); foreach(y -> b[si(m, x, y)] = by[y], eachindex(by)); DiscreteBelief(P, collect(states(P)), b))
hidden(m, bp, xp) = [bp.b[si(m, xp, y)] for y in 1:size(m.Ty, 1)]
try_update(f) = try f() catch e; e isa ErrorException ? nothing : rethrow() end

const EQUIV_CASES = (
    "general" => (;), "sparse" => (; sparse=true), "x′ independent of y" => (; x_dep_y=false),
    "y′ independent of x′" => (; y_dep_xp=false), "symbol actions" => (; acts=[:left, :right, :stay]),
    "shuffled spaces" => (; shuffled=true, acts=[10, 20, 30]), "single x" => (; nx=1), "single y" => (; ny=1),
)

@testset "POMDP equivalence" begin
    @testset "two-state example by hand" begin
        # y is fixed, x′ = y, and o is uninformative, so seeing x′ reveals y exactly
        Tx = zeros(2, 2, 2, 1); Ty = zeros(2, 2, 2, 2, 1)
        for y in 1:2; Tx[y, :, y, 1] .= 1; Ty[y, :, :, y, 1] .= 1; end
        m = TableMOMDP(Tx, Ty, ones(1, 2, 2, 1, 2, 2), zeros(2, 2, 1), [1], [1, 2], [1, 2], [1])
        up = MOMDPDiscreteUpdater(m)
        @test update(up, uniform_belief_y(m), 1, 1, 1, 1).b == [1.0, 0.0]
        @test update(up, uniform_belief_y(m), 1, 1, 1, 2).b == [0.0, 1.0]
        # the observed x′ is impossible under this belief
        @test_throws ErrorException update(up, SparseCat([1], [1.0]), 1, 1, 1, 2)
    end

    @testset "$name" for (name, kw) in EQUIV_CASES
        rng = MersenneTwister(1)
        for _ in 1:5
            m = random_momdp(rng; kw...); P = JointPOMDP(m)
            up, ref = MOMDPDiscreteUpdater(m), DiscreteUpdater(P)
            nx, ny, na, no = size(m.R)..., size(m.O, 1)

            # every single-step update, from random beliefs with some zero entries
            ok = true; impossible = 0
            for x in 1:nx, a in 1:na, xp in 1:nx, o in 1:no
                by = rand(rng, ny) .* (rand(rng, ny) .< 0.7); by[rand(rng, 1:ny)] += 0.1; by ./= sum(by)
                new = try_update(() -> update(up, DiscreteBelief(m, collect(1:ny), by), m.acts[a], o, x, xp))
                old = try_update(() -> update(ref, joint_belief(m, P, x, by), a, zi(m, xp, o)))
                if old === nothing
                    impossible += 1; ok &= new === nothing   # both must reject impossible data
                else
                    ok &= new !== nothing && isapprox(new.b, hidden(m, old, xp); atol=1e-12)
                end
            end
            @test ok

            # filtering along a simulated trajectory
            x, y = 1, rand(rng, 1:ny); b = uniform_belief_y(m); B = joint_belief(m, P, x, b.b); ok = true
            for _ in 1:30
                a = rand(rng, 1:na)
                xp = rand(rng, transition_x(m, (x, y), m.acts[a])); yp = rand(rng, transition_y(m, (x, y), m.acts[a], xp))
                o = rand(rng, observation(m, (x, y), m.acts[a], (xp, yp)))
                b = update(up, b, m.acts[a], o, x, xp); B = update(ref, B, a, zi(m, xp, o))
                ok &= isapprox(b.b, hidden(m, B, xp); atol=1e-10); x, y = xp, yp
            end
            @test ok

            # action values = one-step lookahead in the joint POMDP
            alphas = [[randn(rng, ny) for _ in 1:4] for _ in 1:nx]
            pol = MOMDPAlphaVectorPolicy(m, nx, ny, alphas, [rand(rng, m.acts, 4) for _ in 1:nx])
            by = rand(rng, ny); by ./= sum(by); ok = true
            for x in 1:nx
                s0 = joint_belief(m, P, x, by).b
                q = map(1:na) do a
                    r = sum(s0 .* P.R[:, a])
                    for xp in 1:nx, o in 1:no
                        w = [sum(s0[s] * P.T[sp, s, a] * P.Z[zi(m, xp, o), s, a, sp] for s in eachindex(s0)) for sp in (si(m, xp, yp) for yp in 1:ny)]
                        r += 0.9 * maximum(dot(w, α) for α in alphas[xp])
                    end
                    r
                end
                ok &= isapprox(actionvalues(pol, DiscreteBelief(m, collect(1:ny), by), x), q; atol=1e-10)
            end
            @test ok
        end
    end

    @testset "Monte Carlo" begin
        # no Bayes rule here: simulate y → (x′, o, y′) and count
        rng = MersenneTwister(7); m = random_momdp(rng; nx=2, ny=3, no=2); by = [0.5, 0.3, 0.2]; N = 200_000
        counts = zeros(3, 2, 2)
        for _ in 1:N
            y = rand(rng, categorical(by)); xp = rand(rng, transition_x(m, (1, y), 1)); yp = rand(rng, transition_y(m, (1, y), 1, xp))
            counts[yp, xp, rand(rng, observation(m, (1, y), 1, (xp, yp)))] += 1
        end
        for xp in 1:2, o in 1:2
            n = sum(counts[:, xp, o]); n < 1000 && continue
            b = update(MOMDPDiscreteUpdater(m), DiscreteBelief(m, [1, 2, 3], by), 1, o, 1, xp).b
            @test all(abs.(counts[:, xp, o] ./ n .- b) .<= 5 .* sqrt.(b .* (1 .- b) ./ n) .+ 1e-9)
        end
    end

    @testset "policy with states_x out of index order" begin
        m = random_momdp(MersenneTwister(3); shuffled=true)
        pol = MOMDPAlphaVectorPolicy(m, [fill(10.0 * x, 4) for x in 1:3], [m.acts[1] for _ in 1:3], [1, 2, 3])
        @test [value(pol, SparseCat([(x, 1)], [1.0]), x) for x in 1:3] == [10.0, 20.0, 30.0]
    end
end
