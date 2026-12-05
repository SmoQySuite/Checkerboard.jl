using LinearAlgebra
using LatticeUtilities
using Random
using Checkerboard
using Test

# Reference copy of the original O(E²) greedy edge coloring algorithm used by
# `Checkerboard._checkerboard_colors`, kept to verify that the optimized
# implementation produces exactly the same coloring.
function reference_checkerboard_colors(neighbor_table::Matrix{Int})
    Nneighbors = size(neighbor_table,2)
    colors = zeros(Int,Nneighbors)
    color = 0
    nassigned = 0
    while nassigned < Nneighbors
        color += 1
        for edge in 1:Nneighbors
            if colors[edge]==0
                colors[edge] = color
                nassigned   += 1
                for prev_edge in 1:edge-1
                    if colors[prev_edge]==color
                        if ( neighbor_table[1,edge]==neighbor_table[1,prev_edge] ||
                             neighbor_table[2,edge]==neighbor_table[2,prev_edge] ||
                             neighbor_table[1,edge]==neighbor_table[2,prev_edge] ||
                             neighbor_table[2,edge]==neighbor_table[1,prev_edge] )
                            colors[edge] = 0
                            nassigned   -= 1
                            break
                        end
                    end
                end
            end
        end
    end
    return colors
end

# Neighbor table in the sorted order that `checkerboard_decomposition!` passes to
# `Checkerboard._checkerboard_colors`.
function sorted_neighbor_table(neighbor_table::Matrix{Int})
    nt = copy(neighbor_table)
    perm, _ = Checkerboard._sort_neighbor_table!(nt)
    return nt[:,perm]
end

# Random neighbor table with `Nbonds` bonds between `Nsites` sites, without self-bonds.
# Duplicate bonds and bonds listed with the larger site index first are allowed.
function random_neighbor_table(Nsites::Int, Nbonds::Int)
    nt = zeros(Int, 2, Nbonds)
    for n in 1:Nbonds
        i, j = rand(1:Nsites), rand(1:Nsites)
        while j == i
            j = rand(1:Nsites)
        end
        nt[1,n], nt[2,n] = i, j
    end
    return nt
end

# Dense matrix representation of the checkerboard matrix `Γ`, evaluated as `Γ⋅I`.
function dense(Γ::CheckerboardMatrix{T}) where {T}
    Id = Matrix{T}(I, size(Γ)...)
    return mul!(similar(Id), Γ, Id)
end

# Dense matrix representation of the checkerboard color matrix `Γ[c]`, evaluated as `Γ[c]⋅I`.
function dense(Γ::CheckerboardMatrix{T}, c::Int) where {T}
    Id = Matrix{T}(I, size(Γ)...)
    return mul!(similar(Id), Γ, Id, c)
end

# Exact exponentiated hopping matrix exp(-Δτ⋅K) for an `Nsites` site system.
function exact_expnΔτK(neighbor_table::Matrix{Int}, t::AbstractVector, Δτ, Nsites::Int)
    K = zeros(eltype(t), Nsites, Nsites)
    for n in axes(neighbor_table,2)
        i = neighbor_table[1,n]
        j = neighbor_table[2,n]
        K[j,i] += -t[n]
        K[i,j] += -conj(t[n])
    end
    return exp(-Δτ*K)
end

# Apply `f!` in-place to each imaginary-time slice `V[τ,:]` of the vector `v`, viewed as an `L×N` matrix `V`,
# which is the memory layout assumed by the checkerboard multiplication methods that take an `L` argument.
function apply_per_slice(f!, v::AbstractVector, L::Int)
    V = reshape(copy(v), L, :)
    for τ in 1:L
        V[τ,:] = f!(V[τ,:], τ)
    end
    return vec(V)
end

@testset "Checkerboard.jl" begin

    Random.seed!(1234)

    # discretization in imaginary time
    Δτ = 0.1

    # number of imaginary-time slices used when testing time-dependent hoppings
    Lτ = 4

    # construct square lattice neighbor table
    L       = 12 # lattice size
    square  = UnitCell(lattice_vecs = [[1.,0.],[0.,1.]], basis_vecs = [[0.,0.]])
    lattice = Lattice(L = [L,L], periodic = [true,true])
    bond_x  = Bond(orbitals = (1,1), displacement = [1,0])
    bond_y  = Bond(orbitals = (1,1), displacement = [0,1])
    nt      = build_neighbor_table([bond_x,bond_y], square, lattice)
    N       = nsites(square, lattice)

    # random graph with uneven site degrees, duplicate bonds, and possibly unbonded sites
    N_rand  = 30
    nt_rand = random_neighbor_table(N_rand, 80)

    # systems that the checkerboard matrix is tested on
    systems = [
        (name = "real square lattice",    nt = nt,      t = ones(size(nt,2)),                N = N),
        (name = "complex square lattice", nt = nt,      t = randn(ComplexF64, size(nt,2)),   N = N),
        (name = "real random graph",      nt = nt_rand, t = randn(size(nt_rand,2)),          N = N_rand),
    ]

    @testset "$(sys.name)" for sys in systems

        T  = eltype(sys.t)
        Nb = size(sys.nt, 2)
        Γ  = CheckerboardMatrix(sys.nt, sys.t, Δτ, Nsites = sys.N)
        G  = dense(Γ)
        v  = randn(T, sys.N)
        A  = randn(T, sys.N, sys.N)

        @testset "construction" begin

            @test size(Γ) == (sys.N, sys.N)
            @test eltype(Γ) == T

            # no site appears twice within a checkerboard color
            for c in 1:Γ.Ncolors
                @test allunique(vec(Γ.neighbor_table[:, Γ.colors[1,c]:Γ.colors[2,c]]))
            end

            # every bond is assigned to exactly one color
            @test Γ.colors[1,1] == 1
            @test Γ.colors[2,end] == Nb
            @test all(Γ.colors[1,2:end] .== Γ.colors[2,1:end-1] .+ 1)

            # constructor keywords
            @test dense(CheckerboardMatrix(sys.nt, sys.t, Δτ, Nsites = sys.N, inverted = true)) ≈ inv(G)
            @test dense(CheckerboardMatrix(sys.nt, sys.t, Δτ, Nsites = sys.N, transposed = true)) ≈ G'
        end

        @testset "full products" begin

            # checkerboard matrix approximates exp(-Δτ⋅K), with an error that scales as Δτ²,
            # so halving Δτ reduces the error by a factor of approximately four
            function approximation_error(Δτ)
                expnΔτK = exact_expnΔτK(sys.nt, sys.t, Δτ, sys.N)
                Gₓ = dense(CheckerboardMatrix(sys.nt, sys.t, Δτ, Nsites = sys.N))
                return norm(Gₓ - expnΔτK) / norm(expnΔτK)
            end
            err₁ = approximation_error(Δτ)
            err₂ = approximation_error(Δτ/2)
            @test err₁ < 0.05
            @test 3.5 < err₁/err₂ < 4.5

            # inverse and adjoint, and combinations thereof
            @test dense(inv(Γ)) ≈ inv(G)
            @test dense(adjoint(Γ)) ≈ G'
            @test dense(inv(adjoint(Γ))) ≈ inv(G')
            @test dense(adjoint(inv(Γ))) ≈ inv(G')
            @test dense(inv(inv(Γ))) ≈ G
            @test dense(adjoint(adjoint(Γ))) ≈ G

            # round trip
            @test lmul!(inv(Γ), mul!(similar(v), Γ, v)) ≈ v

            # all multiplication and division methods agree with dense linear algebra
            for (Γx, Gx) in ((Γ, G), (inv(Γ), inv(G)), (adjoint(Γ), G'), (inv(adjoint(Γ)), inv(G')))
                @test lmul!(Γx, copy(v)) ≈ Gx * v
                @test lmul!(Γx, copy(A)) ≈ Gx * A
                @test rmul!(copy(A), Γx) ≈ A * Gx
                @test ldiv!(Γx, copy(v)) ≈ Gx \ v
                @test ldiv!(Γx, copy(A)) ≈ Gx \ A
                @test rdiv!(copy(A), Γx) ≈ A / Gx
                @test mul!(similar(v), Γx, v) ≈ Gx * v
                @test mul!(similar(A), Γx, A) ≈ Gx * A
                @test mul!(similar(A), A, Γx) ≈ A * Gx
                @test ldiv!(similar(v), Γx, v) ≈ Gx \ v
                @test ldiv!(similar(A), Γx, A) ≈ Gx \ A
                @test rdiv!(similar(A), A, Γx) ≈ A / Gx
            end
        end

        @testset "single color" begin

            Gc = [dense(Γ, c) for c in 1:Γ.Ncolors]

            # checkerboard matrix is the product Γ = Γ[C]⋯Γ[1] of the color matrices
            @test G ≈ prod(reverse(Gc))

            for c in 1:Γ.Ncolors

                # each color matrix is Hermitian, so its adjoint is itself
                @test Gc[c] ≈ Gc[c]'
                @test dense(adjoint(Γ), c) ≈ Gc[c]
                @test dense(inv(Γ), c) ≈ inv(Gc[c])

                @test lmul!(Γ, copy(v), c) ≈ Gc[c] * v
                @test lmul!(Γ, copy(A), c) ≈ Gc[c] * A
                @test rmul!(copy(A), Γ, c) ≈ A * Gc[c]
                @test ldiv!(Γ, copy(v), c) ≈ Gc[c] \ v
                @test ldiv!(Γ, copy(A), c) ≈ Gc[c] \ A
                @test rdiv!(copy(A), Γ, c) ≈ A / Gc[c]
                @test mul!(similar(v), Γ, v, c) ≈ Gc[c] * v
                @test mul!(similar(A), Γ, A, c) ≈ Gc[c] * A
                @test mul!(similar(A), A, Γ, c) ≈ A * Gc[c]
                @test ldiv!(similar(v), Γ, v, c) ≈ Gc[c] \ v
                @test ldiv!(similar(A), Γ, A, c) ≈ Gc[c] \ A
                @test rdiv!(similar(A), A, Γ, c) ≈ A / Gc[c]
            end
        end

        @testset "checkerboard_matrices and update!" begin

            fresh(t, Δτ) = dense(CheckerboardMatrix(sys.nt, t, Δτ, Nsites = sys.N))

            # one checkerboard matrix per column of time-dependent hoppings
            tτ = randn(T, Nb, Lτ)
            Γs = checkerboard_matrices(sys.nt, tτ, Δτ, Nsites = sys.N)
            @test length(Γs) == Lτ
            for l in 1:Lτ
                @test dense(Γs[l]) ≈ fresh(tτ[:,l], Δτ)
            end

            # checkerboard matrices do not share hopping data
            G₂ = dense(Γs[2])
            update!(Γs[1], randn(T, Nb), Δτ)
            @test dense(Γs[2]) == G₂

            # update a vector of checkerboard matrices
            tτ′ = randn(T, Nb, Lτ)
            update!(Γs, tτ′, Δτ)
            for l in 1:Lτ
                @test dense(Γs[l]) ≈ fresh(tτ′[:,l], Δτ)
            end

            # update a single checkerboard matrix; its adjoint and inverse share its data and stay consistent
            Γ′  = CheckerboardMatrix(sys.nt, sys.t, Δτ, Nsites = sys.N)
            Γ′ᵀ = adjoint(Γ′)
            Γ′⁻¹ = inv(Γ′)
            t′  = randn(T, Nb)
            update!(Γ′, t′, Δτ)
            G′  = fresh(t′, Δτ)
            @test dense(Γ′) ≈ G′
            @test dense(Γ′ᵀ) ≈ G′'
            @test dense(Γ′⁻¹) ≈ inv(G′)

            # update with a new Δτ
            update!(Γ′, t′, 2Δτ)
            @test dense(Γ′) ≈ fresh(t′, 2Δτ)

            # keyword argument form
            t″ = randn(T, Nb)
            update!(Γ′; t = t″, Δτ = Δτ)
            @test dense(Γ′) ≈ fresh(t″, Δτ)

            # new_matrix = true copies the hopping data
            Γ‴ = CheckerboardMatrix(Γ′, new_matrix = true)
            update!(Γ′, t′, Δτ)
            @test dense(Γ‴) ≈ fresh(t″, Δτ)
        end

        @testset "L kernels" begin

            (; neighbor_table, coshΔτt, sinhΔτt, colors) = Γ

            # time-dependent hoppings, with coefficients stored as Lτ×Nneighbors matrices
            Γs = checkerboard_matrices(sys.nt, randn(T, Nb, Lτ), Δτ, Nsites = sys.N)
            Cτ = permutedims(reduce(hcat, [Γₗ.coshΔτt for Γₗ in Γs]))
            Sτ = permutedims(reduce(hcat, [Γₗ.sinhΔτt for Γₗ in Γs]))

            vτ = randn(T, sys.N * Lτ)

            for transposed in (false, true), inverted in (false, true)

                Γx  = CheckerboardMatrix(Γ; transposed = transposed, inverted = inverted)
                Γsx = [CheckerboardMatrix(Γₗ; transposed = transposed, inverted = inverted) for Γₗ in Γs]

                # same hoppings for every time slice
                w = copy(vτ)
                checkerboard_lmul!(w, neighbor_table, coshΔτt, sinhΔτt, colors, Lτ,
                                   transposed = transposed, inverted = inverted)
                @test w ≈ apply_per_slice((x, τ) -> lmul!(Γx, x), vτ, Lτ)

                # different hoppings for every time slice
                w = copy(vτ)
                checkerboard_lmul!(w, neighbor_table, Cτ, Sτ, colors, Lτ,
                                   transposed = transposed, inverted = inverted)
                @test w ≈ apply_per_slice((x, τ) -> lmul!(Γsx[τ], x), vτ, Lτ)

                # single color, which only depends on inverted
                transposed && continue
                for c in 1:Γ.Ncolors
                    w = copy(vτ)
                    checkerboard_color_lmul!(w, c, neighbor_table, coshΔτt, sinhΔτt, colors, Lτ, inverted = inverted)
                    @test w ≈ apply_per_slice((x, τ) -> lmul!(Γx, x, c), vτ, Lτ)

                    w = copy(vτ)
                    checkerboard_color_lmul!(w, c, neighbor_table, Cτ, Sτ, colors, Lτ, inverted = inverted)
                    @test w ≈ apply_per_slice((x, τ) -> lmul!(Γsx[τ], x, c), vτ, Lτ)
                end
            end
        end
    end

    # real square lattice checkerboard matrix used by the remaining tests
    t = ones(size(nt,2))
    Γ = CheckerboardMatrix(nt, t, Δτ)

    @testset "transpose" begin

        # transpose is supported for real checkerboard matrices and equals the adjoint
        @test dense(transpose(Γ)) ≈ transpose(dense(Γ))
        @test dense(transpose(inv(Γ))) ≈ transpose(inv(dense(Γ)))

        # transpose of a complex checkerboard matrix throws
        Γc = CheckerboardMatrix(nt, randn(ComplexF64, size(nt,2)), Δτ)
        @test_throws ArgumentError transpose(Γc)
    end

    @testset "Nsites and size" begin

        @test size(Γ) == (N, N)
        @test size(Γ, 1) == size(Γ, 2) == N
        @test size(Γ, 3) == 1

        # Nsites keyword for a lattice whose highest-numbered site has no bonds
        nt_open = [1 2; 2 3] # 4-site system, site 4 unbonded
        Γ_open  = CheckerboardMatrix(nt_open, [1.0, 1.0], Δτ, Nsites = 4)
        @test size(Γ_open) == (4, 4)
        @test size(CheckerboardMatrix(nt_open, [1.0, 1.0], Δτ)) == (3, 3)
        @test_throws ArgumentError CheckerboardMatrix(nt_open, [1.0, 1.0], Δτ, Nsites = 2)
        Γs_open = checkerboard_matrices(nt_open, ones(2, 3), Δτ, Nsites = 4)
        @test all(G -> size(G) == (4, 4), Γs_open)

        # unbonded site is left unchanged by multiplication
        v4 = randn(4)
        w4 = copy(v4)
        lmul!(Γ_open, w4)
        @test w4[4] == v4[4]
    end

    @testset "dimension checks" begin

        # arrays that are too small throw instead of accessing out-of-bounds memory
        @test_throws DimensionMismatch lmul!(Γ, zeros(N-1))
        @test_throws DimensionMismatch lmul!(Γ, zeros(N-1, N))
        @test_throws DimensionMismatch lmul!(Γ, zeros(N-1), 1)
        @test_throws DimensionMismatch ldiv!(Γ, zeros(N-1))
        @test_throws DimensionMismatch ldiv!(Γ, zeros(N-1), 1)
        @test_throws DimensionMismatch rmul!(zeros(N, N-1), Γ)
        @test_throws DimensionMismatch rmul!(zeros(N, N-1), Γ, 1)
        @test_throws DimensionMismatch rdiv!(zeros(N, N-1), Γ)
        @test_throws DimensionMismatch rdiv!(zeros(N, N-1), Γ, 1)
        @test_throws DimensionMismatch mul!(zeros(N-1), Γ, zeros(N-1))
    end

    @testset "return values" begin
        u  = zeros(N)
        v  = randn(N)
        U  = zeros(N, N)
        V  = randn(N, N)
        @test mul!(u, Γ, v) === u
        @test mul!(u, Γ, v, 1) === u
        @test mul!(U, V, Γ) === U
        @test mul!(U, V, Γ, 1) === U
        @test lmul!(Γ, u) === u
        @test lmul!(Γ, u, 1) === u
        @test rmul!(U, Γ) === U
        @test rmul!(U, Γ, 1) === U
        @test ldiv!(Γ, u) === u
        @test ldiv!(Γ, u, 1) === u
        @test ldiv!(u, Γ, v) === u
        @test ldiv!(u, Γ, v, 1) === u
        @test rdiv!(U, Γ) === U
        @test rdiv!(U, Γ, 1) === U
        @test rdiv!(U, V, Γ) === U
        @test rdiv!(U, V, Γ, 1) === U
    end

    @testset "copyto!" begin

        Nb = size(nt,2)

        # copy between matrices sharing a decomposition, as from checkerboard_matrices
        Γs = checkerboard_matrices(nt, randn(Nb, 2), Δτ)
        @test copyto!(Γs[2], Γs[1]) === Γs[2]
        @test dense(Γs[2]) ≈ dense(Γs[1])
        @test Γs[2].coshΔτt !== Γs[1].coshΔτt # values copied, arrays not aliased

        # copy between separately constructed matrices with an equal decomposition
        Γa = CheckerboardMatrix(nt, randn(Nb), Δτ)
        Γb = CheckerboardMatrix(nt, randn(Nb), Δτ)
        copyto!(Γb, Γa)
        @test dense(Γb) ≈ dense(Γa)

        # copy between transposed/inverted matrices with matching flags
        Γc = CheckerboardMatrix(nt, randn(ComplexF64, Nb), Δτ)
        Γd = CheckerboardMatrix(nt, randn(ComplexF64, Nb), Δτ)
        Γd′⁻¹ = inv(adjoint(Γd))
        copyto!(Γd′⁻¹, inv(adjoint(Γc)))
        @test dense(Γd′⁻¹) ≈ inv(adjoint(dense(Γc)))
        @test dense(Γd) ≈ dense(Γc) # Γd shares arrays with Γd′⁻¹

        # real into complex is allowed, complex into real throws even if the values are real
        Γe = CheckerboardMatrix(nt, randn(ComplexF64, Nb), Δτ)
        copyto!(Γe, Γa)
        @test dense(Γe) ≈ dense(Γa)
        Γf = CheckerboardMatrix(nt, randn(Float32, Nb), Δτ)
        copyto!(Γf, Γa)
        @test dense(Γf) ≈ dense(Γa)
        @test_throws ArgumentError copyto!(Γb, Γc)
        @test_throws ArgumentError copyto!(Γb, CheckerboardMatrix(nt, complex(randn(Nb)), Δτ))

        # mismatched flags or decompositions throw
        @test_throws ArgumentError copyto!(Γb, inv(Γa))
        @test_throws ArgumentError copyto!(Γb, adjoint(Γa))
        @test_throws ArgumentError copyto!(Γb, CheckerboardMatrix(nt[[2,1],:], randn(Nb), Δτ))
        @test_throws DimensionMismatch copyto!(Γb, CheckerboardMatrix(nt, randn(Nb), Δτ, Nsites = N+1))
        @test_throws DimensionMismatch copyto!(Γb, CheckerboardMatrix(nt[:,1:end-1], randn(Nb-1), Δτ, Nsites = N))

        # copy is allocation-free
        copy_allocs(a, b) = @allocated copyto!(a, b)
        copy_allocs(Γb, Γa)
        @test copy_allocs(Γb, Γa) == 0

        # dense matrix representation
        A = zeros(N, N)
        @test copyto!(A, Γa) === A
        @test A ≈ dense(Γa)
        Ac = zeros(ComplexF64, N, N)
        copyto!(Ac, inv(adjoint(Γc)))
        @test Ac ≈ inv(adjoint(dense(Γc)))
        copyto!(Ac, Γa) # real checkerboard matrix into complex dense matrix
        @test Ac ≈ dense(Γa)
        @test_throws ArgumentError copyto!(zeros(N, N), Γc)
        @test_throws ArgumentError copyto!(zeros(N, N), CheckerboardMatrix(nt, complex(randn(Nb)), Δτ))
        @test_throws DimensionMismatch copyto!(zeros(N, N+1), Γa)
        @test_throws DimensionMismatch copyto!(zeros(N+1, N+1), Γa)
    end

    @testset "invalid neighbor table" begin
        @test_throws ArgumentError checkerboard_decomposition!([1 2; 2 2])
        @test_throws ArgumentError checkerboard_decomposition!([0 2; 1 3])
        @test_throws ArgumentError checkerboard_decomposition!([1 -1; 2 3])
        @test_throws ArgumentError CheckerboardMatrix([1 2; 2 2], [1.0, 1.0], Δτ)
    end

    @testset "hopping types" begin

        Nb = size(nt,2)

        # constructors convert hopping amplitudes to a floating-point element type
        tᵢ = rand(1:3, Nb)
        Γᵢ = CheckerboardMatrix(nt, tᵢ, Δτ)
        @test Γᵢ isa CheckerboardMatrix{Float64}
        @test dense(Γᵢ) ≈ dense(CheckerboardMatrix(nt, float(tᵢ), Δτ))
        tᵢc = complex.(rand(-2:2, Nb), rand(-2:2, Nb))
        tᵢc[iszero.(tᵢc)] .= 1
        Γᵢc = CheckerboardMatrix(nt, tᵢc, Δτ)
        @test Γᵢc isa CheckerboardMatrix{ComplexF64}
        @test dense(Γᵢc) ≈ dense(CheckerboardMatrix(nt, float(tᵢc), Δτ))
        @test CheckerboardMatrix(nt, ones(Float32, Nb), Δτ) isa CheckerboardMatrix{Float32}
        Γsᵢ = checkerboard_matrices(nt, rand(1:3, Nb, Lτ), Δτ)
        @test Γsᵢ isa Vector{CheckerboardMatrix{Float64}}

        # complex checkerboard matrix from real initial hopping amplitudes
        tᵣ = randn(Nb)
        @test CheckerboardMatrix(nt, complex(tᵣ), Δτ) isa CheckerboardMatrix{ComplexF64}

        # update! converts hopping amplitudes to the element type of the checkerboard matrix
        Γc = CheckerboardMatrix(nt, randn(ComplexF64, Nb), Δτ)
        update!(Γc, tᵣ, Δτ)
        @test dense(Γc) ≈ dense(CheckerboardMatrix(nt, complex(tᵣ), Δτ))

        Γr = CheckerboardMatrix(nt, randn(Nb), Δτ)
        t32 = randn(Float32, Nb)
        update!(Γr, t32, Δτ)
        @test dense(Γr) ≈ dense(CheckerboardMatrix(nt, Float64.(t32), Δτ))
        update!(Γr, tᵢ, Δτ)
        @test dense(Γr) ≈ dense(CheckerboardMatrix(nt, float(tᵢ), Δτ))

        Γsc = checkerboard_matrices(nt, randn(ComplexF64, Nb, Lτ), Δτ)
        tτᵣ = randn(Nb, Lτ)
        update!(Γsc, tτᵣ, Δτ)
        for l in 1:Lτ
            @test dense(Γsc[l]) ≈ dense(CheckerboardMatrix(nt, complex(tτᵣ[:,l]), Δτ))
        end

        # a real checkerboard matrix cannot be updated with complex hopping amplitudes
        @test_throws ArgumentError update!(Γr, randn(ComplexF64, Nb), Δτ)
        @test_throws ArgumentError update!(Γr, complex(tᵣ), Δτ)

        # hopping amplitudes of the wrong length
        @test_throws DimensionMismatch update!(Γr, randn(Nb-1), Δτ)
        @test_throws DimensionMismatch update!(Γr, randn(Nb+1), Δτ)
        @test_throws DimensionMismatch CheckerboardMatrix(nt, randn(Nb+1), Δτ)
    end

    @testset "edge coloring matches reference implementation" begin

        # optimized coloring matches the reference implementation, both on the sorted
        # neighbor table used by checkerboard_decomposition! and on the raw table
        tables = Matrix{Int}[nt, nt[[2,1],:], [1 2; 2 3], [2 3; 1 2]]
        for (Nsites, Nbonds) in ((5, 12), (20, 60), (50, 400), (200, 300))
            for _ in 1:5
                push!(tables, random_neighbor_table(Nsites, Nbonds))
            end
        end
        for table in tables
            @test Checkerboard._checkerboard_colors(table) == reference_checkerboard_colors(table)
            sorted_table = sorted_neighbor_table(table)
            @test Checkerboard._checkerboard_colors(sorted_table) == reference_checkerboard_colors(sorted_table)
        end
    end
end
