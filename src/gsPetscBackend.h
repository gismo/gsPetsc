/** @file gsPetscBackend.h

    @brief The PETSc back-end of the distributed Galerkin assembler: holds the
    system as a PETSc Mat and Vecs, accepts element contributions pushed from
    several threads, and solves it with a KSP.

    This file is part of the G+Smo library.

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.

    Author(s): Hugo Verhelst
*/

#pragma once

#include <gsCore/gsLinearAlgebra.h>
#include <gsParallel/gsOpenMP.h>

#include <petscksp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace gismo
{

/// @brief The PETSc back-end of the distributed Galerkin assembler: holds the
/// system as a PETSc Mat (AIJ, built by MatSetPreallocationCOO /
/// MatSetValuesCOO) with a right-hand side Vec, and solves it with a KSP
/// configured through the PETSc options database.
///
/// The system is filled through the push contract (setLayout(), pushPattern(),
/// finalizePattern(), push(), pushRhs(), zero(), zeroRhs(), clear(), finalize(),
/// updateGhosts(), setOperator()), documented at
/// gsGalerkinAssembler::initSystem(Backend &, index_t): the assembler describes
/// the distributed numbering once, announces the index blocks of its element
/// matrices, and then pushes element matrices and element vectors, from all
/// OpenMP threads at once. Indices are rank-local; the global ones stay inside
/// the back-end. solve(), norm(), localSolution(), matrix() and rhs() serve the
/// system held. gsSparseBackend is the one-process counterpart. Per back-end
/// here: localSolution() takes a PETSc Vec, the solver is a KSP, and a PETSc
/// error inside solve() aborts every rank instead of returning false (see
/// solve()). This header includes no gsGalerkin header: the layout is a
/// template parameter of setLayout().
///
/// Numbering. Rank r owns the back-end indices
/// <tt>[globalStart, globalStart + nOwned)</tt>, contiguous in rank order,
/// which is PETSc's ownership when the local size of the Mat is \c nOwned.
/// Local rows and columns are local indices, translated here by the \c l2g
/// of the layout. The local order interleaves owned and ghost indices.
///
/// Storage of the push contract. The matrix pattern is a local CSR: per local
/// row (ghost rows are ordinary local rows) the sorted unique local column
/// indices. Memory per stored nonzero: 8 B for the value and 4 B for the local
/// column index, plus 8 B per local row for the row offsets, plus PETSc's own
/// AIJ storage. The right-hand side is a local array of rows.nLocal values.
/// Transient peaks: the pattern lists of pushPattern() (4 B per row and column
/// index of each call, plus two counts, so O(E k) for E calls of k indices);
/// during finalizePattern() additionally the expansion of those blocks into
/// (row, column) pairs, 4 B per pair before duplicates are removed (with more than
/// one thread the compaction briefly holds those pairs and the compacted column
/// array, 4 B per nonzero, at once), while duplicates are removed a mark array of
/// 4 B per local column and thread, freed before the compacted array is
/// allocated, and the COO arrays, 2 * sizeof(PetscInt) per nonzero, freed right
/// after MatSetPreallocationCOO.
///
/// Parallel semantics. The class lives on the communicator handed to the
/// constructor, which is neither duplicated nor owned (PETSc duplicates it
/// internally). Every member documented as collective must be called by every
/// rank of that communicator, in the same order, and outside OpenMP parallel
/// regions; pushPattern(), push() and pushRhs() are the only members meant for
/// parallel regions. A refusal that can differ between ranks is decided by
/// one reduction first, so every rank throws or none does.
/// A PETSc error is fatal on all ranks (MPI_Abort); a KSP that does not
/// converge is not an error, see solve().
///
/// Lifetime. The back-end owns its Mat, Vecs, VecScatter and KSP and destroys
/// them in the destructor, and when the layout is replaced.
/// The handles returned by matrix() and rhs() stay valid until the next
/// setLayout(), clear() (matrix only) or the destruction;
/// finalizePattern() invalidates the matrix handle when the pattern grew.
/// PETSc handles must not be destroyed after PetscFinalize():
/// scope the back-end so that it ends before PetscFinalize(); a back-end that
/// outlives it leaks its handles and writes one warning. The class is neither
/// copyable nor movable.
///
/// Values are handed to PETSc without conversion, so T must be PetscScalar.
template <class T>
class gsPetscBackend
{
    static_assert(std::is_same<T, PetscScalar>::value,
                  "gsPetscBackend<T>: T must be PetscScalar, values are passed to PETSc unconverted.");

public:
    /// @brief An empty back-end on the communicator \a comm: no layout is held.
    ///
    /// Refuses (GISMO_ENSURE) a PETSc that is not initialised and
    /// MPI_COMM_NULL. Not collective.
    explicit gsPetscBackend(MPI_Comm comm)
    : m_comm(comm), m_commSize(1)
    {
        PetscBool inited = PETSC_FALSE;
        PetscInitialized(&inited);
        GISMO_ENSURE(inited == PETSC_TRUE,
                     "gsPetscBackend::gsPetscBackend: PETSc is not initialised; call PetscInitialize() first.");
        GISMO_ENSURE(comm != MPI_COMM_NULL, "gsPetscBackend::gsPetscBackend: the communicator is MPI_COMM_NULL.");
        MPI_Comm_size(m_comm, &m_commSize);
    }

    gsPetscBackend(const gsPetscBackend &) = delete;
    gsPetscBackend & operator=(const gsPetscBackend &) = delete;

    /// @brief Destroys the KSP, VecScatter, Vecs and Mat. After PetscFinalize()
    /// nothing is destroyed and one warning is written.
    ~gsPetscBackend()
    {
        PetscBool finalized = PETSC_FALSE;
        PetscFinalized(&finalized);
        if (finalized == PETSC_TRUE)
        {
            gsWarn << "gsPetscBackend: destroyed after PetscFinalize(); its PETSc objects are leaked.\n";
            return;
        }
        destroyHeld();
    }

    /// @brief The held matrix, owned by the back-end. Its row and column
    /// layout is the contiguous ownership of the layout's rows and columns.
    /// Valid until the next setLayout(), clear(), a finalizePattern() that grew
    /// the pattern, or the destruction. Refuses (GISMO_ENSURE) a call while no
    /// Mat is held: before the first finalizePattern() and after clear() until
    /// the next one.
    ///
    /// The pushed values are handed to PETSc first (finalize()), so the call is
    /// collective, must be made by every rank outside parallel regions, and
    /// costs one reduction when nothing is pending. An in-place change of the
    /// returned Mat (MatScale(), MatShift(), ...) is kept until the matrix values
    /// are handed to PETSc again, which a hand-over (finalize(), solve(), matrix(),
    /// rhs()) does after a push() or zero() on any rank: the values held by the
    /// back-end then overwrite the whole Mat. pushRhs() and zeroRhs() leave it.
    Mat matrix() const
    {
        ensureMat("matrix");
        flush();
        return m_A;
    }

    /// @brief The held right-hand side, owned by the back-end, with the row
    /// layout of matrix(). Valid until the next setLayout() or the destruction.
    /// Refuses (GISMO_ENSURE) a call while no Mat is held: before the first
    /// finalizePattern() and after clear() until the next one. Like matrix(), it
    /// hands the pushed values to PETSc first and is collective. An in-place change
    /// of the returned Vec (VecScale(), VecAXPY(), ...) is kept until the right-hand
    /// side is handed to PETSc again, which a hand-over does after a pushRhs(),
    /// zero(), zeroRhs() or clear() on any rank: the Vec is then rebuilt from the
    /// right-hand side held by the back-end. push() alone leaves it.
    Vec rhs() const
    {
        ensureMat("rhs");
        flush();
        return m_b;
    }

    /// @brief Solves the held system with a KSP. Collective.
    ///
    /// The KSP is created at the first solve() after the Mat was (re)built by
    /// finalizePattern(), and configured by KSPSetFromOptions(): this is the
    /// single read of the KSP and PC options (-ksp_type, -pc_type, ...), so such
    /// options set after that point take effect only at the first solve() after
    /// the next rebuilding finalizePattern(). The Mat options are read once per
    /// rebuild of the Mat, by MatSetFromOptions() before the COO preallocation.
    /// The operator is set again at every call. After new values (pushes after
    /// zero()) PETSc sets the preconditioner up again, because the Mat has
    /// changed; <tt>-ksp_reuse_preconditioner</tt> suppresses this. zeroRhs()
    /// leaves the Mat untouched, so after zeroRhs() followed by right-hand side
    /// pushes only (no push()), the preconditioner is not set up again. The initial
    /// guess is zero. The KSP survives zero() and finalize(); only a
    /// finalizePattern() that grew the pattern, clear(), setLayout() and the
    /// destructor destroy it.
    ///
    /// The pending pushed values are handed to PETSc first (finalize()), after
    /// the refusals below.
    ///
    /// \a xloc is output only, <tt>cols.nLocal</tt> x 1 in local numbering
    /// (owned and ghost entries). Refuses (GISMO_ENSURE) a call while no Mat is
    /// held (before the first finalizePattern() and after clear() until the next
    /// one) and a matrix that is not square or whose owned rows and
    /// columns differ in number (decided collectively). A system without rows
    /// gives a 0 x 1 \a xloc and true.
    ///
    /// @return true iff the KSP converged (<tt>KSPGetConvergedReason() >= 0</tt>),
    /// the same on every rank. A KSP that did not converge gives false, leaves
    /// \a xloc unchanged and throws nothing; for a hard stop pass
    /// <tt>-ksp_error_if_not_converged</tt> (KSPSetErrorIfNotConverged()).
    /// An error raised inside PETSc during the solve is not a false return:
    /// every rank aborts (MPI_Abort); PETSc's own LU on a matrix with a
    /// missing diagonal entry is such a case (exit code 73).
    bool solve(gsMatrix<T> & xloc)
    {
        ensureMat("solve");
        GISMO_ENSURE(m_rowGlobal == m_colGlobal,
                     "gsPetscBackend::solve: the matrix is " << m_rowGlobal << " x " << m_colGlobal
                     << ", not square.");
        decide(m_nRowOwned == m_nColOwned ? std::string() : std::string("the owned rows and columns differ in number"),
               "solve");
        if (m_rowGlobal == 0)
        {
            xloc.setZero(0, 1);
            return true;
        }

        flush();
        if (m_ksp == nullptr)
        {
            PetscCallAbort(m_comm, KSPCreate(m_comm, &m_ksp));
            PetscCallAbort(m_comm, KSPSetOperators(m_ksp, m_A, m_A));
            PetscCallAbort(m_comm, KSPSetFromOptions(m_ksp));
        }
        PetscCallAbort(m_comm, KSPSetOperators(m_ksp, m_A, m_A));
        PetscCallAbort(m_comm, KSPSolve(m_ksp, m_b, m_x));

        KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
        PetscCallAbort(m_comm, KSPGetConvergedReason(m_ksp, &reason));
        // The reason is the same on every rank in practice; reducing it makes the
        // return value identical by construction.
        int ok = (reason >= 0) ? 1 : 0, allOk = 0;
        MPI_Allreduce(&ok, &allOk, 1, MPI_INT, MPI_MIN, m_comm);
        if (!allOk)
            return false;
        gather(m_x, xloc);
        return true;
    }

    /// @brief The 2-norm of the local vector \a v, <tt>cols.nLocal</tt> x 1,
    /// over the owned entries only: every back-end index has one owner, so the
    /// ghost entries are not counted. Collective. Refuses (GISMO_ENSURE) a call
    /// before setLayout() and a vector of the wrong size (decided collectively).
    /// It needs only the layout, not the Mat.
    T norm(const gsMatrix<T> & v) const
    {
        ensureLayout("norm");
        std::string err;
        if (v.rows() != m_nColLocal || v.cols() != 1)
        {
            std::ostringstream os;
            os << "the vector is " << v.rows() << " x " << v.cols() << ", expected " << m_nColLocal << " x 1";
            err = os.str();
        }
        decide(err, "norm");

        PetscReal local = 0, global = 0;
        for (const PetscInt l : m_ownedCols)
            local += static_cast<PetscReal>(v(l, 0) * v(l, 0));
        MPI_Allreduce(&local, &global, 1, MPIU_REAL, MPI_SUM, m_comm);
        return static_cast<T>(std::sqrt(global));
    }

    /// @brief The PETSc vector \a x as a local vector: <tt>cols.nLocal</tt> x 1
    /// in local order, owned and ghost entries. \a x is any Vec with the column
    /// layout of matrix(): the same global size and, on every rank, the same
    /// owned range <tt>[cols.globalStart, cols.globalStart + cols.nOwned)</tt>
    /// (as made by MatCreateVecs() on matrix()). Refuses (GISMO_ENSURE) a call
    /// before setLayout() and a \a x whose global size or
    /// owned range on any rank differs; the refusal is decided collectively, so
    /// it is raised on every rank. Collective.
    gsMatrix<T> localSolution(Vec x) const
    {
        ensureLayout("localSolution");
        PetscInt n = 0, lo = 0, hi = 0;
        PetscCallAbort(m_comm, VecGetSize(x, &n));
        PetscCallAbort(m_comm, VecGetOwnershipRange(x, &lo, &hi));
        std::string err;
        if (n != m_colGlobal || lo != m_colStart || hi != m_colStart + m_nColOwned)
        {
            std::ostringstream os;
            os << "the vector has " << n << " entries with owned range [" << lo << ", " << hi
               << "), expected " << m_colGlobal << " entries with owned range [" << m_colStart
               << ", " << m_colStart + m_nColOwned << ")";
            err = os.str();
        }
        decide(err, "localSolution");
        gsMatrix<T> out;
        gather(x, out);
        return out;
    }

    /// @name Push contract, storage side
    /// @{

    /// @brief Takes over the distributed numbering of a system and prepares an
    /// empty pattern and an empty right-hand side. Collective.
    ///
    /// \a Layout is duck-typed: it must offer \c commSize and, for both
    /// \c rows and \c cols, the members \c nLocal, \c nOwned, \c globalStart,
    /// \c globalSize and \c l2g (a std::vector of 64-bit integers), as
    /// gsSystemLayout does; nothing else is read. The indices of the insertion
    /// members are local: rows in <tt>[0, rows.nLocal)</tt>, columns in
    /// <tt>[0, cols.nLocal)</tt>.
    ///
    /// Everything held is destroyed (Mat, pattern, KSP, Vecs, VecScatter): a new
    /// layout is a full rebuild. The right-hand side Vec and the solution Vec
    /// are created here, the Mat only by the first finalizePattern().
    /// \a numRhs must be 1: the back-end holds one right-hand side.
    ///
    /// Refuses (GISMO_ENSURE): a \a numRhs other than 1; a layout whose \c commSize differs from the size
    /// of the communicator; inconsistent or out-of-range sizes and \c l2g
    /// entries, local sizes that do not fit a 32-bit integer or global sizes that
    /// do not fit PetscInt; ownership that is not contiguous in the rank order
    /// of the communicator. The conditions that can differ between ranks are
    /// decided collectively, and everything is validated before anything is
    /// changed. Cost O(rows.nLocal + cols.nLocal) time and memory plus the
    /// creation of two Vecs and the VecScatter.
    template <class Layout>
    void setLayout(const Layout & layout, index_t numRhs = 1)
    {
        GISMO_ENSURE(numRhs == 1,
                     "gsPetscBackend::setLayout: " << numRhs << " right-hand sides requested, but "
                     "this back-end holds exactly one.");
        // The communicator size is the same on all ranks: the refusal needs no reduction.
        GISMO_ENSURE(layout.commSize == m_commSize,
                     "gsPetscBackend::setLayout: the layout is distributed over a communicator "
                     "of size " << layout.commSize << ", but this back-end lives on one of size "
                     << m_commSize << ".");

        std::string err = checkLayout(layout);
        checkOwnership(layout, err);
        decide(err, "setLayout");

        // Validated: from here on the held state is replaced.
        destroyHeld();
        m_contract = Contract::layout;
        const PetscInt nRowLoc = static_cast<PetscInt>(layout.rows.nLocal);
        const PetscInt nColLoc = static_cast<PetscInt>(layout.cols.nLocal);
        m_nRowLocal = nRowLoc;
        m_nColLocal = nColLoc;
        m_nRowOwned = static_cast<PetscInt>(layout.rows.nOwned);
        m_nColOwned = static_cast<PetscInt>(layout.cols.nOwned);
        m_rowGlobal = static_cast<PetscInt>(layout.rows.globalSize);
        m_colGlobal = static_cast<PetscInt>(layout.cols.globalSize);
        m_rowStart  = static_cast<PetscInt>(layout.rows.globalStart);
        m_colStart  = static_cast<PetscInt>(layout.cols.globalStart);
        m_rowIds.assign(layout.rows.l2g.begin(), layout.rows.l2g.end());
        m_colIds.assign(layout.cols.l2g.begin(), layout.cols.l2g.end());
        m_ownedCols.clear();
        for (PetscInt l = 0; l < nColLoc; ++l)
        {
            const std::int64_t g = layout.cols.l2g[static_cast<std::size_t>(l)];
            if (layout.cols.globalStart <= g && g < layout.cols.globalStart + layout.cols.nOwned)
                m_ownedCols.push_back(l);
        }

        // The Vecs get the ownership a MatCreateVecs() on the later Mat would give.
        PetscCallAbort(m_comm, VecCreateMPI(m_comm, m_nRowOwned, m_rowGlobal, &m_b));
        PetscCallAbort(m_comm, VecCreateMPI(m_comm, m_nColOwned, m_colGlobal, &m_x));

        // A VecScatter and not a ghosted Vec: VecGhost puts the owned block first,
        // but the local order interleaves owned and ghost indices. Scattering
        // with INSERT_VALUES / SCATTER_FORWARD puts entry l2g[l] of a Vec with the
        // column layout at position l, ghosts included.
        {
            IS is = nullptr;
            PetscCallAbort(m_comm, ISCreateGeneral(PETSC_COMM_SELF, nColLoc, m_colIds.data(),
                                                   PETSC_COPY_VALUES, &is));
            PetscCallAbort(m_comm, VecCreateSeq(PETSC_COMM_SELF, nColLoc, &m_xseq));
            PetscCallAbort(m_comm, VecScatterCreate(m_x, is, m_xseq, nullptr, &m_scatter));
            PetscCallAbort(m_comm, ISDestroy(&is));
        }

        m_rhsLoc.assign(static_cast<std::size_t>(nRowLoc), T(0));
        resetPatternLists();
    }

    /// @brief Merges the index blocks announced by pushPattern() into the
    /// pattern, and builds the Mat when the pattern grew. Collective; call
    /// outside parallel regions.
    ///
    /// The new blocks and the pattern already held are merged into a sorted,
    /// duplicate-free local CSR. Whether the pattern grew is agreed on with one
    /// MPI_Allreduce before any PETSc call: if the pattern of any rank grew (or
    /// no Mat exists yet) every rank rebuilds. A pair that is already in the
    /// pattern is not growth, so the call that every assemble() makes after the
    /// first changes nothing and keeps the Mat, the values and the KSP.
    ///
    /// A rebuild keeps the values pushed so far (new entries are zero), destroys
    /// the KSP and the Mat and creates a new Mat with MatSetPreallocationCOO
    /// (the Mat is never preallocated twice), and marks the matrix values pending. The
    /// right-hand side, the solution Vec and the VecScatter are untouched.
    ///
    /// Refuses (GISMO_ENSURE) a call before setLayout(), and a local number of
    /// nonzeros that does not fit PetscCount (decided on every rank by the same
    /// reduction; the announced blocks of that call are dropped). Cost
    /// O(P + Z log U + C t) for P expanded pairs, Z unique ones, U of them in
    /// the longest row, C local columns and t threads, plus
    /// PETSc's COO set-up on a rebuild; the local passes run on the OpenMP
    /// threads when more than one is available, with a result that does not
    /// depend on their number. A call on a rank that holds a pattern and a Mat,
    /// with no block announced since the last call, costs O(number of pattern
    /// lists) locally plus the reduction (plus the rebuild from the held pattern
    /// when another rank grew). Memory: see the class description for the
    /// transient peaks.
    void finalizePattern()
    {
        ensureLayout("finalizePattern");
        GISMO_ASSERT(!omp_in_parallel(), "gsPetscBackend::finalizePattern: called inside a parallel region.");
        const std::size_t nR = static_cast<std::size_t>(m_nRowLocal);
        const bool hadPattern = (m_rowPtr.size() == nR + 1);
        const int nth = omp_get_max_threads();
        const std::ptrdiff_t nRs = static_cast<std::ptrdiff_t>(nR);

        std::vector<const std::vector<std::int32_t> *> streams;
        bool idle = hadPattern && (m_A != nullptr) && m_ovPattern.empty();
        for (const std::vector<std::int32_t> & s : m_thPattern)
        {
            streams.push_back(&s);
            idle = idle && s.empty();
        }
        streams.push_back(&m_ovPattern);
        const std::ptrdiff_t nStreams = static_cast<std::ptrdiff_t>(streams.size());

        // The result does not depend on the thread count: the counts are
        // integer sums, the order in which blocks land in a row is erased by the
        // sort, and the values, the compaction and the COO arrays are functions
        // of the sorted, unique rows only. No floating-point reduction is involved.
        std::vector<std::int32_t> col;
        std::vector<std::int64_t> newPtr;
        std::int64_t w = static_cast<std::int64_t>(m_colLoc.size());
        if (idle)
        {
            resetPatternLists();
        }
        else
        {
            // Expand the blocks into pairs bucketed by row: count, prefix sum, fill.
            std::vector<std::int64_t> ptr(nR + 1, 0);
            if (nth > 1)
            {
                if (hadPattern)
                {
#pragma omp parallel for schedule(static)
                    for (std::ptrdiff_t r = 0; r < nRs; ++r)
                        ptr[static_cast<std::size_t>(r) + 1] = m_rowPtr[static_cast<std::size_t>(r) + 1]
                                                               - m_rowPtr[static_cast<std::size_t>(r)];
                }
#pragma omp parallel for schedule(dynamic, 1)
                for (std::ptrdiff_t si = 0; si < nStreams; ++si)
                {
                    const std::vector<std::int32_t> & s = *streams[static_cast<std::size_t>(si)];
                    for (std::size_t p = 0; p < s.size();)
                    {
                        const std::int32_t nr = s[p], nc = s[p + 1];
                        for (std::int32_t i = 0; i < nr; ++i)
                        {
                            std::int64_t & cnt = ptr[static_cast<std::size_t>(s[p + 2 + i]) + 1];
#pragma omp atomic update
                            cnt += nc;
                        }
                        p += 2 + static_cast<std::size_t>(nr) + static_cast<std::size_t>(nc);
                    }
                }
            }
            else
            {
                if (hadPattern)
                    for (std::size_t r = 0; r < nR; ++r)
                        ptr[r + 1] = m_rowPtr[r + 1] - m_rowPtr[r];
                for (const std::vector<std::int32_t> * s : streams)
                    for (std::size_t p = 0; p < s->size();)
                    {
                        const std::int32_t nr = (*s)[p], nc = (*s)[p + 1];
                        for (std::int32_t i = 0; i < nr; ++i)
                            ptr[static_cast<std::size_t>((*s)[p + 2 + i]) + 1] += nc;
                        p += 2 + static_cast<std::size_t>(nr) + static_cast<std::size_t>(nc);
                    }
            }
            for (std::size_t r = 0; r < nR; ++r)
                ptr[r + 1] += ptr[r];

            col.resize(static_cast<std::size_t>(ptr[nR]));
            std::vector<std::int64_t> cur(ptr.begin(), ptr.end() - 1);
            if (nth > 1)
            {
                if (hadPattern)
                {
#pragma omp parallel for schedule(static)
                    for (std::ptrdiff_t r = 0; r < nRs; ++r)
                    {
                        const std::size_t ur = static_cast<std::size_t>(r);
                        std::copy(m_colLoc.begin() + m_rowPtr[ur], m_colLoc.begin() + m_rowPtr[ur + 1],
                                  col.begin() + cur[ur]);
                        cur[ur] += m_rowPtr[ur + 1] - m_rowPtr[ur];
                    }
                }
#pragma omp parallel for schedule(dynamic, 1)
                for (std::ptrdiff_t si = 0; si < nStreams; ++si)
                {
                    const std::vector<std::int32_t> & s = *streams[static_cast<std::size_t>(si)];
                    for (std::size_t p = 0; p < s.size();)
                    {
                        const std::int32_t nr = s[p], nc = s[p + 1];
                        const std::int32_t * rws = s.data() + p + 2;
                        const std::int32_t * cls = rws + nr;
                        for (std::int32_t i = 0; i < nr; ++i)
                        {
                            std::int64_t & c = cur[static_cast<std::size_t>(rws[i])];
                            std::int64_t pos;
#pragma omp atomic capture
                            { pos = c; c += nc; }
                            std::copy(cls, cls + nc, col.begin() + pos);
                        }
                        p += 2 + static_cast<std::size_t>(nr) + static_cast<std::size_t>(nc);
                    }
                }
            }
            else
            {
                if (hadPattern)
                    for (std::size_t r = 0; r < nR; ++r)
                    {
                        std::copy(m_colLoc.begin() + m_rowPtr[r], m_colLoc.begin() + m_rowPtr[r + 1],
                                  col.begin() + cur[r]);
                        cur[r] += m_rowPtr[r + 1] - m_rowPtr[r];
                    }
                for (const std::vector<std::int32_t> * s : streams)
                    for (std::size_t p = 0; p < s->size();)
                    {
                        const std::int32_t nr = (*s)[p], nc = (*s)[p + 1];
                        const std::int32_t * rws = s->data() + p + 2;
                        const std::int32_t * cls = rws + nr;
                        for (std::int32_t i = 0; i < nr; ++i)
                        {
                            const std::size_t r = static_cast<std::size_t>(rws[i]);
                            std::copy(cls, cls + nc, col.begin() + cur[r]);
                            cur[r] += nc;
                        }
                        p += 2 + static_cast<std::size_t>(nr) + static_cast<std::size_t>(nc);
                    }
            }
            resetPatternLists();

            newPtr.assign(nR + 1, 0);

            // Duplicate removal per row: a stable pass over the row's slice of
            // col keeps the first occurrence of every column, writing forward
            // inside the slice, and only that unique prefix is sorted. mark[c]
            // holds the last row in which column c was seen; the row index is
            // the stamp and every row is visited once, so mark is never reset
            // between rows. Cost per row: O(entries) for the mark pass and
            // O(u log u) for the sort, u the number of unique columns. One
            // slice of m_nColLocal marks per thread, allocated here because a
            // bad_alloc inside a parallel region terminates the process.
            const std::size_t nCol = static_cast<std::size_t>(m_nColLocal);
            std::vector<std::int32_t> mark(nCol * static_cast<std::size_t>(nth), -1);
            GISMO_ASSERT(std::all_of(col.begin(), col.end(),
                                     [this](std::int32_t c) { return 0 <= c && c < m_nColLocal; }),
                         "gsPetscBackend::finalizePattern: column index out of range.");
            const auto uniqueRow = [&col, &ptr](std::size_t r, std::int32_t * seen) -> std::int64_t
            {
                const std::int32_t stamp = static_cast<std::int32_t>(r);
                std::int32_t * const b = col.data() + ptr[r];
                std::int32_t * const e = col.data() + ptr[r + 1];
                std::int32_t * u = b;
                for (const std::int32_t * it = b; it != e; ++it)
                {
                    const std::int32_t c = *it;
                    if (seen[c] != stamp)
                    {
                        seen[c] = stamp;
                        *u++ = c;
                    }
                }
                std::sort(b, u);
                return u - b;
            };
            if (nth > 1)
            {
                // The unique count of every row goes to newPtr, then the rows are
                // packed into a second array: an in-place compaction run in
                // parallel could overwrite the unread entries of a neighbouring row.
#pragma omp parallel for schedule(dynamic, 256) num_threads(nth)
                for (std::ptrdiff_t r = 0; r < nRs; ++r)
                {
                    const std::size_t ur = static_cast<std::size_t>(r);
                    newPtr[ur + 1] = uniqueRow(ur, mark.data() + nCol * static_cast<std::size_t>(omp_get_thread_num()));
                }
                std::vector<std::int32_t>().swap(mark);
                for (std::size_t r = 0; r < nR; ++r)
                    newPtr[r + 1] += newPtr[r];
                w = newPtr[nR];
                std::vector<std::int32_t> packed(static_cast<std::size_t>(w));
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t r = 0; r < nRs; ++r)
                {
                    const std::size_t ur = static_cast<std::size_t>(r);
                    std::copy(col.begin() + ptr[ur], col.begin() + ptr[ur] + (newPtr[ur + 1] - newPtr[ur]),
                              packed.begin() + newPtr[ur]);
                }
                col.swap(packed);
            }
            else
            {
                // The compaction runs in place: the write position never passes
                // the start of the row being read.
                w = 0;
                for (std::size_t r = 0; r < nR; ++r)
                {
                    const std::int64_t u = uniqueRow(r, mark.data());
                    const std::vector<std::int32_t>::iterator b = col.begin() + ptr[r];
                    if (col.begin() + w != b)
                        std::copy(b, b + u, col.begin() + w);
                    w += u;
                    newPtr[r + 1] = w;
                }
                std::vector<std::int32_t>().swap(mark);
                col.resize(static_cast<std::size_t>(w));
            }
            col.shrink_to_fit();
        }

        // One reduction: 0 nothing grew anywhere, 1 some rank rebuilds, 2 refused.
        const bool grown = (m_A == nullptr) || (!hadPattern) || (w != static_cast<std::int64_t>(m_colLoc.size()));
        int code = grown ? 1 : 0, any = 0;
        if (w > static_cast<std::int64_t>(std::numeric_limits<PetscCount>::max()))
            code = 2;
        MPI_Allreduce(&code, &any, 1, MPI_INT, MPI_MAX, m_comm);
        GISMO_ENSURE(any != 2, "gsPetscBackend::finalizePattern: the number of local nonzeros does not fit PetscCount.");
        if (any == 0)
            return;

        if (!idle)
        {
            // Keep the values pushed so far: the new pattern contains the old one, row by row.
            std::vector<T> vals(static_cast<std::size_t>(w), T(0));
            if (hadPattern)
            {
#pragma omp parallel for schedule(static) if(nth > 1)
                for (std::ptrdiff_t rr = 0; rr < nRs; ++rr)
                {
                    const std::size_t r = static_cast<std::size_t>(rr);
                    std::int64_t a = m_rowPtr[r];
                    const std::int64_t ae = m_rowPtr[r + 1];
                    for (std::int64_t b = newPtr[r]; b < newPtr[r + 1] && a < ae; ++b)
                        if (m_colLoc[static_cast<std::size_t>(a)] == col[static_cast<std::size_t>(b)])
                        {
                            vals[static_cast<std::size_t>(b)] = m_values[static_cast<std::size_t>(a)];
                            ++a;
                        }
                }
            }
            m_rowPtr.swap(newPtr);
            m_colLoc.swap(col);
            m_values.swap(vals);
        }

        PetscCallAbort(m_comm, KSPDestroy(&m_ksp));
        PetscCallAbort(m_comm, MatDestroy(&m_A));
        PetscCallAbort(m_comm, MatCreate(m_comm, &m_A));
        PetscCallAbort(m_comm, MatSetSizes(m_A, m_nRowOwned, m_nColOwned, m_rowGlobal, m_colGlobal));
        PetscCallAbort(m_comm, MatSetType(m_A, MATAIJ));
        PetscCallAbort(m_comm, MatSetFromOptions(m_A));
        {
            // PETSc may modify the COO arrays and keeps its own maps afterwards.
            std::vector<PetscInt> cooI(static_cast<std::size_t>(w)), cooJ(static_cast<std::size_t>(w));
#pragma omp parallel for schedule(static) if(nth > 1)
            for (std::ptrdiff_t rr = 0; rr < nRs; ++rr)
            {
                const std::size_t r = static_cast<std::size_t>(rr);
                for (std::int64_t k = m_rowPtr[r]; k < m_rowPtr[r + 1]; ++k)
                {
                    cooI[static_cast<std::size_t>(k)] = m_rowIds[r];
                    cooJ[static_cast<std::size_t>(k)] = m_colIds[static_cast<std::size_t>(m_colLoc[static_cast<std::size_t>(k)])];
                }
            }
            PetscCallAbort(m_comm, MatSetPreallocationCOO(m_A, static_cast<PetscCount>(w), cooI.data(), cooJ.data()));
        }
        m_nnz = static_cast<PetscCount>(w);

        {
            PetscInt rs = 0, re = 0, cs = 0, ce = 0;
            PetscCallAbort(m_comm, MatGetOwnershipRange(m_A, &rs, &re));
            PetscCallAbort(m_comm, MatGetOwnershipRangeColumn(m_A, &cs, &ce));
            GISMO_ASSERT(rs == m_rowStart && re == m_rowStart + m_nRowOwned
                         && cs == m_colStart && ce == m_colStart + m_nColOwned,
                         "gsPetscBackend::finalizePattern: PETSc's ownership ranges differ from the layout's.");
        }
        markMatPending();
    }

    /// @brief Sets every matrix value and every right-hand side entry to zero
    /// and marks them pending. Not collective, not thread-safe (call outside
    /// parallel regions). The Mat, the Vecs, the pattern and the KSP stay.
    /// Refuses (GISMO_ENSURE) a back-end not used through setLayout(). Cost
    /// O(nnz + rows.nLocal).
    void zero()
    {
        ensureLayout("zero");
        std::fill(m_values.begin(), m_values.end(), T(0));
        std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
        markMatPending();
        markRhsPending();
    }

    /// @brief Sets every right-hand side entry to zero and marks the right-hand
    /// side pending. The matrix values stay and are not handed to PETSc again, so
    /// the Mat keeps its values and its PETSc object state; the Mat, the Vecs, the
    /// pattern and the KSP stay. Not collective, not thread-safe (call outside
    /// parallel regions). Refuses (GISMO_ENSURE) a back-end not used through
    /// setLayout(). Cost O(rows.nLocal).
    void zeroRhs()
    {
        ensureLayout("zeroRhs");
        std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
        markRhsPending();
    }

    /// @brief Drops the values, the pattern and the solver objects (Mat, KSP);
    /// the layout, the Vecs and the VecScatter stay. Collective, since PETSc
    /// objects are destroyed; call outside parallel regions. Afterwards
    /// pushPattern() and finalizePattern() start again. Refuses (GISMO_ENSURE) a
    /// back-end not used through setLayout(). Cost O(nnz + rows.nLocal) plus
    /// the destruction of the Mat and the KSP.
    void clear()
    {
        ensureLayout("clear");
        PetscCallAbort(m_comm, KSPDestroy(&m_ksp));
        PetscCallAbort(m_comm, MatDestroy(&m_A));
        std::vector<std::int64_t>().swap(m_rowPtr);
        std::vector<std::int32_t>().swap(m_colLoc);
        std::vector<T>().swap(m_values);
        std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
        resetPatternLists();
        m_nnz = 0;
        m_matPending.store(false, std::memory_order_relaxed);
        // The Vec b survives clear(): the zeroed right-hand side still has to reach it.
        markRhsPending();
    }

    /// @brief Hands the pushed values to PETSc: the matrix values and the
    /// right-hand side, each only when some rank has changed it. Collective; call
    /// outside parallel regions. Idempotent: when nothing is pending on any rank
    /// the call costs one reduction.
    ///
    /// The ranks may differ in whether they have pending values (a rank without
    /// elements pushes nothing), so one MPI_Allreduce over the two flags (matrix,
    /// right-hand side) decides, for each part separately and for all ranks alike.
    /// After zeroRhs() and a vector-only assembly only the right-hand side is
    /// handed over: the values of the Mat and its PETSc object state stay as they
    /// were. The local value
    /// array holds this rank's whole contribution to every local entry, ghost
    /// rows included, and the matrix is set with INSERT_VALUES: every global entry
    /// becomes the sum over the ranks of their contributions, replacing what an
    /// earlier call handed over. The right-hand side is rebuilt the same way
    /// (ghost entries are summed into their owners). matrix(), rhs() and solve()
    /// call this when values are pending. Refuses (GISMO_ENSURE) a call while
    /// no Mat is held: before the first finalizePattern() and after clear()
    /// until the next one. Cost O(nnz + rows.nLocal) plus the
    /// communication of the off-rank entries.
    void finalize()
    {
        ensureLayout("finalize");
        flush();
    }

    /// @brief Overwrites the owned entries of the solution Vec with those of
    /// \a xloc and fills \a xloc with the owner's value at every local column,
    /// ghosts included. Collective.
    ///
    /// \a xloc is <tt>cols.nLocal</tt> x 1 in local numbering; only its owned
    /// entries are read. The back-end's solution Vec is overwritten, which
    /// solve() treats as output only (the initial guess is zero), so the call
    /// does not influence the next solve(). Refuses (GISMO_ENSURE) a call before
    /// setLayout() and a wrong size (decided collectively). Cost
    /// O(cols.nLocal) plus the scatter.
    void updateGhosts(gsMatrix<T> & xloc) const
    {
        ensureLayout("updateGhosts");
        std::string err;
        if (xloc.rows() != m_nColLocal || xloc.cols() != 1)
        {
            std::ostringstream os;
            os << "the vector is " << xloc.rows() << " x " << xloc.cols() << ", expected " << m_nColLocal << " x 1";
            err = os.str();
        }
        decide(err, "updateGhosts");

        PetscScalar * a = nullptr;
        PetscCallAbort(m_comm, VecGetArray(m_x, &a));
        for (const PetscInt l : m_ownedCols)
            a[m_colIds[static_cast<std::size_t>(l)] - m_colStart] = xloc(l, 0);
        PetscCallAbort(m_comm, VecRestoreArray(m_x, &a));
        gather(m_x, xloc);
    }

    /// @brief Matrix-free operator in place of the assembled matrix: the
    /// assembler applies the operator \a op and the back-end solves with it.
    /// Not implemented: refuses (GISMO_ERROR) every call. Not collective, no
    /// PETSc call; having no working path, it has no cost or thread-safety
    /// contract yet.
    template <class Op>
    void setOperator(const Op & op)
    {
        GISMO_UNUSED(op);
        GISMO_ERROR("gsPetscBackend::setOperator: matrix-free operators are not implemented yet.");
    }

    /// @}

    /// @name Push contract, insertion side
    /// @{

    /// @brief Announces that elements will push the matrix block
    /// <tt>rows x cols</tt>. No PETSc call, not collective; callable from all
    /// threads at once.
    ///
    /// \a rows (\a nr entries) and \a cols (\a nc entries) are local indices.
    /// The block is only stored, in the list of the calling thread (no lock,
    /// except for nested parallel regions and for thread numbers beyond the
    /// lists, which share one list under a critical section); the pairs are
    /// expanded by finalizePattern(). Memory: 4 B per index plus two counts per
    /// call, so O(E k) for E calls of k indices. Indices are range-checked by
    /// GISMO_ASSERT only. Cost O(nr + nc). Must be called after setLayout().
    void pushPattern(const index_t * rows, index_t nr, const index_t * cols, index_t nc)
    {
        GISMO_ASSERT(m_contract == Contract::layout, "gsPetscBackend::pushPattern: call setLayout() first.");
        for (index_t i = 0; i < nr; ++i)
            GISMO_ASSERT(0 <= rows[i] && rows[i] < m_nRowLocal, "gsPetscBackend::pushPattern: row index out of range.");
        for (index_t j = 0; j < nc; ++j)
            GISMO_ASSERT(0 <= cols[j] && cols[j] < m_nColLocal, "gsPetscBackend::pushPattern: column index out of range.");

        const std::size_t t = static_cast<std::size_t>(omp_get_thread_num());
        if (omp_get_level() > 1 || t >= m_thPattern.size())
        {
#pragma omp critical(gsPetscBackend_pattern)
            appendBlock(m_ovPattern, rows, nr, cols, nc);
        }
        else
            appendBlock(m_thPattern[t], rows, nr, cols, nc);
    }

    /// @brief Adds the element matrix \a Ke to the entries
    /// <tt>rows x cols</tt>. No PETSc call, not collective; callable from all
    /// threads at once; the additions are atomic.
    ///
    /// \a Ke is column-major, \a nr x \a nc: entry <tt>(i, j)</tt> is
    /// <tt>Ke[i + j * nr]</tt>. Every pair must be in the pattern
    /// (pushPattern() and finalizePattern() before): a missing pair is a
    /// GISMO_ASSERT failure and, in a build without assertions, is skipped,
    /// never inserted. Zero values are added too. Marks the matrix values pending; they
    /// reach PETSc at the next finalize(), matrix(), rhs() or solve(). Must be
    /// called after finalizePattern(). Cost O(nr nc log(row length)).
    void push(const index_t * rows, index_t nr, const index_t * cols, index_t nc, const T * Ke)
    {
        GISMO_ASSERT(m_contract == Contract::layout && m_A != nullptr,
                     "gsPetscBackend::push: call finalizePattern() first.");
        const std::int32_t * base = m_colLoc.data();
        for (index_t j = 0; j < nc; ++j)
        {
            const std::int32_t c = static_cast<std::int32_t>(cols[j]);
            for (index_t i = 0; i < nr; ++i)
            {
                const std::size_t r = static_cast<std::size_t>(rows[i]);
                GISMO_ASSERT(r < static_cast<std::size_t>(m_nRowLocal), "gsPetscBackend::push: row index out of range.");
                const std::int32_t * b = base + m_rowPtr[r];
                const std::int32_t * e = base + m_rowPtr[r + 1];
                const std::int32_t * p = std::lower_bound(b, e, c);
                if (p == e || *p != c)
                {
                    GISMO_ASSERT(false, "gsPetscBackend::push: the pair (" << rows[i] << ", " << cols[j]
                                 << ") is not in the pattern.");
                    continue;
                }
                atomicAdd(m_values[static_cast<std::size_t>(p - base)],
                          Ke[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(j) * nr]);
            }
        }
        markMatPending();
    }

    /// @brief Adds the element vector \a fe to the right-hand side rows
    /// \a rows. No PETSc call, not collective; callable from all threads at
    /// once; the additions are atomic.
    ///
    /// \a fe has \a nr entries; \a rhsCol must be 0 (GISMO_ASSERT). Marks the
    /// right-hand side pending. Allowed before finalizePattern(). Must be called after
    /// setLayout(), and every row index must lie in [0, rows.nLocal); both are
    /// checked by GISMO_ASSERT only. Cost O(nr).
    void pushRhs(const index_t * rows, index_t nr, const T * fe, index_t rhsCol)
    {
        GISMO_ASSERT(m_contract == Contract::layout, "gsPetscBackend::pushRhs: call setLayout() first.");
        GISMO_ASSERT(rhsCol == 0, "gsPetscBackend::pushRhs: the back-end holds one right-hand side.");
        GISMO_UNUSED(rhsCol);
        for (index_t i = 0; i < nr; ++i)
        {
            GISMO_ASSERT(0 <= rows[i] && rows[i] < m_nRowLocal, "gsPetscBackend::pushRhs: row index out of range.");
            atomicAdd(m_rhsLoc[static_cast<std::size_t>(rows[i])], fe[i]);
        }
        markRhsPending();
    }

    /// @}

private:
    enum class Contract { none, layout };

    // Adds val to an entry that other threads may update concurrently.
    static void atomicAdd(T & target, const T val)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
#pragma omp atomic update
            target += val;
        }
        else
        {
#pragma omp critical(gsPetscBackend_accumulate)
            target += val;
        }
    }

    // Mark the matrix values, respectively the right-hand side, pending; they read first
    // so that the common case writes nothing to the shared cache line.
    void markMatPending() const
    {
        if (!m_matPending.load(std::memory_order_relaxed))
            m_matPending.store(true, std::memory_order_relaxed);
    }

    void markRhsPending() const
    {
        if (!m_rhsPending.load(std::memory_order_relaxed))
            m_rhsPending.store(true, std::memory_order_relaxed);
    }

    // Appends the block [nr, nc, rows..., cols...] to the stream \a dst.
    // Amortised O(nr + nc): the stream grows geometrically through push_back.
    // An exact-size reserve per block would reallocate on every call and make
    // the pattern pass quadratic in the number of blocks.
    static void appendBlock(std::vector<std::int32_t> & dst, const index_t * rows, index_t nr,
                            const index_t * cols, index_t nc)
    {
        dst.push_back(static_cast<std::int32_t>(nr));
        dst.push_back(static_cast<std::int32_t>(nc));
        for (index_t i = 0; i < nr; ++i)
            dst.push_back(static_cast<std::int32_t>(rows[i]));
        for (index_t j = 0; j < nc; ++j)
            dst.push_back(static_cast<std::int32_t>(cols[j]));
    }

    // Empties the pattern lists and sizes the per-thread lists; never called
    // inside a parallel region, which is why pushPattern() need not resize.
    void resetPatternLists()
    {
        m_thPattern.clear();
        m_thPattern.resize(static_cast<std::size_t>(std::max(1, std::max(omp_get_max_threads(), omp_get_num_procs()))));
        std::vector<std::int32_t>().swap(m_ovPattern);
    }

    // Hands the pending matrix values and the pending right-hand side to PETSc, each only
    // when some rank has it pending. Collective; see finalize(). The two decisions are
    // taken by one reduction over {matrix, rhs}: both the COO insertion and the Vec
    // assembly are collective, so no collective call may depend on a rank-local flag.
    void flush() const
    {
        ensureMat("finalize");
        int mine[2] = {m_matPending.load(std::memory_order_relaxed) ? 1 : 0,
                       m_rhsPending.load(std::memory_order_relaxed) ? 1 : 0};
        int any[2] = {0, 0};
        MPI_Allreduce(mine, any, 2, MPI_INT, MPI_MAX, m_comm);
        if (any[0])
        {
            PetscCallAbort(m_comm, MatSetValuesCOO(m_A, m_values.data(), INSERT_VALUES));
            m_matPending.store(false, std::memory_order_relaxed);
        }
        if (any[1])
        {
            PetscCallAbort(m_comm, VecSet(m_b, PetscScalar(0)));
            PetscCallAbort(m_comm, VecSetValues(m_b, m_nRowLocal, m_rowIds.data(), m_rhsLoc.data(), ADD_VALUES));
            PetscCallAbort(m_comm, VecAssemblyBegin(m_b));
            PetscCallAbort(m_comm, VecAssemblyEnd(m_b));
            m_rhsPending.store(false, std::memory_order_relaxed);
        }
    }

    void ensureLayout(const char * caller) const
    {
        GISMO_ENSURE(m_contract == Contract::layout, "gsPetscBackend::" << caller
                     << ": no layout is held; call setLayout() first.");
    }

    // The Mat exists: after finalizePattern(), until the next clear() or setLayout().
    void ensureMat(const char * caller) const
    {
        ensureLayout(caller);
        GISMO_ENSURE(m_A != nullptr, "gsPetscBackend::" << caller
                     << ": no matrix is held; call finalizePattern() first.");
    }

    // The ownership checks of setLayout(); \a err is the rank-local result so far
    // and is extended, never replaced. Collective: one exclusive scan and one sum
    // of the owned counts (rows, cols).
    template <class Layout>
    void checkOwnership(const Layout & layout, std::string & err) const
    {
        std::int64_t owned[2] = { layout.rows.nOwned, layout.cols.nOwned };
        std::int64_t before[2] = { 0, 0 }, total[2] = { 0, 0 };
        MPI_Exscan(owned, before, 2, MPI_INT64_T, MPI_SUM, m_comm);
        MPI_Allreduce(owned, total, 2, MPI_INT64_T, MPI_SUM, m_comm);
        if (commRank() == 0)
            before[0] = before[1] = 0; // undefined on rank 0 after MPI_Exscan
        if (err.empty())
        {
            if (before[0] != layout.rows.globalStart || total[0] != layout.rows.globalSize
                || before[1] != layout.cols.globalStart || total[1] != layout.cols.globalSize)
                err = "the owned ranges are not contiguous in the rank order of this communicator "
                      "or do not add up to the global sizes";
        }
    }

    // The rank-local checks of setLayout(); an empty string means valid.
    // Makes no collective call and never throws.
    template <class Layout>
    std::string checkLayout(const Layout & layout) const
    {
        std::ostringstream os;
        const std::int64_t maxInt = std::numeric_limits<PetscInt>::max();
        const std::int64_t maxLoc = std::min<std::int64_t>(maxInt, std::numeric_limits<std::int32_t>::max());
        const std::int64_t nR = layout.rows.nLocal, nC = layout.cols.nLocal;
        if (nR < 0 || nC < 0 || layout.rows.nOwned < 0 || layout.cols.nOwned < 0
            || layout.rows.nOwned > nR || layout.cols.nOwned > nC)
            os << "the local and owned sizes are inconsistent";
        else if (nR > maxLoc || nC > maxLoc)
            os << "a local size does not fit a 32-bit integer and PetscInt (max " << maxLoc << ")";
        else if (layout.rows.globalSize > maxInt || layout.cols.globalSize > maxInt
                 || layout.rows.globalSize < 0 || layout.cols.globalSize < 0)
            os << "a global size does not fit PetscInt (max " << maxInt << ")";
        else if (layout.rows.l2g.size() != static_cast<std::size_t>(nR)
                 || layout.cols.l2g.size() != static_cast<std::size_t>(nC))
            os << "l2g has the wrong size";
        else
        {
            for (std::int64_t i = 0; i < nR && os.tellp() == std::streampos(0); ++i)
            {
                const std::int64_t g = layout.rows.l2g[static_cast<std::size_t>(i)];
                if (g < 0 || g >= layout.rows.globalSize)
                    os << "row index " << g << " of local row " << i << " is outside [0, "
                       << layout.rows.globalSize << ")";
            }
            for (std::int64_t l = 0; l < nC && os.tellp() == std::streampos(0); ++l)
            {
                const std::int64_t g = layout.cols.l2g[static_cast<std::size_t>(l)];
                if (g < 0 || g >= layout.cols.globalSize)
                    os << "column index " << g << " of local column " << l << " is outside [0, "
                       << layout.cols.globalSize << ")";
            }
        }
        return os.str();
    }

    int commRank() const
    {
        int r = 0;
        MPI_Comm_rank(m_comm, &r);
        return r;
    }

    // Raises the refusal on every rank iff \a localError is non-empty on any
    // rank: one reduction, so no rank is left in a later collective.
    void decide(const std::string & localError, const char * caller) const
    {
        int bad = localError.empty() ? 0 : 1, any = 0;
        MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, m_comm);
        GISMO_ENSURE(!any, "gsPetscBackend::" << caller << ": "
                     << (bad ? localError : std::string("refused on another rank")) << ".");
    }

    // Scatters \a x (column layout) to the local order and copies it into \a out.
    void gather(Vec x, gsMatrix<T> & out) const
    {
        PetscCallAbort(m_comm, VecScatterBegin(m_scatter, x, m_xseq, INSERT_VALUES, SCATTER_FORWARD));
        PetscCallAbort(m_comm, VecScatterEnd(m_scatter, x, m_xseq, INSERT_VALUES, SCATTER_FORWARD));
        const PetscScalar * a = nullptr;
        PetscCallAbort(m_comm, VecGetArrayRead(m_xseq, &a));
        out.resize(m_nColLocal, 1);
        std::copy(a, a + m_nColLocal, out.data());
        PetscCallAbort(m_comm, VecRestoreArrayRead(m_xseq, &a));
    }

    // Destroys every held PETSc object and resets the held state; each handle may be null.
    void destroyHeld()
    {
        PetscCallAbort(m_comm, KSPDestroy(&m_ksp));
        PetscCallAbort(m_comm, VecScatterDestroy(&m_scatter));
        PetscCallAbort(m_comm, VecDestroy(&m_xseq));
        PetscCallAbort(m_comm, VecDestroy(&m_x));
        PetscCallAbort(m_comm, VecDestroy(&m_b));
        PetscCallAbort(m_comm, MatDestroy(&m_A));
        m_nnz = 0;
        m_contract = Contract::none;
        std::vector<std::int64_t>().swap(m_rowPtr);
        std::vector<std::int32_t>().swap(m_colLoc);
        std::vector<T>().swap(m_values);
        std::vector<T>().swap(m_rhsLoc);
        std::vector<PetscInt>().swap(m_colIds);
        m_thPattern.clear();
        std::vector<std::int32_t>().swap(m_ovPattern);
        m_matPending.store(false, std::memory_order_relaxed);
        m_rhsPending.store(false, std::memory_order_relaxed);
    }

    MPI_Comm   m_comm;      ///< not owned
    int        m_commSize;

    Mat        m_A       = nullptr;
    Vec        m_x       = nullptr; ///< solution, column layout
    Vec        m_b       = nullptr; ///< right-hand side, row layout
    Vec        m_xseq    = nullptr; ///< local-order copy of a column-layout Vec
    VecScatter m_scatter = nullptr; ///< m_x -> m_xseq
    KSP        m_ksp     = nullptr;

    PetscCount m_nnz = 0;
    PetscInt   m_nRowLocal = 0, m_nColLocal = 0, m_nRowOwned = 0, m_nColOwned = 0;
    PetscInt   m_rowGlobal = 0, m_colGlobal = 0;
    PetscInt   m_rowStart = 0; ///< rows.globalStart (push contract)
    PetscInt   m_colStart = 0; ///< cols.globalStart
    std::vector<PetscInt> m_rowIds;    ///< rows.l2g as PetscInt
    std::vector<PetscInt> m_colIds;    ///< cols.l2g as PetscInt (push contract)
    std::vector<PetscInt> m_ownedCols; ///< local indices of the owned columns

    Contract m_contract = Contract::none;

    // Push contract. Local CSR pattern, one value per entry in pattern order,
    // and the local right-hand side.
    std::vector<std::int64_t> m_rowPtr;  ///< rows.nLocal + 1 offsets; empty before the first finalizePattern()
    std::vector<std::int32_t> m_colLoc;  ///< sorted unique local column indices per row
    std::vector<T>            m_values;  ///< matrix values, this rank's contribution to every local entry
    std::vector<T>            m_rhsLoc;  ///< right-hand side, rows.nLocal
    /// Index blocks of pushPattern(): one stream per thread, sized outside parallel regions.
    std::vector<std::vector<std::int32_t>> m_thPattern;
    std::vector<std::int32_t> m_ovPattern; ///< blocks of nested teams and surplus threads, under a critical section
    mutable std::atomic<bool> m_matPending{false}; ///< matrix values (or a new Mat) not yet handed to PETSc
    mutable std::atomic<bool> m_rhsPending{false}; ///< right-hand side changed since it was last handed to PETSc
};

} // namespace gismo
