/** @file gsPetscBackend.h

    @brief A distributed linear system on PETSc: holds the system as a PETSc
    Mat and Vecs, accepts element contributions pushed from several threads,
    and solves it with a KSP.

    This file is part of the G+Smo library.

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.

    Author(s): Hugo Verhelst
*/

#pragma once

#include <gsCore/gsLinearAlgebra.h>
#include <gsParallel/gsMpi.h>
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

/// @brief A distributed linear system on PETSc: holds the system as a PETSc
/// Mat (AIJ, built by MatSetPreallocationCOO / MatSetValuesCOO) with a
/// right-hand side Vec, and solves it with a KSP configured through the PETSc
/// options database.
///
/// The system is filled through a push contract (setLayout(), pushPattern(),
/// finalizePattern(), push(), pushRhs(), zero(), zeroRhs(), clear(), finalize(),
/// updateGhosts(), setOperator()): an assembler describes the distributed
/// numbering once, announces the index blocks of its element matrices, and
/// then pushes element matrices and element vectors, from all OpenMP threads
/// at once. Indices are rank-local; the global ones stay inside the back-end.
/// solve(), norm(), localSolution(), matrix() and rhs() serve the system held.
/// localSolution() takes a PETSc Vec, and a PETSc error inside solve() aborts
/// every rank instead of returning false (see solve()). The layout is a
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
    explicit gsPetscBackend(MPI_Comm comm);

    gsPetscBackend(const gsPetscBackend &) = delete;
    gsPetscBackend & operator=(const gsPetscBackend &) = delete;

    /// @brief Destroys the KSP, VecScatter, Vecs and Mat. After PetscFinalize()
    /// nothing is destroyed and one warning is written.
    ~gsPetscBackend();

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
    Mat matrix() const;

    /// @brief The held right-hand side, owned by the back-end, with the row
    /// layout of matrix(). Valid until the next setLayout() or the destruction.
    /// Refuses (GISMO_ENSURE) a call while no Mat is held: before the first
    /// finalizePattern() and after clear() until the next one. Like matrix(), it
    /// hands the pushed values to PETSc first and is collective. An in-place change
    /// of the returned Vec (VecScale(), VecAXPY(), ...) is kept until the right-hand
    /// side is handed to PETSc again, which a hand-over does after a pushRhs(),
    /// zero(), zeroRhs() or clear() on any rank: the Vec is then rebuilt from the
    /// right-hand side held by the back-end. push() alone leaves it.
    Vec rhs() const;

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
    bool solve(gsMatrix<T> & xloc);

    /// @brief The 2-norm of the local vector \a v, <tt>cols.nLocal</tt> x 1,
    /// over the owned entries only: every back-end index has one owner, so the
    /// ghost entries are not counted. Collective. Refuses (GISMO_ENSURE) a call
    /// before setLayout() and a vector of the wrong size (decided collectively).
    /// It needs only the layout, not the Mat.
    T norm(const gsMatrix<T> & v) const;

    /// @brief The PETSc vector \a x as a local vector: <tt>cols.nLocal</tt> x 1
    /// in local order, owned and ghost entries. \a x is any Vec with the column
    /// layout of matrix(): the same global size and, on every rank, the same
    /// owned range <tt>[cols.globalStart, cols.globalStart + cols.nOwned)</tt>
    /// (as made by MatCreateVecs() on matrix()). Refuses (GISMO_ENSURE) a call
    /// before setLayout() and a \a x whose global size or
    /// owned range on any rank differs; the refusal is decided collectively, so
    /// it is raised on every rank. Collective.
    gsMatrix<T> localSolution(Vec x) const;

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
        GISMO_ENSURE(layout.commSize == m_comm.size(),
                     "gsPetscBackend::setLayout: the layout is distributed over a communicator "
                     "of size " << layout.commSize << ", but this back-end lives on one of size "
                     << m_comm.size() << ".");

        // Rank-local checks: they make no collective call and never throw.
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
        std::string err = os.str();

        // Ownership checks. Collective: one exclusive scan and one sum of the owned
        // counts (rows, cols), made on every rank even when the local checks failed.
        std::int64_t owned[2] = { layout.rows.nOwned, layout.cols.nOwned };
        std::int64_t before[2] = { 0, 0 }, total[2] = { owned[0], owned[1] };
        MPI_Exscan(owned, before, 2, MPI_INT64_T, MPI_SUM, m_comm);
        m_comm.sum(total, 2);
        if (m_comm.rank() == 0)
            before[0] = before[1] = 0; // undefined on rank 0 after MPI_Exscan
        if (err.empty())
        {
            if (before[0] != layout.rows.globalStart || total[0] != layout.rows.globalSize
                || before[1] != layout.cols.globalStart || total[1] != layout.cols.globalSize)
                err = "the owned ranges are not contiguous in the rank order of this communicator "
                      "or do not add up to the global sizes";
        }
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
    void finalizePattern();

    /// @brief Sets every matrix value and every right-hand side entry to zero
    /// and marks them pending. Not collective, not thread-safe (call outside
    /// parallel regions). The Mat, the Vecs, the pattern and the KSP stay.
    /// Refuses (GISMO_ENSURE) a back-end not used through setLayout(). Cost
    /// O(nnz + rows.nLocal).
    void zero();

    /// @brief Sets every right-hand side entry to zero and marks the right-hand
    /// side pending. The matrix values stay and are not handed to PETSc again, so
    /// the Mat keeps its values and its PETSc object state; the Mat, the Vecs, the
    /// pattern and the KSP stay. Not collective, not thread-safe (call outside
    /// parallel regions). Refuses (GISMO_ENSURE) a back-end not used through
    /// setLayout(). Cost O(rows.nLocal).
    void zeroRhs();

    /// @brief Drops the values, the pattern and the solver objects (Mat, KSP);
    /// the layout, the Vecs and the VecScatter stay. Collective, since PETSc
    /// objects are destroyed; call outside parallel regions. Afterwards
    /// pushPattern() and finalizePattern() start again. Refuses (GISMO_ENSURE) a
    /// back-end not used through setLayout(). Cost O(nnz + rows.nLocal) plus
    /// the destruction of the Mat and the KSP.
    void clear();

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
    void finalize();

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
    void updateGhosts(gsMatrix<T> & xloc) const;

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
    void pushPattern(const index_t * rows, index_t nr, const index_t * cols, index_t nc);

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
    void push(const index_t * rows, index_t nr, const index_t * cols, index_t nc, const T * Ke);

    /// @brief Adds the element vector \a fe to the right-hand side rows
    /// \a rows. No PETSc call, not collective; callable from all threads at
    /// once; the additions are atomic.
    ///
    /// \a fe has \a nr entries; \a rhsCol must be 0 (GISMO_ASSERT). Marks the
    /// right-hand side pending. Allowed before finalizePattern(). Must be called after
    /// setLayout(), and every row index must lie in [0, rows.nLocal); both are
    /// checked by GISMO_ASSERT only. Cost O(nr).
    void pushRhs(const index_t * rows, index_t nr, const T * fe, index_t rhsCol);

    /// @}

private:
    enum class Contract { none, layout };

    // Adds val to an entry that other threads may update concurrently.
    template<typename U, typename std::enable_if<gismo::is_autodiff_type<U>::value, int>::type = 0>
    static void atomicAdd(U & target, const U val)
    {
#       pragma omp critical(gsPetscBackend_accumulate)
        target += val;
    }

    template<typename U, typename std::enable_if<!gismo::is_autodiff_type<U>::value, int>::type = 0>
    static void atomicAdd(U & target, const U val)
    {
#       pragma omp atomic update
        target += val;
    }

    // Mark the matrix values, respectively the right-hand side, pending; they read first
    // so that the common case writes nothing to the shared cache line.
    void markMatPending() const;

    void markRhsPending() const;

    // Empties the pattern lists and sizes the per-thread lists; never called
    // inside a parallel region, which is why pushPattern() need not resize.
    void resetPatternLists();

    // Hands the pending matrix values and the pending right-hand side to PETSc, each only
    // when some rank has it pending. Collective; see finalize(). The two decisions are
    // taken by one reduction over {matrix, rhs}: both the COO insertion and the Vec
    // assembly are collective, so no collective call may depend on a rank-local flag.
    // The callers have checked that the Mat exists.
    void flush() const;

    void ensureLayout(const char * caller) const;

    // The Mat exists: after finalizePattern(), until the next clear() or setLayout().
    void ensureMat(const char * caller) const;

    // Raises the refusal on every rank iff \a localError is non-empty on any
    // rank: one reduction, so no rank is left in a later collective.
    void decide(const std::string & localError, const char * caller) const;

    // Scatters \a x (column layout) to the local order and copies it into \a out.
    void gather(Vec x, gsMatrix<T> & out) const;

    // Destroys every held PETSc object and resets the held state; each handle may be null.
    void destroyHeld();

    gsMpiComm  m_comm;      ///< not owned

    Mat        m_A       = nullptr;
    Vec        m_x       = nullptr; ///< solution, column layout
    Vec        m_b       = nullptr; ///< right-hand side, row layout
    Vec        m_xseq    = nullptr; ///< local-order copy of a column-layout Vec
    VecScatter m_scatter = nullptr; ///< m_x -> m_xseq
    KSP        m_ksp     = nullptr;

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

#ifndef GISMO_BUILD_LIB
#include GISMO_HPP_HEADER(gsPetscBackend.hpp)
#endif
