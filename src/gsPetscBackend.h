/** @file gsPetscBackend.h

    @brief The PETSc back-end of gsGalerkinAssembler::system_into(): holds the
    distributed system as a PETSc Mat and Vecs and solves it with a KSP.

    This file is part of the G+Smo library.

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.

    Author(s): Hugo Verhelst
*/

#pragma once

#include <gsCore/gsLinearAlgebra.h>

#include <petscksp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace gismo
{

/// @brief The PETSc back-end of gsGalerkinAssembler::system_into(): holds the
/// system of the distributed assembler as a PETSc Mat (AIJ, built by
/// MatSetPreallocationCOO / MatSetValuesCOO) with a right-hand side Vec, and
/// solves it with a KSP configured through the PETSc options database.
///
/// The calls, hand-over and solve side, follow the duck-typed back-end
/// contract documented at gsGalerkinAssembler::system_into(); gsSparseBackend
/// is the one-process counterpart. Per back-end here: localSolution() takes a
/// PETSc Vec, the solver is a KSP, and a PETSc error inside solve() aborts
/// every rank instead of returning false (see solve()). This header includes no
/// gsGalerkin header: the layout is a template parameter of setStructure() and
/// the key a plain array.
///
/// Numbering. Rank r owns the back-end indices
/// <tt>[globalStart, globalStart + nOwned)</tt>, contiguous in rank order,
/// which is PETSc's ownership when the local size of the Mat is \c nOwned.
/// Local rows are translated to back-end rows here. Columns arrive translated
/// already (back-end ids when the layout is distributed) and are not touched.
/// Their order within a row is not ascending after the translation; COO
/// assembly does not need it.
///
/// Parallel semantics. The class lives on the communicator handed to the
/// constructor, which is neither duplicated nor owned (PETSc duplicates it
/// internally). setStructure(), setValues(), solve(), norm() and
/// localSolution() are collective: every rank of that communicator must call
/// them, in the same order. system_into() guarantees this for setStructure()
/// and setValues(). A refusal that can differ between ranks is decided by
/// one reduction first, so every rank throws or none does.
/// A PETSc error is fatal on all ranks (MPI_Abort); a KSP that does not
/// converge is not an error, see solve().
///
/// Lifetime. The back-end owns its Mat, Vecs, VecScatter and KSP and destroys
/// them in the destructor, and when the structure is replaced. The handles
/// returned by matrix() and rhs() stay valid until the next setStructure() or
/// the destruction. PETSc handles must not be destroyed after PetscFinalize():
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
    /// @brief An empty back-end on the communicator \a comm: heldKey() is all zeros.
    ///
    /// Refuses (GISMO_ENSURE) a PETSc that is not initialised and
    /// MPI_COMM_NULL. Not collective.
    explicit gsPetscBackend(MPI_Comm comm)
    : m_comm(comm), m_commSize(1), m_key()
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

    /// @brief Takes over the structure of a system: \a key identifies it, and
    /// the compressed rows \a rowPtr / \a colInd are in local row numbering
    /// with back-end column indices. Collective.
    ///
    /// \a Layout is duck-typed: it must offer \c commSize and, for both
    /// \c rows and \c cols, the members \c nLocal, \c nOwned, \c globalStart,
    /// \c globalSize and \c l2g (a std::vector of 64-bit integers), as
    /// gsSystemLayout does.
    ///
    /// \a rowPtr has <tt>layout.rows.nLocal + 1</tt> offsets starting at 0 and
    /// ending at <tt>colInd.size()</tt>, over the local rows, owned and ghost.
    /// Row <tt>i</tt> is entered as row <tt>rows.l2g[i]</tt>; PETSc sums the
    /// entries of a ghost row into its owner. Refuses (GISMO_ENSURE):
    /// a layout whose \c commSize differs from the size of the communicator;
    /// a malformed \a rowPtr or \a colInd; sizes or offsets that do not fit
    /// PetscInt; an index outside its range; and ownership that is not
    /// contiguous in the rank order of the communicator (the system was
    /// distributed on another communicator). The conditions that can differ
    /// between ranks are decided collectively. Everything is validated before
    /// anything is changed: a refused structure leaves the held objects and
    /// heldKey() as they were.
    ///
    /// The previous Mat, Vecs, VecScatter and KSP are destroyed and new ones are
    /// created; the KSP is created again by the next solve(). The values are set
    /// to zero and the right-hand side to zero; call setValues() next. No
    /// layout is kept. Cost O(rows.nLocal + cols.nLocal + nnz) time and memory
    /// plus PETSc's COO set-up.
    template <class Layout>
    void setStructure(const std::array<std::int64_t, 5> & key, const Layout & layout,
                      const std::vector<std::int64_t> & rowPtr,
                      const std::vector<std::int64_t> & colInd)
    {
        // The communicator size is the same on all ranks: the refusal needs no reduction.
        GISMO_ENSURE(layout.commSize == m_commSize,
                     "gsPetscBackend::setStructure: the layout is distributed over a communicator "
                     "of size " << layout.commSize << ", but this back-end lives on one of size "
                     << m_commSize << ".");

        std::string err = checkStructure(layout, rowPtr, colInd);

        // Ownership: one exclusive scan and one sum of the owned counts (rows, cols).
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
        decide(err, "setStructure");

        // Validated: from here on the held state is replaced.
        destroyHeld();
        const PetscInt nRowLoc  = static_cast<PetscInt>(layout.rows.nLocal);
        const PetscInt nColLoc  = static_cast<PetscInt>(layout.cols.nLocal);
        const PetscInt nRowOwn  = static_cast<PetscInt>(layout.rows.nOwned);
        const PetscInt nColOwn  = static_cast<PetscInt>(layout.cols.nOwned);
        const PetscCount nnz    = static_cast<PetscCount>(rowPtr.back());

        PetscCallAbort(m_comm, MatCreate(m_comm, &m_A));
        PetscCallAbort(m_comm, MatSetSizes(m_A, nRowOwn, nColOwn,
                                           static_cast<PetscInt>(layout.rows.globalSize),
                                           static_cast<PetscInt>(layout.cols.globalSize)));
        PetscCallAbort(m_comm, MatSetType(m_A, MATAIJ));
        PetscCallAbort(m_comm, MatSetFromOptions(m_A));
        {
            // PETSc may modify the COO arrays and keeps its own maps afterwards.
            std::vector<PetscInt> cooI(static_cast<std::size_t>(nnz)), cooJ(static_cast<std::size_t>(nnz));
            for (PetscInt i = 0; i < nRowLoc; ++i)
            {
                const PetscInt gi = static_cast<PetscInt>(layout.rows.l2g[static_cast<std::size_t>(i)]);
                for (std::int64_t k = rowPtr[static_cast<std::size_t>(i)]; k < rowPtr[static_cast<std::size_t>(i) + 1]; ++k)
                {
                    cooI[static_cast<std::size_t>(k)] = gi;
                    cooJ[static_cast<std::size_t>(k)] = static_cast<PetscInt>(colInd[static_cast<std::size_t>(k)]);
                }
            }
            PetscCallAbort(m_comm, MatSetPreallocationCOO(m_A, nnz, cooI.data(), cooJ.data()));
        }
        m_nnz = nnz;

        {
            PetscInt rs = 0, re = 0, cs = 0, ce = 0;
            PetscCallAbort(m_comm, MatGetOwnershipRange(m_A, &rs, &re));
            PetscCallAbort(m_comm, MatGetOwnershipRangeColumn(m_A, &cs, &ce));
            GISMO_ASSERT(rs == layout.rows.globalStart && re == layout.rows.globalStart + layout.rows.nOwned
                         && cs == layout.cols.globalStart && ce == layout.cols.globalStart + layout.cols.nOwned,
                         "gsPetscBackend::setStructure: PETSc's ownership ranges differ from the layout's.");
        }

        PetscCallAbort(m_comm, MatCreateVecs(m_A, &m_x, &m_b));

        m_rowIds.assign(layout.rows.l2g.begin(), layout.rows.l2g.end());
        m_nRowLocal = nRowLoc;
        m_nColLocal = nColLoc;
        m_nRowOwned = nRowOwn;
        m_nColOwned = nColOwn;
        m_rowGlobal = static_cast<PetscInt>(layout.rows.globalSize);
        m_colGlobal = static_cast<PetscInt>(layout.cols.globalSize);
        m_colStart  = static_cast<PetscInt>(layout.cols.globalStart);
        m_ownedCols.clear();
        for (PetscInt l = 0; l < nColLoc; ++l)
        {
            const std::int64_t g = layout.cols.l2g[static_cast<std::size_t>(l)];
            if (layout.cols.globalStart <= g && g < layout.cols.globalStart + layout.cols.nOwned)
                m_ownedCols.push_back(l);
        }

        // A VecScatter and not a ghosted Vec: VecGhost puts the owned block first,
        // but the local order interleaves owned and ghost indices. Scattering
        // with INSERT_VALUES / SCATTER_FORWARD puts entry l2g[l] of a Vec with the
        // column layout at position l, ghosts included.
        {
            std::vector<PetscInt> colIds(layout.cols.l2g.begin(), layout.cols.l2g.end());
            IS is = nullptr;
            PetscCallAbort(m_comm, ISCreateGeneral(PETSC_COMM_SELF, nColLoc, colIds.data(),
                                                   PETSC_COPY_VALUES, &is));
            PetscCallAbort(m_comm, VecCreateSeq(PETSC_COMM_SELF, nColLoc, &m_xseq));
            PetscCallAbort(m_comm, VecScatterCreate(m_x, is, m_xseq, nullptr, &m_scatter));
            PetscCallAbort(m_comm, ISDestroy(&is));
        }

        const std::vector<PetscScalar> zeros(static_cast<std::size_t>(nnz), PetscScalar(0));
        PetscCallAbort(m_comm, MatSetValuesCOO(m_A, zeros.data(), INSERT_VALUES));
        PetscCallAbort(m_comm, VecSet(m_b, PetscScalar(0)));
        m_key = key;
    }

    /// @brief Takes over the values and the right-hand side of the structure
    /// set last. Collective.
    ///
    /// \a values[k] is the value of the k-th entry of the compressed rows of the
    /// last setStructure(); \a rhs is the local right-hand side,
    /// <tt>rows.nLocal</tt> x 1, ghost rows included. The matrix values replace
    /// the previous ones (INSERT_VALUES): the contributions of the ranks to one
    /// entry are summed, not added to what was handed over before. The ghost
    /// entries of \a rhs are summed into their owners.
    /// Refuses (GISMO_ENSURE) a call before any setStructure() and sizes that do
    /// not match; the size checks are decided collectively. After the call the
    /// Mat and the right-hand side Vec are assembled. Cost O(nnz + rows.nLocal)
    /// plus the communication of the off-rank entries.
    void setValues(const std::vector<T> & values, const gsMatrix<T> & rhs)
    {
        ensureStructure("setValues");
        std::string err;
        if (static_cast<PetscCount>(values.size()) != m_nnz)
        {
            std::ostringstream os;
            os << values.size() << " values for a structure of " << m_nnz << " entries";
            err = os.str();
        }
        else if (rhs.rows() != m_nRowLocal || rhs.cols() != 1)
        {
            std::ostringstream os;
            os << "the right-hand side is " << rhs.rows() << " x " << rhs.cols()
               << ", expected " << m_nRowLocal << " x 1";
            err = os.str();
        }
        decide(err, "setValues");

        PetscCallAbort(m_comm, MatSetValuesCOO(m_A, values.data(), INSERT_VALUES));
        PetscCallAbort(m_comm, VecSet(m_b, PetscScalar(0)));
        PetscCallAbort(m_comm, VecSetValues(m_b, m_nRowLocal, m_rowIds.data(), rhs.data(), ADD_VALUES));
        PetscCallAbort(m_comm, VecAssemblyBegin(m_b));
        PetscCallAbort(m_comm, VecAssemblyEnd(m_b));
    }

    /// @brief The key of the last setStructure(), or all zeros before any. No
    /// key of an assembler is all zeros.
    const std::array<std::int64_t, 5> & heldKey() const { return m_key; }

    /// @brief The held matrix, owned by the back-end. Its row and column
    /// layout is the contiguous ownership of the layout's rows and columns.
    /// Valid until the next setStructure() or the destruction. Refuses
    /// (GISMO_ENSURE) a call before any setStructure().
    Mat matrix() const
    {
        ensureStructure("matrix");
        return m_A;
    }

    /// @brief The held right-hand side, owned by the back-end, with the row
    /// layout of matrix(). Valid until the next setStructure() or the
    /// destruction. Refuses (GISMO_ENSURE) a call before any setStructure().
    Vec rhs() const
    {
        ensureStructure("rhs");
        return m_b;
    }

    /// @brief Solves the held system with a KSP. Collective.
    ///
    /// The KSP is created at the first solve() after a setStructure() and
    /// configured by KSPSetFromOptions(): this is the single read of the KSP and
    /// PC options (-ksp_type, -pc_type, ...), so such options set after that
    /// point take effect only at the first solve() after the next accepted
    /// setStructure(). The Mat options are read once per accepted
    /// setStructure(), by MatSetFromOptions() before the COO preallocation.
    /// The operator is
    /// set again at every call. After a values-only setValues() PETSc sets the
    /// preconditioner up again, because the Mat has changed;
    /// <tt>-ksp_reuse_preconditioner</tt> suppresses this. The initial guess is zero.
    ///
    /// \a xloc is output only, <tt>cols.nLocal</tt> x 1 in local numbering
    /// (owned and ghost entries). Refuses (GISMO_ENSURE) a call before any
    /// setStructure() and a matrix that is not square or whose owned rows and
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
        ensureStructure("solve");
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
    /// before any setStructure() and a vector of the wrong size (decided
    /// collectively).
    T norm(const gsMatrix<T> & v) const
    {
        ensureStructure("norm");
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
    /// before any setStructure() and a \a x whose global size or owned range on
    /// any rank differs; the refusal is decided collectively, so it is raised
    /// on every rank.
    gsMatrix<T> localSolution(Vec x) const
    {
        ensureStructure("localSolution");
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

private:
    int commRank() const
    {
        int r = 0;
        MPI_Comm_rank(m_comm, &r);
        return r;
    }

    void ensureStructure(const char * caller) const
    {
        GISMO_ENSURE(m_A != nullptr, "gsPetscBackend::" << caller
                     << ": no structure is held; call setStructure() first.");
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

    // The rank-local checks of setStructure(); an empty string means valid.
    // Makes no collective call and never throws.
    template <class Layout>
    std::string checkStructure(const Layout & layout, const std::vector<std::int64_t> & rowPtr,
                               const std::vector<std::int64_t> & colInd) const
    {
        std::ostringstream os;
        const std::int64_t maxInt = std::numeric_limits<PetscInt>::max();
        const std::int64_t nR = layout.rows.nLocal, nC = layout.cols.nLocal;
        if (nR < 0 || nC < 0 || layout.rows.nOwned < 0 || layout.cols.nOwned < 0
            || layout.rows.nOwned > nR || layout.cols.nOwned > nC)
            os << "the local and owned sizes are inconsistent";
        else if (rowPtr.size() != static_cast<std::size_t>(nR) + 1)
            os << "rowPtr has " << rowPtr.size() << " entries, expected " << nR + 1;
        else if (rowPtr.front() != 0)
            os << "rowPtr[0] is " << rowPtr.front() << ", expected 0";
        else if (static_cast<std::int64_t>(colInd.size()) != rowPtr.back())
            os << "colInd has " << colInd.size() << " entries, but rowPtr ends at " << rowPtr.back();
        else if (rowPtr.back() > maxInt || layout.rows.globalSize > maxInt || layout.cols.globalSize > maxInt
                 || layout.rows.globalSize < 0 || layout.cols.globalSize < 0)
            os << "a global size or the number of nonzeros does not fit PetscInt (max " << maxInt << ")";
        else if (layout.rows.l2g.size() != static_cast<std::size_t>(nR)
                 || layout.cols.l2g.size() != static_cast<std::size_t>(nC))
            os << "l2g has the wrong size";
        else
        {
            for (std::int64_t i = 0; i < nR && os.tellp() == std::streampos(0); ++i)
            {
                if (rowPtr[static_cast<std::size_t>(i)] > rowPtr[static_cast<std::size_t>(i) + 1])
                    os << "rowPtr decreases at row " << i;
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
            for (std::size_t k = 0; k < colInd.size() && os.tellp() == std::streampos(0); ++k)
                if (colInd[k] < 0 || colInd[k] >= layout.cols.globalSize)
                    os << "column index " << colInd[k] << " of entry " << k << " is outside [0, "
                       << layout.cols.globalSize << ")";
        }
        return os.str();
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
        m_key = std::array<std::int64_t, 5>();
        m_nnz = 0;
    }

    MPI_Comm   m_comm;      ///< not owned
    int        m_commSize;
    std::array<std::int64_t, 5> m_key;

    Mat        m_A       = nullptr;
    Vec        m_x       = nullptr; ///< solution, column layout
    Vec        m_b       = nullptr; ///< right-hand side, row layout
    Vec        m_xseq    = nullptr; ///< local-order copy of a column-layout Vec
    VecScatter m_scatter = nullptr; ///< m_x -> m_xseq
    KSP        m_ksp     = nullptr;

    PetscCount m_nnz = 0;
    PetscInt   m_nRowLocal = 0, m_nColLocal = 0, m_nRowOwned = 0, m_nColOwned = 0;
    PetscInt   m_rowGlobal = 0, m_colGlobal = 0;
    PetscInt   m_colStart = 0; ///< cols.globalStart
    std::vector<PetscInt> m_rowIds;    ///< rows.l2g as PetscInt
    std::vector<PetscInt> m_ownedCols; ///< local indices of the owned columns
};

} // namespace gismo
