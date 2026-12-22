/** @file gsPetscBackend.hpp

    @brief Implementation of gsPetscBackend, a distributed linear system on PETSc.

    This file is part of the G+Smo library.

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.

    Author(s): Hugo Verhelst
*/

#pragma once

#include <gsPetsc/gsPetscBackend.h>
#include <gsParallel/gsOpenMP.h>

namespace gismo
{

template <class T>
gsPetscBackend<T>::gsPetscBackend(MPI_Comm comm)
{
    PetscBool inited = PETSC_FALSE;
    PetscInitialized(&inited);
    GISMO_ENSURE(inited == PETSC_TRUE,
                 "gsPetscBackend::gsPetscBackend: PETSc is not initialised; call PetscInitialize() first.");
    GISMO_ENSURE(comm != MPI_COMM_NULL, "gsPetscBackend::gsPetscBackend: the communicator is MPI_COMM_NULL.");
    // Assigned after the refusals: constructing a gsMpiComm calls MPI, which aborts before MPI_Init.
    m_comm = gsMpiComm(comm);
}

template <class T>
gsPetscBackend<T>::~gsPetscBackend()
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

template <class T>
Mat gsPetscBackend<T>::matrix() const
{
    ensureMat("matrix");
    flush();
    return m_A;
}

template <class T>
Vec gsPetscBackend<T>::rhs() const
{
    ensureMat("rhs");
    flush();
    return m_b;
}

template <class T>
bool gsPetscBackend<T>::solve(gsMatrix<T> & xloc)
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
    else
        PetscCallAbort(m_comm, KSPSetOperators(m_ksp, m_A, m_A));
    PetscCallAbort(m_comm, KSPSolve(m_ksp, m_b, m_x));

    KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
    PetscCallAbort(m_comm, KSPGetConvergedReason(m_ksp, &reason));
    // The reason is the same on every rank in practice; reducing it makes the
    // return value identical by construction.
    int ok = (reason >= 0) ? 1 : 0;
    if (!m_comm.min(ok))
        return false;
    gather(m_x, xloc);
    return true;
}

template <class T>
T gsPetscBackend<T>::norm(const gsMatrix<T> & v) const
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

    PetscReal local = 0;
    for (const PetscInt l : m_ownedCols)
        local += static_cast<PetscReal>(v(l, 0) * v(l, 0));
    const PetscReal global = m_comm.sum(local);
    return static_cast<T>(std::sqrt(global));
}

template <class T>
gsMatrix<T> gsPetscBackend<T>::localSolution(Vec x) const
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

template <class T>
void gsPetscBackend<T>::initLayout(int commSize, const IndexPart & rows, const IndexPart & cols, index_t numRhs)
{
    GISMO_ENSURE(numRhs == 1,
                 "gsPetscBackend::setLayout: " << numRhs << " right-hand sides requested, but "
                 "this back-end holds exactly one.");
    // The communicator size is the same on all ranks: the refusal needs no reduction.
    GISMO_ENSURE(commSize == m_comm.size(),
                 "gsPetscBackend::setLayout: the layout is distributed over a communicator "
                 "of size " << commSize << ", but this back-end lives on one of size "
                 << m_comm.size() << ".");

    // Rank-local checks: they make no collective call and never throw.
    std::ostringstream os;
    const std::int64_t maxInt = std::numeric_limits<PetscInt>::max();
    const std::int64_t maxLoc = std::min<std::int64_t>(maxInt, std::numeric_limits<std::int32_t>::max());
    const std::int64_t nR = rows.nLocal, nC = cols.nLocal;
    if (nR < 0 || nC < 0 || rows.nOwned < 0 || cols.nOwned < 0
        || rows.nOwned > nR || cols.nOwned > nC)
        os << "the local and owned sizes are inconsistent";
    else if (nR > maxLoc || nC > maxLoc)
        os << "a local size does not fit a 32-bit integer and PetscInt (max " << maxLoc << ")";
    else if (rows.globalSize > maxInt || cols.globalSize > maxInt
             || rows.globalSize < 0 || cols.globalSize < 0)
        os << "a global size does not fit PetscInt (max " << maxInt << ")";
    else if (rows.l2g.size() != static_cast<std::size_t>(nR)
             || cols.l2g.size() != static_cast<std::size_t>(nC))
        os << "l2g has the wrong size";
    else
    {
        for (std::int64_t i = 0; i < nR && os.tellp() == std::streampos(0); ++i)
        {
            const std::int64_t g = rows.l2g[static_cast<std::size_t>(i)];
            if (g < 0 || g >= rows.globalSize)
                os << "row index " << g << " of local row " << i << " is outside [0, "
                   << rows.globalSize << ")";
        }
        for (std::int64_t l = 0; l < nC && os.tellp() == std::streampos(0); ++l)
        {
            const std::int64_t g = cols.l2g[static_cast<std::size_t>(l)];
            if (g < 0 || g >= cols.globalSize)
                os << "column index " << g << " of local column " << l << " is outside [0, "
                   << cols.globalSize << ")";
        }
    }
    std::string err = os.str();

    // Ownership checks. Collective: one exclusive scan and one sum of the owned
    // counts (rows, cols), made on every rank even when the local checks failed.
    std::int64_t owned[2] = { rows.nOwned, cols.nOwned };
    std::int64_t before[2] = { 0, 0 }, total[2] = { owned[0], owned[1] };
    MPI_Exscan(owned, before, 2, MPI_INT64_T, MPI_SUM, m_comm);
    m_comm.sum(total, 2);
    if (m_comm.rank() == 0)
        before[0] = before[1] = 0; // undefined on rank 0 after MPI_Exscan
    if (err.empty())
    {
        if (before[0] != rows.globalStart || total[0] != rows.globalSize
            || before[1] != cols.globalStart || total[1] != cols.globalSize)
            err = "the owned ranges are not contiguous in the rank order of this communicator "
                  "or do not add up to the global sizes";
    }
    decide(err, "setLayout");

    // Validated: from here on the held state is replaced.
    destroyHeld();
    m_contract = Contract::layout;
    const PetscInt nRowLoc = static_cast<PetscInt>(rows.nLocal);
    const PetscInt nColLoc = static_cast<PetscInt>(cols.nLocal);
    m_nRowLocal = nRowLoc;
    m_nColLocal = nColLoc;
    m_nRowOwned = static_cast<PetscInt>(rows.nOwned);
    m_nColOwned = static_cast<PetscInt>(cols.nOwned);
    m_rowGlobal = static_cast<PetscInt>(rows.globalSize);
    m_colGlobal = static_cast<PetscInt>(cols.globalSize);
    m_rowStart  = static_cast<PetscInt>(rows.globalStart);
    m_colStart  = static_cast<PetscInt>(cols.globalStart);
    m_rowIds.assign(rows.l2g.begin(), rows.l2g.end());
    m_colIds.assign(cols.l2g.begin(), cols.l2g.end());
    m_ownedCols.clear();
    for (PetscInt l = 0; l < nColLoc; ++l)
    {
        const std::int64_t g = cols.l2g[static_cast<std::size_t>(l)];
        if (cols.globalStart <= g && g < cols.globalStart + cols.nOwned)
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

template <class T>
void gsPetscBackend<T>::finalizePattern()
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
    int code = grown ? 1 : 0;
    if (w > static_cast<std::int64_t>(std::numeric_limits<PetscCount>::max()))
        code = 2;
    const int any = m_comm.max(code);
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

template <class T>
void gsPetscBackend<T>::zero()
{
    ensureLayout("zero");
    std::fill(m_values.begin(), m_values.end(), T(0));
    std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
    markMatPending();
    markRhsPending();
}

template <class T>
void gsPetscBackend<T>::zeroRhs()
{
    ensureLayout("zeroRhs");
    std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
    markRhsPending();
}

template <class T>
void gsPetscBackend<T>::clear()
{
    ensureLayout("clear");
    PetscCallAbort(m_comm, KSPDestroy(&m_ksp));
    PetscCallAbort(m_comm, MatDestroy(&m_A));
    std::vector<std::int64_t>().swap(m_rowPtr);
    std::vector<std::int32_t>().swap(m_colLoc);
    std::vector<T>().swap(m_values);
    std::fill(m_rhsLoc.begin(), m_rhsLoc.end(), T(0));
    resetPatternLists();
    m_matPending.store(false, std::memory_order_relaxed);
    // The Vec b survives clear(): the zeroed right-hand side still has to reach it.
    markRhsPending();
}

template <class T>
void gsPetscBackend<T>::finalize()
{
    ensureMat("finalize");
    flush();
}

template <class T>
void gsPetscBackend<T>::updateGhosts(gsMatrix<T> & xloc) const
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

template <class T>
void gsPetscBackend<T>::pushPattern(const index_t * rows, index_t nr, const index_t * cols, index_t nc)
{
    GISMO_ASSERT(m_contract == Contract::layout, "gsPetscBackend::pushPattern: call setLayout() first.");
    for (index_t i = 0; i < nr; ++i)
        GISMO_ASSERT(0 <= rows[i] && rows[i] < m_nRowLocal, "gsPetscBackend::pushPattern: row index out of range.");
    for (index_t j = 0; j < nc; ++j)
        GISMO_ASSERT(0 <= cols[j] && cols[j] < m_nColLocal, "gsPetscBackend::pushPattern: column index out of range.");

    // Appends the block [nr, nc, rows..., cols...] to the stream dst.
    // Amortised O(nr + nc): the stream grows geometrically through push_back.
    // An exact-size reserve per block would reallocate on every call and make
    // the pattern pass quadratic in the number of blocks.
    const auto appendBlock = [rows, nr, cols, nc](std::vector<std::int32_t> & dst)
    {
        dst.push_back(static_cast<std::int32_t>(nr));
        dst.push_back(static_cast<std::int32_t>(nc));
        for (index_t i = 0; i < nr; ++i)
            dst.push_back(static_cast<std::int32_t>(rows[i]));
        for (index_t j = 0; j < nc; ++j)
            dst.push_back(static_cast<std::int32_t>(cols[j]));
    };

    const std::size_t t = static_cast<std::size_t>(omp_get_thread_num());
    if (omp_get_level() > 1 || t >= m_thPattern.size())
    {
#pragma omp critical(gsPetscBackend_pattern)
        appendBlock(m_ovPattern);
    }
    else
        appendBlock(m_thPattern[t]);
}

template <class T>
void gsPetscBackend<T>::push(const index_t * rows, index_t nr, const index_t * cols, index_t nc, const T * Ke)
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

template <class T>
void gsPetscBackend<T>::pushRhs(const index_t * rows, index_t nr, const T * fe, index_t rhsCol)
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

template <class T>
template<typename U, typename std::enable_if<gismo::is_autodiff_type<U>::value, int>::type>
void gsPetscBackend<T>::atomicAdd(U & target, const U val)
{
#   pragma omp critical(gsPetscBackend_accumulate)
    target += val;
}

template <class T>
template<typename U, typename std::enable_if<!gismo::is_autodiff_type<U>::value, int>::type>
void gsPetscBackend<T>::atomicAdd(U & target, const U val)
{
#   pragma omp atomic update
    target += val;
}

template <class T>
void gsPetscBackend<T>::markMatPending() const
{
    if (!m_matPending.load(std::memory_order_relaxed))
        m_matPending.store(true, std::memory_order_relaxed);
}

template <class T>
void gsPetscBackend<T>::markRhsPending() const
{
    if (!m_rhsPending.load(std::memory_order_relaxed))
        m_rhsPending.store(true, std::memory_order_relaxed);
}

template <class T>
void gsPetscBackend<T>::resetPatternLists()
{
    m_thPattern.clear();
    m_thPattern.resize(static_cast<std::size_t>(std::max(1, std::max(omp_get_max_threads(), omp_get_num_procs()))));
    std::vector<std::int32_t>().swap(m_ovPattern);
}

template <class T>
void gsPetscBackend<T>::flush() const
{
    int any[2] = {m_matPending.load(std::memory_order_relaxed) ? 1 : 0,
                  m_rhsPending.load(std::memory_order_relaxed) ? 1 : 0};
    m_comm.max(any, 2);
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

template <class T>
void gsPetscBackend<T>::ensureLayout(const char * caller) const
{
    GISMO_ENSURE(m_contract == Contract::layout, "gsPetscBackend::" << caller
                 << ": no layout is held; call setLayout() first.");
}

template <class T>
void gsPetscBackend<T>::ensureMat(const char * caller) const
{
    ensureLayout(caller);
    GISMO_ENSURE(m_A != nullptr, "gsPetscBackend::" << caller
                 << ": no matrix is held; call finalizePattern() first.");
}

template <class T>
void gsPetscBackend<T>::decide(const std::string & localError, const char * caller) const
{
    int bad = localError.empty() ? 0 : 1;
    const int any = m_comm.max(bad);
    GISMO_ENSURE(!any, "gsPetscBackend::" << caller << ": "
                 << (bad ? localError : std::string("refused on another rank")) << ".");
}

template <class T>
void gsPetscBackend<T>::gather(Vec x, gsMatrix<T> & out) const
{
    PetscCallAbort(m_comm, VecScatterBegin(m_scatter, x, m_xseq, INSERT_VALUES, SCATTER_FORWARD));
    PetscCallAbort(m_comm, VecScatterEnd(m_scatter, x, m_xseq, INSERT_VALUES, SCATTER_FORWARD));
    const PetscScalar * a = nullptr;
    PetscCallAbort(m_comm, VecGetArrayRead(m_xseq, &a));
    out = gsAsConstVector<T>(a, static_cast<unsigned>(m_nColLocal));
    PetscCallAbort(m_comm, VecRestoreArrayRead(m_xseq, &a));
}

template <class T>
void gsPetscBackend<T>::destroyHeld()
{
    PetscCallAbort(m_comm, KSPDestroy(&m_ksp));
    PetscCallAbort(m_comm, VecScatterDestroy(&m_scatter));
    PetscCallAbort(m_comm, VecDestroy(&m_xseq));
    PetscCallAbort(m_comm, VecDestroy(&m_x));
    PetscCallAbort(m_comm, VecDestroy(&m_b));
    PetscCallAbort(m_comm, MatDestroy(&m_A));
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

} // namespace gismo
