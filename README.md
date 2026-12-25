# gsModule
This is a template repository for starting new submodules


# Table of contents
- [1. Introduction](#introduction)
- [2. How to use the submodules](#paragraph1)
    * [2.1. Directory structure](#subparagraph1)
    * [2.2. Inserting the module to the PR testing framework](#subparagraph2)
    * [2.3. Adding unittests](#subparagraph3)  
- [3. FAQ](#faq)

## Introduction <a name="introduction"></a>
- Download (Either with the flag or in the txt file; optionally with HASH tag)
- Stored in optional/
- Locally also possible (without using e.g. github.com/gismo/gsModule.git)
- For having a github backup in github.com/gismo/ --> Contact gismo@inria.fr

## How to use the submodules <a name="paragraph1"></a>
As given in CMakeList.txt:

### Directory structure <a name="subparagraph1"></a>
- Examples are stored in examples and can be run inside in build folder
- The same for filedata
- Source and Header files are in ...
- To include the header file, use eg. #include<src/gsHeader2.h>

### Inserting the module to the CI/PR testing framework <a name="subparagraph2"></a>
- TODO

### Adding unittests <a name="subparagraph3"></a>
- TODO

## gsPetscBackend

`#include <gsPetsc/gsPetscBackend.h>`: a distributed linear system on PETSc. An assembler pushes element matrices
and vectors into it from all OpenMP threads; it stores them in a PETSc AIJ Mat and Vec and solves with a KSP that is
configured through the PETSc options database (`-ksp_type`, `-pc_type`, ...).

- `T` must be `PetscScalar`, and PETSc must be initialised before construction. Destroy the back-end before
  `PetscFinalize()`.
- `solve()` returns whether the KSP converged, the same on every rank. An error inside PETSc aborts every rank.
- The Mat, its pattern and the KSP are kept when only values change. See the class documentation for the full contract,
  the memory use and what is not implemented yet.

## Frequently asked questions <a name="faq"></a>
- Dependency of other submodules (TODO)
- What happens when stable gets a PR and my module is not anymore working?
- ...
