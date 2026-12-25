/** @file gsPetscBackend_.cpp

    @brief Explicit instantiation of gsPetscBackend.

    This file is part of the G+Smo library.

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.

    Author(s): Hugo Verhelst
*/

#include <gsCore/gsTemplateTools.h>

#include <gsPetsc/gsPetscBackend.h>
#include <gsPetsc/gsPetscBackend.hpp>

namespace gismo
{
CLASS_TEMPLATE_INST gsPetscBackend<PetscScalar>;
}
