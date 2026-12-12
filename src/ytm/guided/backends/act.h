#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#endif

#define NORM ((float)CLAUSES_PER_CLASS / (NEGATIVE_CLAUSES ? 2.0f : 1.0f))
