#pragma once

#ifdef __MUSACC__
#  include <murand_kernel.h>
#endif

namespace ctranslate2 {
  namespace cuda {

#ifdef __MUSACC__
    murandStatePhilox4_32_10_t* get_curand_states(size_t num_states);
#endif
    void free_curand_states();

  }
}
