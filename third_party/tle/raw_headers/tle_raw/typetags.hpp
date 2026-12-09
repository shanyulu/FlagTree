#pragma once

#include "metatools.hpp"

namespace tle_raw::typetags
{
    class FromExpandedAtRawCall
    {
    public:

        template<typename T, typename = void, typename = void>
        struct CheckRequires
        {
            static constexpr bool satisfied = false;
        };

        template<typename T>
        struct CheckRequires<
            T,
            std::enable_if_t<std::is_base_of_v<FromExpandedAtRawCall, std::remove_cv_t<T>>>,
            std::void_t<
                typename tle_raw::metatools::Signature<
                    decltype(&std::remove_cv_t<T>::from_expanded)
                >::ret_type
            >
        >
        {
            static constexpr bool satisfied = true;
        };
    };

} // namespace tle_raw::typetags
