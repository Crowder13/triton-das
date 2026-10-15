// GCC 10 accepts -std=c++20, but libstdc++ gained std::bit_cast in GCC 11.
#pragma once

#include <cstring>
#include <type_traits>

#if !defined(__cpp_lib_bit_cast) || __cpp_lib_bit_cast < 201806L
namespace std {
template <class To, class From>
To bit_cast(const From &src) noexcept {
  static_assert(sizeof(To) == sizeof(From), "bit_cast requires equal sizes");
  static_assert(std::is_trivially_copyable<To>::value, "To must be trivially copyable");
  static_assert(std::is_trivially_copyable<From>::value, "From must be trivially copyable");
  To dst;
  __builtin_memcpy(&dst, &src, sizeof(To));
  return dst;
}
} // namespace std
#endif
