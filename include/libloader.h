#pragma once

#include "fmt/format.h"
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
inline constexpr const char *TWIST_LIB_EXT = ".dll";
#else
inline constexpr const char *TWIST_LIB_EXT = ".so";
#endif

#if __has_include(<dlfcn.h>)
#include <dlfcn.h>
#else

// This code is directly copied from https://github.com/dlfcn-win32/dlfcn-win32/
// all credit goes to them

#if defined(DLFCN_WIN32_SHARED)
#if defined(DLFCN_WIN32_EXPORTS)
#define DLFCN_EXPORT __declspec(dllexport)
#else
#define DLFCN_EXPORT __declspec(dllimport)
#endif
#else
#define DLFCN_EXPORT
#endif

/* Relocations are performed when the object is loaded. */
#define RTLD_NOW 0

/* Relocations are performed at an implementation-defined time.
 * Windows API does not support lazy symbol resolving (when first reference
 * to a given symbol occurs). So RTLD_LAZY implementation is same as RTLD_NOW.
 */
#define RTLD_LAZY RTLD_NOW

/* All symbols are available for relocation processing of other modules. */
#define RTLD_GLOBAL (1 << 1)

/* All symbols are not made available for relocation processing by other modules. */
#define RTLD_LOCAL (1 << 2)

/* These two were added in The Open Group Base Specifications Issue 6.
 * Note: All other RTLD_* flags in any dlfcn.h are not standard compliant.
 */

/* The symbol lookup happens in the normal global scope. */
#define RTLD_DEFAULT ((void *)0)

/* Specifies the next object after this one that defines name. */
#define RTLD_NEXT ((void *)-1)

/* Structure filled in by dladdr() */
typedef struct dl_info
{
    const char *dli_fname; /* Filename of defining object (thread unsafe and reused on every call to dladdr) */
    void *dli_fbase;       /* Load address of that object */
    const char *dli_sname; /* Name of nearest lower symbol */
    void *dli_saddr;       /* Exact value of nearest symbol */
} Dl_info;

/* Open a symbol table handle. */
DLFCN_EXPORT void *dlopen(const char *file, int mode);

/* Close a symbol table handle. */
DLFCN_EXPORT int dlclose(void *handle);

/* Get the address of a symbol from a symbol table handle. */
DLFCN_EXPORT void *dlsym(void *handle, const char *name);

/* Get diagnostic information. */
DLFCN_EXPORT char *dlerror(void);

/* Translate address to symbolic information (no POSIX standard) */
DLFCN_EXPORT int dladdr(const void *addr, Dl_info *info);
#endif

namespace TWIST
{
    using LibHandle = std::shared_ptr<void>;

    /// @brief Open a compiled model shared library with reference-counted RAII ownership.
    /// @param path Filesystem path to the compiled shared library (.so or .dll).
    /// @return Non-null shared handle that calls dlclose() when the last owner is destroyed.
    /// @throws std::runtime_error if the library cannot be opened.
    inline LibHandle open_shared_library(const std::string &path)
    {
        void *raw = dlopen(path.c_str(), RTLD_LAZY);
        if (raw == nullptr) {
            const char *err = dlerror();
            throw std::runtime_error(fmt::format("Failed to open shared library '{}': {}", path, err ? err : "unknown error"));
        }
        return LibHandle(raw, [](void *handle) {
            if (handle != nullptr) {
                dlclose(handle);
            }
        });
    }

    /// @brief Resolve a C symbol from a loaded shared library handle.
    /// @tparam FuncT Target function pointer type.
    /// @param handle Loaded shared library handle.
    /// @param symbol_name Null-terminated C symbol name.
    /// @param required When true, throws std::runtime_error if the symbol is missing.
    /// @return Resolved function pointer (or nullptr when required is false and missing).
    template <typename FuncT>
    inline FuncT load_symbol(const LibHandle &handle, const char *symbol_name, const bool required = true)
    {
        if (!handle) {
            throw std::runtime_error(fmt::format("Cannot resolve symbol '{}' from null library handle", symbol_name));
        }
        void *sym = dlsym(handle.get(), symbol_name);
        if (required && (sym == nullptr)) {
            throw std::runtime_error(fmt::format("Required symbol '{}' not found in model library", symbol_name));
        }
        return (FuncT)sym;
    }
} // namespace TWIST