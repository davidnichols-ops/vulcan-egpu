// vulcan-env.h — Shared runtime path discovery and DriverKit bundle ID helper
// for Vulcan command-line tools. Zero hardcoded user paths.
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <unistd.h>
#include <sys/stat.h>
#include <mach-o/dyld.h>
#include <CoreFoundation/CoreFoundation.h>

#define VULCAN_DEFAULT_DEXT_ID "com.davidnicholsops.vulcan.amdrx580"

static inline const char *vulcan_env_dext_id(void) {
    const char *env = getenv("VULCAN_DEXT_BUNDLE_ID");
    return (env && env[0]) ? env : VULCAN_DEFAULT_DEXT_ID;
}

static inline int vulcan_env_match_dext(CFTypeRef prop) {
    if (!prop || CFGetTypeID(prop) != CFStringGetTypeID()) return 0;
    CFStringRef expected = CFStringCreateWithCString(
        kCFAllocatorDefault, vulcan_env_dext_id(), kCFStringEncodingUTF8);
    if (!expected) return 0;
    int match = (CFStringCompare((CFStringRef)prop, expected, 0) == kCFCompareEqualTo);
    CFRelease(expected);
    return match;
}

static inline void vulcan_env_repo_root(char *out, size_t out_len) {
    const char *env = getenv("VULCAN_ROOT");
    if (env && env[0]) {
        snprintf(out, out_len, "%s", env);
        return;
    }
    char exe[PATH_MAX], resolved[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0 && realpath(exe, resolved) != NULL) {
        char cur[PATH_MAX];
        snprintf(cur, sizeof(cur), "%s", resolved);
        for (int depth = 0; depth < 8; depth++) {
            char *slash = strrchr(cur, '/');
            if (!slash || slash == cur) break;
            *slash = '\0';
            char probe[PATH_MAX];
            struct stat st;
            snprintf(probe, sizeof(probe), "%s/amd-bridge", cur);
            if (stat(probe, &st) == 0 && S_ISDIR(st.st_mode)) {
                snprintf(out, out_len, "%s", cur);
                return;
            }
        }
    }
    if (getcwd(out, out_len) == NULL) snprintf(out, out_len, ".");
}

static inline const char *vulcan_env_path(char *buf, size_t buf_len, const char *rel_path) {
    char root[PATH_MAX];
    vulcan_env_repo_root(root, sizeof(root));
    snprintf(buf, buf_len, "%s/%s", root, rel_path);
    return buf;
}
