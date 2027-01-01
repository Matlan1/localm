# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the programs come from that test, check and build code."""

SITES = {
    "cargo": "rustup.rs", "rustfmt": "rustup.rs", "go": "go.dev/dl", "gofmt": "go.dev/dl", "golangci-lint": "golangci-lint.run",
    "npm": "nodejs.org", "yarn": "yarnpkg.com", "pnpm": "pnpm.io", "bun": "bun.sh", "deno": "deno.com",
    "mvn": "maven.apache.org", "maven": "maven.apache.org", "gradle": "gradle.org", "javac": "adoptium.net",
    "dotnet": "dotnet.microsoft.com", "cmake": "cmake.org", "ctest": "cmake.org", "gcc": "gcc.gnu.org", "clang": "llvm.org",
    "clang-format": "llvm.org", "clang-tidy": "llvm.org", "meson": "mesonbuild.com", "php": "php.net", "composer": "getcomposer.org", "ruby": "ruby-lang.org", "make": "gnu.org/software/make",
    "shellcheck": "shellcheck.net", "shfmt": "github.com/mvdan/sh", "bats": "github.com/bats-core/bats-core", "invoke-pester": "pester.dev", "pwsh": "github.com/PowerShell/PowerShell", "git": "git-scm.com",
}


def comes_from(program: str) -> str:
    """The sentence that says where *program* comes from, "" when that is not known."""
    return f" It comes from {SITES[program]}." if program in SITES else ""
