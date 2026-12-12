# nanobind 3.1.0, pinned to the EXACT commit this repository's submodules carry.
#
# WHY THIS IS PACKAGED HERE rather than taken from nixpkgs: under SKBUILD, both
# Dr.Jit's and Mitsuba's CMake (via `ext/cmake-defaults`) locate nanobind by
# running `python -m nanobind --cmake_dir` and then `find_package(nanobind
# CONFIG REQUIRED)` -- i.e. the PYTHON PACKAGE is the source of truth for the
# headers and CMake machinery, and the vendored `ext/nanobind` submodule is
# IGNORED on that path. `pyproject.toml` pins `nanobind==3.1.0`; packaging the
# same commit the submodules point at (the gitlink shared with
# the selected Dr.Jit revision) makes the package and the gitlinks byte-identical,
# so there is no version to reconcile.
#
# The rev is what `ext/nanobind` (and `ext/drjit/ext/nanobind`) resolve to at
# this repository's HEAD -- if those gitlinks move, move this with them.
#
# This is a headers+CMake package (`wheel.platlib = false`): nothing is
# compiled into it. The COMPILED half of split mode is `nanobind-backend.nix`,
# built from the same checkout.
{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  scikit-build-core,
  cmake,
  ninja,
}:

buildPythonPackage (finalAttrs: {
  pname = "nanobind";
  version = "3.1.0";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "wjakob";
    repo = "nanobind";
    # Both projects require 3.1.0 in their pyproject.toml files.
    rev = "68480a9e6883bb1bf65e1925423321e2a89d07f9";
    # ext/robin_map -- nanobind's internal hash table, required by consumers'
    # builds through the CMake config's include paths.
    fetchSubmodules = true;
    hash = "sha256-k7TIsx+BcOaZKC01cMs4ZqCWG2uWbx1TkilbMq1qkdI=";
  };

  build-system = [ scikit-build-core ];

  nativeBuildInputs = [
    cmake
    ninja
  ];

  # scikit-build-core drives CMake itself; the cmake setup hook would try to
  # configure a second time in the wrong directory and abort the build.
  dontUseCmakeConfigure = true;

  pythonImportsCheck = [ finalAttrs.pname ];

  meta = {
    description = "Tiny and efficient C++/Python bindings";
    homepage = "https://github.com/wjakob/nanobind";
    license = lib.licenses.bsd3;
    platforms = lib.platforms.all;
    sourceProvenance = with lib.sourceTypes; [ fromSource ];
  };
})
