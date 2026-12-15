# The hsr port stack

The optional CUDA scene parameter `material_thread_reordering` groups rays by
the hit material when OptiX thread reordering is requested. The Nix build
applies `nix/drjit-optix-sbt-coherence-hint.patch` to the pinned Dr.Jit sources.
Other builds need the same patch and a rebuilt Dr.Jit to enable this option.
The default trace path uses the original Dr.Jit API.

Stacked branches, bottom to top (`git config rebase.updateRefs` is ON in this
repo, so a rebase of an upper branch drags every stacked ref below it):

| branch | contents | moves when |
|---|---|---|
| `upstream-master` | pinned upstream `origin/master` (3989175f at creation). **Exists only as `refs/remotes/origin/upstream-master`** -- there is no local branch by this name, so step 1 below moves the REMOTE ref | we deliberately re-pin |
| `pr/1885` | mitsuba3 PR #1885 head, verbatim (`origin/field`, e004b772) | upstream pushes to the PR |
| `pr/1885-fixes` | `pr/1885` + a merge of `upstream-master` with conflicts resolved + adaptation commits (nanobind-3 / Dr.Jit-traversal updates ported onto the PR's replacement files) | either parent moves |
| `hsr/master-port` | the port work: the P1-P8 clusters, as stacked `hsr/*` topic branches collapse into it | development |
| `hsr/integration` | **THE CONSUMED BRANCH** -- what the Handheld-Multi-Frame-Super-Resolution flake builds against, and what is normally checked out here. Carries `hsr/master-port` plus the nix packaging | development |
| `hsr/blender-parity` | the Blender/Cycles parity work (path-space regularization, sampler changes). Tracked in the HSR repo by `blender_render/MITSUBA_COMPARISON_STATUS.md` | development |

## Branch census (measured 2026-09-06)

**Counted by PATCH-ID (`git cherry hsr/integration <branch>`), never by
`git rev-list --count`.** These branches are rebased, so a SHA count reports
absorbed work as outstanding: `feat/nix` reads 2 commits ahead by SHA and
**0** by patch-id, and `hsr/blender-parity` reads 85 against 80. Use
`git cherry` for any retire/keep decision.

| branch | patches not in `hsr/integration` | note |
|---|---|---|
| `hsr/blender-parity` | 80 | the only large independent line |
| `hsr/master-port` | 12 | tip of the nested port chain |
| `pr/1885-fixes` | 2 | live: the upstream-tracking layer, NOT dead despite being nearly absorbed |
| `pr/1885` | 0 | live: strict ancestor of `hsr/integration`; exists to be re-pinned when the PR moves |
| `master` | 0 | tracks `origin/master` |

The port branches nest strictly, which is what "split into stacked topic
branches as clusters land" produces when the lower layers are never swept:
`pr/1885-fixes` (2) is a subset of `hsr/embree-eval` (9), which is a subset of
`hsr/master-port` (12). **Absorbed is not the same as retirable**: `pr/1885`
and `pr/1885-fixes` contribute nothing new to `hsr/integration` and are still
load-bearing, because the refresh procedure below re-pins them.

## Refresh procedure

The merge commit in `pr/1885-fixes` must NOT be replayed by a flattening
rebase. When a lower layer moves:

1. Re-pin: `git fetch origin master field`, move `upstream-master` / `pr/1885`.
2. On `pr/1885-fixes`: `git merge upstream-master` (and/or `git merge pr/1885`).
   `rerere` is enabled and has recorded every resolution of the initial merge,
   so unchanged conflicts resolve themselves; only genuinely new conflicts ask
   for work.
3. On `hsr/master-port`: `git rebase pr/1885-fixes`. With `rebase.updateRefs`
   on, any stacked `hsr/*` topic branches that are ancestors of the tip are
   updated in the same pass.

## Why the fixes layer is a merge, not a rebase

The PR's 37 commits patch pre-rewrite code that its own later commits
re-adapt; replaying them onto master means resolving 37 intermediate states
where only the final one survives. The merge resolves the FINAL states once,
`rerere` makes it repeatable, and the result is exactly what a PR author
pushes to make a stale PR mergeable -- so the fixes layer is contributable to
the PR as-is. History stays intact one layer down in `pr/1885`.

## Build status

COMPILES, including the full P1-P8 feature port (see PORT_LOG.md).
`nix build '.?submodules=1#mitsuba'` from this branch builds all
three default variants (scalar_rgb, cuda_ad_rgb, cuda_ad_spectral) and the
full fields plugin set, including the ported math plugin. The dependency
triplet (drjit==1.6.0.dev1 at de73a6a2, nanobind==3.0.0 + nanobind-backend
1.0.0 at backend-v1.0.0, split mode ON) is packaged IN-REPO -- root flake.nix
+ nix/ -- so the stack is self-hosting. That packaging originated on a
`feat/nix` layer, which is now RETIRED: `hsr/integration` carries six of its
eight files byte-identical and has moved AHEAD on `flake.nix` and
`nix/mitsuba.nix`, so the layer was superseded rather than merely merged. One compile fix was needed on top of the read-only
adaptation: nanobind 3 added a str_hash argument to detail::ticket, which
the PR's 39 hand-rolled ticket sites in field_v.cpp predate (see the
`field_v.cpp: pass the str_hash argument` commit).

## docstr.h regeneration

CURRENT as of the P9 + kd-tree-fix headers (regenerated 2026-09-03, same
recipe, same determinism check -- two runs byte-identical, zero fatals,
the same ~23 tolerated non-fatal drjit template errors). That diff was
exactly 2 hunks, both the port's own header surface, no identifier added
or removed: `Sampler::current_sample_index` (P9 made it public and
carried the fork's expanded doc comment -- wavefront lane/pass indexing,
why it is public) and `Shape::ray_intersect_preliminary_scalar` (the
kd-tree prim-index fix 88fd5037 documented the new `prim_index`
argument). Neither entry is referenced by any Python binding. Earlier
regens: first DONE 2026-09-02 at 0cba523f; regenerated over the P1-P8
headers 2026-09-03 at f00ad838 (that diff was the P1-P8 header surface
-- RayMask values, Shape/Scene/MergeKey/InstanceEntry/
SurfaceInteraction/RayDifferential additions, the rewritten BSDFSample3::
sampled_roughness_squared entry -- with no identifier removed; the four
bindings that had carried literal docstrings switched to `D(...)`).
Replicated the CMake `docstrings` target by hand: `resources/mkdocs.py`
run with the built env's python plus nix-provided clang bits
(`python3Packages.clang` 21.1.8 for `clang.cindex`, `LIBCLANG_PATH` →
libclang.so from `llvmPackages.libclang.lib`, `LLVM_DIR_PATH` →
`llvmPackages.libcxx.dev` for the `-stdlib=libc++` headers,
`CLANG_INCLUDE_DIR` → the clang resource dir, `CPP_INCLUDE_DIRS` →
`glibc.dev` + the env's `python3.14` includes — the latter two are what
the script's `/usr`-centric probing cannot find on NixOS). Inputs matched
the target: `-std=c++17 -stdlib=libc++ -ferror-limit=100000`, all
`MI_ENABLE_*=1`, repo + ext/{tinyformat,nanobind(+robin_map),nanogui,
struct-jit,drjit(+drjit-core,nanothread)} include dirs, a
`mitsuba/core/config.h` generated by `resources/configure.py` from the
default five-variant `mitsuba.conf`, and the `core`/`render`/`ui` headers
(fwd.h excluded except `render/fwd.h`). Zero fatal diagnostics; ~23
non-fatal drjit template errors (tolerated by design, hence
`-ferror-limit`). Two runs are byte-identical.

Diff vs the committed (merge-resolved) docstr.h: 8 hunks, 4 identifiers
added, 9 removed, nothing else moved. Classified, each hunk verified
against header history:

- **(a) upstream churn — upstream's own docstr.h was already stale**: all
  five `Mesh` hunks (`Part_label` rewrap, `m_bbox` wording, new
  `m_bbox_valid`, `write_ply` bbox paragraph, `recompute_bbox` period —
  mesh.h is byte-identical to upstream 3989175f, which never regenerated)
  and the `TraversalCallback_put_py_object` rewrite (upstream 33cbdad2
  changed the object.h comment, introducing the literal typo "funcdtion",
  which the regenerated entry now faithfully carries).
- **(b) the port's own header edits**: `{Field,SurfaceField,VolumeField}`
  lose empty `traverse_1_cb_{ro,rw}` slots and gain `traverse_cb` — the
  adaptation commit `4d343b24` redefined `MI_TRAVERSE_CB` in core/fwd.h
  for the reworked Dr.Jit traversal (field.h itself is untouched vs the
  PR head).
- **(a/merge) PR-side churn**: three empty `Volume_{5,6,7}` overload
  slots vanish — present in upstream's docstr.h, absent from the PR's;
  the merged field-rework headers no longer produce those name
  collisions.

No binding references any removed identifier (`traverse_1_cb`,
`D(Volume...)`, `DOC(Volume...)`: zero hits in src/). Bindings reference
docstrings via `D()` → `DOC(mitsuba, ...)` from
include/mitsuba/python/python.h.

## Python test suite

Re-run 2026-09-03 on the P9 (path-space regularization) port, same harness:
**36 failed, 3470 passed, 238 skipped** -- failure set again identical to the
four triaged rows below. P9's test_regularization.py accounts for +15 of the
+16 passes over the figure recorded below; a same-day independent run of the
P1-P8 build counted 3455 passed, consistent with exactly +15, so the one-test
discrepancy is between the two P1-P8 counts, not a P9 effect.

Re-run 2026-09-03 on the completed P1-P8 port (same harness): **36 failed,
3454 passed, 238 skipped**. The failure set is IDENTICAL to the 2026-09-02
baseline below -- every entry matches one of the four triaged rows, none is
new -- and the ~170 added passes are the ported test files (P2 bsdf suites,
P3 emitters, P4 specfilm/blackman_harris/texture_bitmap, P5/P6 integrator
suites, P7 merge tests, P8 ray-differential scale). One test needed a
port-side adaptation, found by this run and fixed in the same commit:
upstream's `test_interaction::test02` asserts the exact
SurfaceInteraction repr string, which now carries P2's `min_alpha` field
(37th failure on the first pass; the expected string gained
`min_alpha=0`). Two P7-exposed failures were found and fixed BEFORE this
run at a524be12: upstream's `m_silhouette_sampling_weight` was
uninitialized on the direct `Mesh(name, ...)` construction path, made
load-bearing by the P7 MergeKey (test_mesh_build test13/test14).

Baseline run 2026-09-02, pre-port (recorded for the triage table): built
package mitsuba 3.10.0.dev1, writable
overlay of the installed tree on PYTHONPATH, `util.py::find_resource` patched
to walk up from cwd, executed from the repo root: **36 failed, 3284 passed,
215 skipped in 527s**. All 36 failures triaged; **none is a port regression**
-- every one is either a deliberate build-configuration consequence or a
pre-existing upstream defect that the configuration exposes. Verdicts were
established by re-running representative tests and by probes, not by reading
alone.

| # | failures | cause | evidence | verdict |
|---|---|---|---|---|
| 31 | test_bsplinecurve (6), test_linearcurve (7), test_sdfgrid (4), test_instance (9), test_ellipsoidsmesh::test02 (1), test_mesh_shading::test06_instanced (2), test_renders instancing + various_shapes (2) | `MI_ENABLE_EMBREE=false` (nix/mitsuba.nix): curves/sdfgrid refuse scalar variants without Embree, and the native kd-tree refuses `instance` | error text says so explicitly ("only available with Embree in scalar variants!", "Rebuild Mitsuba with Embree enabled"); flag confirmed in nix/mitsuba.nix; representative re-runs reproduce | config (deliberate) |
| 3 | test_parser_writing::test06/test07, test_field::test01 | pugixml unvendored to nixpkgs' stock build (nix/mitsuba.nix postPatch); upstream's `ext/pugixml` carries a Mitsuba patch ("wenzel: removed this extra space before the closing tag", `node_output_start`) so vendored builds emit `/>` where stock emits ` />` | test07 output normalised for ` />` vs `/>` is byte-identical to the expected string; the other two are single-substring asserts on `/>` forms | config (unvendored pugixml); tests assume the vendored patch |
| 1 | test_ellipsoidsmesh::test01_backface_culling_contract[scalar_rgb] | backface culling for ellipsoid shells is implemented only as an Embree intersect/occluded filter (scene_embree.inl), OptiX `TrianglesCulled`, and a Metal special case; the native kd-tree has no culling path | cuda arm passes, scalar arm fails on re-run; grep of scene_native.inl finds no culling; ellipsoidsmesh.cpp comment enumerates exactly the three backends | pre-existing upstream gap in the native kd-tree, exposed by Embree-off |
| 1 | test_volprim_rf_basic::test03_render_depth[scalar_rgb-ellipsoids] | **upstream bug**: `ShapeKDTree::intersect_prim` (kdtree.h) called `shape->ray_intersect_preliminary_scalar(ray)` / `ray_test_scalar(ray)` without the local prim index for non-mesh shapes, and the default was `prim_index = 0` -- so a multi-primitive analytic `ellipsoids` shape only ever intersected primitive 0 | probe: 3 identity-rotation ellipsoids, per-primitive kd-tree bboxes verified correct, yet only prim 0 is hittable; scalar scene finds 32/3205 of the hits OptiX finds on the same ray grid; depth image is ~0 where the ref has ~4.8; kdtree.h byte-identical to upstream master (`git diff 3989175f..HEAD` empty), call site last touched by upstream a291652b | **FIXED in this stack at 88fd5037** (scalar entry points gain `ScalarIndex prim_index = 0`, mirroring the packet variants; intersect_prim threads its local index through); still present upstream. Verified: the test fails on the pre-fix build and passes on 88fd5037; the neighboring kd-tree suites (test_mesh_build/query, test_shape, test_instance, test_ellipsoidsmesh, test_shapegroup; non-cuda) have identical outcome sets before/after |

The failing volprim run wrote diagnostic EXRs
(`volprim_rf_basic_depth[ellipsoids]_{pvalue,success,image}.exr`) into the
`resources/data` submodule's refs directory; they were untracked debris of the
failed statistical test, not references, and were deleted when the fix landed
(a red re-run regenerates them).

With the volprim row fixed, the expected full-suite failure count drops to 35
(the three remaining rows). Not yet re-measured: the full suite includes the
cuda variants and the GPU was occupied when 88fd5037 landed; the scalar-only
evidence above is what the fix has been verified against.

## Retired branches

**STATE: decided and tagged, refs NOT yet deleted.** The four branch refs below
still exist in this repository; only the `retired/` tags have been created. Do
not read this section as a description of `git branch` output until the two
commands at the end of it have been run. (Recording the gap rather than the
intent is the whole point of the census above -- a doc that states the plan as
though it were the state is how ten branches hid behind a four-row table.)

Retired 2026-09-06 because not one of them carries a patch the survivors lack
(verified by patch-id, per the census above). **Each is tagged before deletion,
so nothing here is unrecoverable** -- `git checkout retired/<name>` restores the
tip, and the tag keeps its commits from being garbage-collected.

| tag | was | why retired |
|---|---|---|
| `retired/parity-snapshot` | `parity-snapshot` | an EARLIER state of `hsr/blender-parity`: missing `src/integrators/tests/test_regularization.py` (599 lines) and most of the `path.cpp` work |
| `retired/hsr-m2-sample-pos-in-pixel` | `hsr/m2-sample-pos-in-pixel` | contributes the IDENTICAL 12 patch-ids as `hsr/master-port`; the two trees differ only by commits already in `hsr/integration` |
| `retired/hsr-embree-eval` | `hsr/embree-eval` | its 9 patches are a strict subset of `hsr/master-port`'s 12 |
| `retired/feat-nix` | `feat/nix` | superseded on `hsr/integration` (see Build status) |

`hsr/embree-eval` additionally had a worktree at
`/home/connorbaker/Packages/mitsuba3-embree-eval`, which must be removed before
the branch ref can be deleted. `git worktree remove` refuses it -- "working
trees containing submodules cannot be moved or removed" -- so it needs
`git worktree remove --force`.

To finish the retirement:

```
git -C ~/Packages/mitsuba3 worktree remove --force ~/Packages/mitsuba3-embree-eval
git -C ~/Packages/mitsuba3 branch -D parity-snapshot hsr/m2-sample-pos-in-pixel hsr/embree-eval feat/nix
```

`-D` rather than `-d` is REQUIRED and is not a force-past-danger here: `-d`
refuses all four as "not fully merged" because it asks the SHA question, which
is the wrong one for a rebased branch (see the census). The patch-id question
has already been asked and answered, and the tags make it reversible.
