# Plan — Support AMD GPU ROCm 10.0 (PR "Add liblantern ROCM 10.0 for platform amd gpu")

Statut : brouillon de travail
Base : `platform/amd_gpu` (support ROCm 6.4 / libtorch 2.8.0) + rebase sur `upgrade/libtorch-2.15` (PR mlverse/torch#1525)
Date : 2026-12-18

## Contexte

- `platform/amd_gpu` apporte déjà le support ROCm 6.4 / libtorch 2.8.0 :
  - R : détection/sélection ROCm (`CUDA=rocm6.4`), auto-détection système (`ROCM_PATH`/`/opt/rocm`), `install_torch_sitrep()` ROCm, preload toolkit (`R/install.R`, `R/lantern_load.R`).
  - Build lantern : kit scripté (`tools/make_rocm_kit.sh` + `tools/kit-lib.sh`), shims HIP (`tools/hip-compat/*`, `tools/hip-shim.cmake`), patch R CUDA/HIP (`tools/cuda-hip-rocm.R`), tests unitaires du kit (`tools/test-kit.sh`).
  - CI : workflow `rocm-kit.yaml` + action composite `build-rocm-lantern` (build à partir archive libtorch + toolkit R `rocm6.4`), tests runtime GPU gatés par `TORCH_TEST_ROCM=1` (`tests/testthat/test-rocm.R`).
- Artefacts PyTorch disponibles (vérifiés) : `libtorch-shared-with-deps-2.15.0%2Brocm10.0.zip` existe sur `download.pytorch.org/libtorch/rocm10.0/` (et 2.8.0–2.9.1 pour rocm6.4).
- Branche locale `platform/amd_rocm10` existe mais ne contient rien de spécifique (même point que `main`) ; `platform/amd_gpu_fix` n’apporte que des correctifs kit v23 + doc compatibilité. Le travail ROCm 10.0 repart de `platform/amd_gpu`.

## Dépendance bloquante

- PR dépendante de **#1525 “Upgrade torch to LibTorch 2.15.0”** (C++20, CMake ≥ 3.27, CUDA 13.2 côté NVIDIA, changements lantern/bindings). La PR ROCm 10.0 doit être **empilée sur #1525** (ou inclure son rebase), et le kit/CI ROCm doit respecter ces exigences de build.
- Dépendance externe analogue à 6.4 : package R toolkit **`rocm10.0`** (branche/ref `rocm10.0` de `mlverse/cudatoolkit`) fournissant headers/libs ROCm 10.0. À confirmer/publier avant que la CI `build` passe.

## Étapes

### 1. Rebase / alignement (EN COURS)
- [ ] Créer une branche de travail depuis `platform/amd_gpu` puis rebaser sur `upstream/upgrade/libtorch-2.15`.
- [ ] Résoudre les conflits (priorité : `R/install.R`, `tools/kit-lib.sh`, `tools/make_rocm_kit.sh`, `.github/workflows/rocm-kit.yaml`, `.github/actions/build-rocm-lantern/action.yml`, `NEWS.md`).
- [ ] Valider la non-régression du kit en mode 6.4/2.8.0 après rebase (scripts shell, tests kit).

### 2. R (installation & détection) — `R/install.R` (+ tests)
- [ ] Généraliser le support : `supported_rocm_versions_linux <- c("6.4", "10.0")` (ou table versionnée) ; garder `is_rocm_version()`/`check_supported_rocm_version_linux()` génériques.
- [ ] Vérifier `installation_kind()` / `libtorch_url()` (schéma URL PyTorch déjà compatible rocmX.Y). Aligner `torch_version` avec #1525 (2.15.0).
- [ ] `rocm_version_from_system_linux()` : confirmer parsing `/opt/rocm/.info/version` pour ROCm 10.0 ; accepter `10.0`.
- [ ] `cuda_version_from_cudatoolkit()` / preload : prendre en charge paquet `rocm10.0` (itération sur `supported_rocm_versions_linux`).
- [ ] Mettre à jour doc roxygen (`@details` CUDA=…) et `NEWS.md`.
- [ ] Tests `tests/testthat/test-install.R` : cas `rocm10.0` accepté, cas invalide, pas de confusion avec `cuda*`, `installation_kind` avec `CUDA=rocm10.0`.

### 3. Kit build lantern — `tools/*`
- [ ] `make_rocm_kit.sh` / `kit-lib.sh` : rendre les défauts paramétrables pour 10.0 ; revoir gate mismatch HIP (major.minor wheel `+rocmX.Y` vs SDK) et messages "6.4" en dur.
- [ ] Vérifier hypothèses layout headers ROCm 7.x (per-component) vs ROCm 10.0 ; ajuster `ensure_hip_compat()` / snapshot si besoin (hipsparse/hipblas/hipblaslt/hipsolver).
- [ ] Revalider shims C++/CMake (`hip-shim.cmake`, `hip-compat/*`) contre headers libtorch 2.15.0+rocm10.0 (API ATen/c10, C++20).
- [ ] Confirmer `ensure_nvrtc_stub` / copie `libcaffe2_nvrtc.so` pour wheel 2.15.0.
- [ ] Conserver `--ci`/quarantaine/audit hermétique ; mettre à jour `README-rocm.md` (exemples 10.0/2.15.0, prérequis CMake/C++20).

### 4. CI / workflows
- [ ] `.github/workflows/rocm-kit.yaml` : défauts `rocm-version: "10.0"`, `torch-version: "2.15.0"`, `cudatoolkit-ref: "rocm10.0"` (ou matrice 6.4+10.0 selon décision de support).
- [ ] `.github/actions/build-rocm-lantern/action.yml` : mêmes défauts/inputs.
- [ ] Corriger points bloquants `tools/ROCM_CI_REVIEW.md` pertinents : B1 `hipblaslt-dev` défaut, B2 détection version via `build-version` (fallback) + test, B3 skip matmul gaté sur arch/message, B4 ref cudatoolkit pinnée/existante, R3 déclenchement/parsing test ROCm en CI, R4 `shellcheck` non masqué.
- [ ] `gpu-smoke` manuel/self-hosted uniquement (`schedule`/`workflow_dispatch`), jamais sur PR.

### 5. Tests & validation
- [ ] Unitaires CI (sans GPU) : `bash -n tools/*.sh`, `shellcheck -S warning` kit, `./tools/test-kit.sh` (ajouter cas fake-archive 10.0/build-version + assertion hipblaslt), tests R install/rocm.
- [ ] Build CI (sans GPU) : artefact `liblantern.so` + kit pour rocm10.0/libtorch 2.15.0 ; audit RPATH/NEEDED OK.
- [ ] Smoke CPU : `dyn.load`/`torch_is_installed()` depuis artefact (pas d’exécution kernel GPU).
- [ ] GPU (manuel/self-hosted AMD) : `TORCH_TEST_ROCM=1 testthat::test_dir('tests/testthat', filter='^rocm$')` ; `cuda_is_available()`, kernels élémentaires, RNG déterministe, matmul (skip uniquement arch sans Tensile connue). Capturer `install_torch_sitrep()` + `--doctor`.
- [ ] Non-régression CPU/CUDA ; optionnel : job build 6.4 si support maintenu.

### 6. Livrables / hygiene
- [ ] Commits atomiques (R 10.0 / kit 10.0 / CI 10.0 / fixes review), message PR clair.
- [ ] `NEWS.md` : entrée ROCm 10.0 + dépendance LibTorch 2.15.0 / #1525.
- [ ] `tools/README-rocm.md` + `tools/make_rocm_kit.CHANGELOG.md` mis à jour.
- [ ] Ne pas committer artefacts locaux (`_mall_cache/`, `man-lang/`, `po/`, etc.).

## Risques / décisions ouvertes

- **Alignement versions** : #1525 = libtorch 2.15.0 (named tensors retirés, changements API, C++20). Risque principal de compilation du kit ROCm contre cette API.
- **Disponibilité toolkit `rocm10.0`** (`mlverse/cudatoolkit`) et composants `.deb` 10.0 ; bloquant CI.
- **Compatibilité GPU/Tensile** wheel 2.15.0+rocm10.0 (archs supportées potentiellement différentes de 6.4) — test matmul doit distinguer arch non supportée connue vs régression (B3).
- **Coexistence 6.4/10.0** : supporter les deux dans le code (`supported_rocm_versions_linux`), défaut CI sur 10.0+2.15.0 ; conserver build 6.4 en job additionnel si maintenu (recommandé).
- Corriger les points `tools/ROCM_CI_REVIEW.md` (B1–B4, R1–R7) dans cette PR pour une CI probante.
