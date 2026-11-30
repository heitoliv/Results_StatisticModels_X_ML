
{
  description = "GENNAS + MANGUE | Python 3.13 + UV + CUDA";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs, ... }:
  let
    system = "x86_64-linux";

    pkgs = import nixpkgs {
      inherit system;
      config.allowUnfree = true;
    };

    cuda = pkgs.cudaPackages.cudatoolkit;
    mpi = pkgs.openmpi;

    nativeLibs = with pkgs; [
      stdenv.cc.cc.lib
      zlib
      mpi
      libxcb
      libX11
      libGL
      glib
    ];
  in
  {
    devShells.${system}.default = pkgs.mkShell {
      packages = with pkgs; [
        python313
        uv

        # CUDA
        cuda

        # C/C++ and MPI
        gcc
        pkg-config
        mpi

        # Native libraries
        libxcb
        libX11
        libGL
        glib

        # Utilities
        git
        curl
      ];

      shellHook = ''
        export CUDA_PATH="${cuda}"
        export CUDA_HOME="$CUDA_PATH"
        export PATH="$CUDA_PATH/bin:$PATH"

        export LD_LIBRARY_PATH="${
          pkgs.lib.makeLibraryPath nativeLibs
        }:$CUDA_PATH/lib:$CUDA_PATH/lib64:/run/opengl-driver/lib:''${LD_LIBRARY_PATH:-}"

        export TF_CPP_MIN_LOG_LEVEL=2
        export TF_USE_LEGACY_KERAS=1

        export PYTHONPATH="$PWD:$PWD/gennas:$PWD/gennas/src:$PWD/gennas/sandl:$PWD/iniciacao_cientifica:''${PYTHONPATH:-}"
      '';
    };
  };
}