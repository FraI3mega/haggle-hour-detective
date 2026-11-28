{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

{

  # https://devenv.sh/packages/
  languages.python = {
    enable = true;
    version = "3.13";
    uv.enable = true;
    venv = {
      enable = true;
      requirements = ''
        numpy==2.5.5
        pandas==3.1.1
        scikit-learn==1.9.1
        xgboost==3.4.1
        lightgbm==4.7.0
        catboost==1.2.10
        ipykernel
        seaborn
      '';
    };
  };

  # Native runtime libraries required by XGBoost / LightGBM / CatBoost
  packages = with pkgs; [
    stdenv.cc.cc.lib
    llvmPackages.openmp
    pylance
  ];

  env.LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.llvmPackages.openmp
  ];

  # https://devenv.sh/languages/
  # languages.rust.enable = true;

  # https://devenv.sh/processes/
  # processes.dev.exec = "${lib.getExe pkgs.watchexec} -n -- ls -la";

  # https://devenv.sh/services/
  # services.postgres.enable = true;

  # https://devenv.sh/scripts/
  # https://devenv.sh/git-hooks/
  # git-hooks.hooks.shellcheck.enable = true;

  # See full reference at https://devenv.sh/reference/options/
}
