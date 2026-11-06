#!/usr/bin/env bash
# Run the authors' SSF source without modifying it. The caller must provide
# a Python interpreter with the authors' pinned dependencies installed.
set -euo pipefail

ssf_dir="${SSF_DIR:?set SSF_DIR to the pinned author clone}"
python_bin="${PYTHON_BIN:?set PYTHON_BIN to the author environment interpreter}"
dataset="${1:?provide nsl or unsw as the first argument}"
shift

case "$dataset" in
  nsl)
    expected_train="abc4971bb1dadee721d99a91b58b592dc8bbe8d79e2bbe9225e969a2b997081b"
    expected_test="b7228e02b85449b8392a80d428409e41b734964031b4862a9fb0114402f0a6c8"
    train_file="NSL_pre_data/PKDDTrain+.csv"
    test_file="NSL_pre_data/PKDDTest+.csv"
    ;;
  unsw)
    expected_train="ccde5f25af172b8e7ee8312f369337e6924d2d5362e470514d2ec653a79dfed4"
    expected_test="84261c69241ff2f8be6fab0eeaf9216c7a73ceb0549a43e2d05893938f560cba"
    train_file="UNSW_pre_data/UNSWTrain.csv"
    test_file="UNSW_pre_data/UNSWTest.csv"
    ;;
  *)
    echo "dataset must be nsl or unsw" >&2
    exit 2
    ;;
esac

[[ "$(git -C "$ssf_dir" rev-parse HEAD)" == "3f0678dc57aa0941840677875917ab6dcb3be8f0" ]]
[[ "$(sha256sum "$ssf_dir/$train_file" | awk '{print $1}')" == "$expected_train" ]]
[[ "$(sha256sum "$ssf_dir/$test_file" | awk '{print $1}')" == "$expected_test" ]]

cd "$ssf_dir"
exec "$python_bin" ssf.py --dataset "$dataset" "$@"
