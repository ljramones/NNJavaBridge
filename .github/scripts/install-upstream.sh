#!/usr/bin/env bash
set -euo pipefail

# Install NNJava and ExpressoInference at the commits pinned in .github/upstream-pins, each with its own verified
# released dependencies. A checkout directory that does not exist yet is cloned at its pin; every checkout must be
# exactly the pinned commit, without local changes.
#   MAVEN_REPOSITORY=... install-upstream.sh NNJAVA_CHECKOUT EXPRESSO_CHECKOUT
repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the Maven repository to fill}
nnjava=${1:?NNJava checkout}
expresso=${2:?ExpressoInference checkout}
pins="$(cd "$(dirname "$0")/.." && pwd)/upstream-pins"

pin() {
    local sha
    sha=$(sed -n "s/^$1=//p" "$pins")
    [[ $sha =~ ^[0-9a-f]{40}$ ]] || { echo "$pins: $1 must be one full 40-character commit SHA" >&2; return 1; }
    echo "$sha"
}

checkout_at_pin() {
    local project=$1 dir=$2 sha=$3 head
    if [[ ! -e $dir ]]; then
        git init -q "$dir" && git -C "$dir" fetch -q --depth 1 "https://github.com/ljramones/$project.git" "$sha" \
            && git -C "$dir" checkout -q --detach FETCH_HEAD || { rm -rf "$dir"; return 1; }
    fi
    [[ -e $dir/.git ]] || { echo "$dir is not a git checkout of $project" >&2; return 1; }
    head=$(git -C "$dir" rev-parse HEAD)
    [[ $head == "$sha" ]] || { echo "$dir is at $head, but $project is pinned to $sha" >&2; return 1; }
    [[ -z $(git -C "$dir" status --porcelain --untracked-files=no) ]] \
        || { echo "$dir has local changes; $project must build exactly $sha" >&2; return 1; }
    echo "$project at pinned commit $sha"
}

nnjava_sha=$(pin NNJAVA)
expresso_sha=$(pin EXPRESSO)
checkout_at_pin NNJava "$nnjava" "$nnjava_sha"
checkout_at_pin ExpressoInference "$expresso" "$expresso_sha"
MAVEN_REPOSITORY="$repository" bash "$nnjava/.github/scripts/install-bundles.sh"
MAVEN_REPOSITORY="$repository" bash "$expresso/.github/scripts/install-bundles.sh"
mvn -B -q -f "$nnjava/pom.xml" -Pgpu -Dmaven.repo.local="$repository" install -DskipTests
mvn -B -q -f "$expresso/pom.xml" -Dmaven.repo.local="$repository" install -DskipTests
