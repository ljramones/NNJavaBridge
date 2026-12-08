#!/usr/bin/env bash
set -euo pipefail

# Install NNJava and ExpressoInference from their checkouts, each with its own verified released dependencies.
#   MAVEN_REPOSITORY=... install-upstream.sh NNJAVA_CHECKOUT EXPRESSO_CHECKOUT
repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the Maven repository to fill}
nnjava=${1:?NNJava checkout}
expresso=${2:?ExpressoInference checkout}
MAVEN_REPOSITORY="$repository" bash "$nnjava/.github/scripts/install-bundles.sh"
MAVEN_REPOSITORY="$repository" bash "$expresso/.github/scripts/install-bundles.sh"
mvn -B -q -f "$nnjava/pom.xml" -Pgpu -Dmaven.repo.local="$repository" install -DskipTests
mvn -B -q -f "$expresso/pom.xml" -Dmaven.repo.local="$repository" install -DskipTests
