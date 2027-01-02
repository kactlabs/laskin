#!/bin/sh
# Regenerates tests/reference/data/*.json with Hipparchus 5.0. Needs Java 11 or newer and network
# access on the first run (jars are cached in generator/lib, which is git-ignored).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lib="$here/lib"
out="$here/../data"
base=https://repo1.maven.org/maven2/org/hipparchus
mkdir -p "$lib" "$here/build"
for m in core ode; do
    jar="$lib/hipparchus-$m-5.0.jar"
    [ -f "$jar" ] || curl -fsSL -o "$jar" "$base/hipparchus-$m/5.0/hipparchus-$m-5.0.jar"
done
cp="$lib/hipparchus-core-5.0.jar:$lib/hipparchus-ode-5.0.jar"
javac -cp "$cp" -d "$here/build" "$here/ReferenceGenerator.java"
java -cp "$cp:$here/build" ReferenceGenerator "$out"
