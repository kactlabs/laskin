#!/bin/sh
# Regenerates tests/reference/data/*.json with Hipparchus 5.0. Needs Java 11 or newer (the v0.2
# generator uses records, so Java 16 or newer) and network access on the first run (jars are
# cached in generator/lib, which is git-ignored).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lib="$here/lib"
out="$here/../data"
base=https://repo1.maven.org/maven2/org/hipparchus
mkdir -p "$lib" "$here/build"
cp=""
for m in core ode stat optim filtering fitting geometry clustering fft; do
    jar="$lib/hipparchus-$m-5.0.jar"
    [ -f "$jar" ] || curl -fsSL -o "$jar" "$base/hipparchus-$m/5.0/hipparchus-$m-5.0.jar"
    cp="$cp$jar:"
done
javac -cp "$cp" -d "$here/build" "$here/ReferenceGenerator.java" "$here/OdReferenceGenerator.java" "$here/GeometryReferenceGenerator.java" "$here/TransformReferenceGenerator.java"
java -cp "$cp$here/build" ReferenceGenerator "$out"
java -cp "$cp$here/build" OdReferenceGenerator "$out"
java -cp "$cp$here/build" GeometryReferenceGenerator "$out"
java -cp "$cp$here/build" TransformReferenceGenerator "$out"
