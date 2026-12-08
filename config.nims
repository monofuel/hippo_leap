switch("path", thisDir() & "/src")
switch("define", "ssl")
# Prevent hipcc from compiling x86 SIMD intrinsics inside zippy.
switch("define", "zippyNoSimd")
