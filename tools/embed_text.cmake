# cmake -DIN=<text file> -DOUT=<header> -P embed_text.cmake: the file as a C++ raw string literal, for
# `const char *x =\n#include "<header>"\n;` (the Metal shader sources in runtime/gpu/shaders).
file(READ ${IN} text)
file(WRITE ${OUT} "R\"MSL(${text})MSL\"\n")
