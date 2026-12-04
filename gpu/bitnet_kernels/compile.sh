nvcc -std=c++17 -Xcudafe --diag_suppress=177 --compiler-options -fPIC -lineinfo --shared nana_kernels.cu -lcuda -gencode=arch=compute_80,code=compute_80 -o libnana.so


