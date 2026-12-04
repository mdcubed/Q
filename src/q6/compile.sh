COMP=${COMP:-gcc_native}
make all COMP="$COMP" && make mpi COMP="$COMP"