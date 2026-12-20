set -x;

hostname; 
uname -a;
pwd; 
echo $SHELL; 

which conda;
which python;


python --version; 

conda --version;

whence -a conda python python3 pip pip3
echo "CONDA_EXE=$CONDA_EXE  CONDA_PREFIX=$CONDA_PREFIX"
conda info --envs
conda config --show-sources
cat ~/.conda/environments.txt
jupyter kernelspec list 2>/dev/null



